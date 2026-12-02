"""Business logic for restricted inference delegation.

All functions take a SQLAlchemy session so request-scoped operations share the
router transaction; the background executor opens its own sessions.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from open_webui.delegation.crypto import mask_secret, seal_secret
from open_webui.delegation.errors import (
    ASSISTANT_NOT_FOUND,
    RUN_NOT_FOUND,
    DelegationError,
)
from open_webui.delegation.models import (
    AUDIT_ASSISTANT_CREATE,
    AUDIT_ASSISTANT_DELETE,
    AUDIT_ASSISTANT_UPDATE,
    AUDIT_APPROVE,
    AUDIT_CONNECTION_CREATE,
    AUDIT_CONNECTION_UPDATE,
    AUDIT_REJECT,
    AUDIT_REVOKE,
    AUDIT_RUN_CANCEL,
    AUDIT_RUN_CREATE,
    AUDIT_RUN_DENIED,
    CONNECTION_ACTIVE,
    CONNECTION_DISABLED,
    RUN_QUEUED,
    RUN_RUNNING,
    STATUS_APPROVED,
    STATUS_PENDING,
    STATUS_REJECTED,
    STATUS_REVOKED,
    TERMINAL_RUN_STATUSES,
    DelegationAssistant,
    DelegationAuditLog,
    DelegationConnection,
    DelegationRun,
)
from open_webui.delegation.permissions import (
    build_authz_detail,
    check_creator_management,
    record_audit,
    require_admin,
)
from open_webui.delegation.principal import Principal
from open_webui.delegation.schemas import (
    AssistantCreate,
    AssistantUpdate,
    ConnectionCreate,
    ConnectionUpdate,
    RunCreate,
    UsageGroup,
    UsageReport,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Funding connections
# ---------------------------------------------------------------------------


def create_connection(db: Session, principal: Principal, payload: ConnectionCreate) -> DelegationConnection:
    require_admin(principal)
    row = DelegationConnection(
        name=payload.name.strip(),
        provider=payload.provider,
        base_url=payload.base_url,
        api_key_encrypted=seal_secret(payload.api_key),
        api_key_masked=mask_secret(payload.api_key),
        allowed_models=payload.allowed_models,
        owner_id=principal.id,
        owner_name=principal.name,
        status=CONNECTION_ACTIVE,
        note=payload.note,
        created_by=principal.id,
    )
    db.add(row)
    record_audit(
        db,
        principal,
        AUDIT_CONNECTION_CREATE,
        'connection',
        row.id,
        detail={'name': row.name, 'base_url': row.base_url, 'allowed_models': row.allowed_models},
    )
    db.commit()
    db.refresh(row)
    return row


def update_connection(
    db: Session, principal: Principal, connection_id: str, payload: ConnectionUpdate
) -> DelegationConnection:
    require_admin(principal)
    row = db.get(DelegationConnection, connection_id)
    if row is None:
        raise DelegationError('CONNECTION_NOT_FOUND', f'Connection {connection_id} not found', 404)

    changes: dict[str, Any] = {}
    if payload.name is not None:
        row.name = payload.name.strip()
        changes['name'] = row.name
    if payload.base_url is not None:
        row.base_url = payload.base_url
        changes['base_url'] = row.base_url
    if payload.api_key is not None:
        row.api_key_encrypted = seal_secret(payload.api_key)
        row.api_key_masked = mask_secret(payload.api_key)
        changes['api_key_rotated'] = True
    if payload.allowed_models is not None:
        row.allowed_models = payload.allowed_models
        changes['allowed_models'] = payload.allowed_models
    if payload.status is not None:
        if payload.status == CONNECTION_DISABLED and any(
            a.approval_status == STATUS_APPROVED and a.connection_id == row.id
            for a in db.query(DelegationAssistant).all()
        ):
            # Disabling a connection cannot silently break approved assistants;
            # the administrator must revoke/re-bind those assistants first.
            raise DelegationError(
                'CONNECTION_IN_USE',
                'Connection is still referenced by approved assistants; revoke or rebind them first',
                409,
            )
        row.status = payload.status
        changes['status'] = row.status
    if payload.note is not None:
        row.note = payload.note

    record_audit(db, principal, AUDIT_CONNECTION_UPDATE, 'connection', row.id, detail={'changes': changes})
    db.commit()
    db.refresh(row)
    return row


def get_connection(db: Session, connection_id: str) -> DelegationConnection | None:
    return db.get(DelegationConnection, connection_id)


def list_connections(db: Session) -> list[DelegationConnection]:
    return list(db.query(DelegationConnection).order_by(DelegationConnection.created_at.asc()).all())


def list_connection_catalog(db: Session) -> list[DelegationConnection]:
    return [c for c in list_connections(db) if c.status == CONNECTION_ACTIVE]


# ---------------------------------------------------------------------------
# Published assistants
# ---------------------------------------------------------------------------


def _load_pinned_connection(db: Session, connection_id: str, model: str) -> DelegationConnection:
    conn = db.get(DelegationConnection, connection_id)
    if conn is None:
        raise DelegationError('CONNECTION_NOT_FOUND', f'Connection {connection_id} not found', 404)
    if conn.status != CONNECTION_ACTIVE:
        raise DelegationError('CONNECTION_DISABLED', f'Connection {connection_id} is disabled', 409)
    if model not in (conn.allowed_models or []):
        raise DelegationError(
            'MODEL_NOT_ALLOWED_ON_CONNECTION',
            f'Model {model!r} is not allowed on connection {connection_id} (allowed: {conn.allowed_models})',
            403,
        )
    return conn


def create_assistant(db: Session, principal: Principal, payload: AssistantCreate) -> DelegationAssistant:
    # Any authenticated employee may publish; the pin must reference an active
    # funded connection and a model that connection is allowed to serve.
    conn = _load_pinned_connection(db, payload.connection_id, payload.model)
    row = DelegationAssistant(
        name=payload.name.strip(),
        description=payload.description,
        creator_id=principal.id,
        creator_name=principal.name,
        connection_id=conn.id,
        model=payload.model,
        system_prompt=payload.system_prompt,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        approval_status=STATUS_PENDING,
        version=1,
    )
    db.add(row)
    record_audit(
        db,
        principal,
        AUDIT_ASSISTANT_CREATE,
        'assistant',
        row.id,
        detail={
            'name': row.name,
            'connection_id': row.connection_id,
            'model': row.model,
            'initial_status': STATUS_PENDING,
        },
    )
    db.commit()
    db.refresh(row)
    return row


def update_assistant(
    db: Session, principal: Principal, assistant_id: str, payload: AssistantUpdate
) -> DelegationAssistant:
    row = db.get(DelegationAssistant, assistant_id)
    if row is None:
        raise DelegationError(ASSISTANT_NOT_FOUND, f'Assistant {assistant_id} not found', 404)
    check_creator_management(principal, row)

    binding_changed = any(
        getattr(payload, field) is not None
        for field in ('connection_id', 'model', 'system_prompt', 'temperature', 'max_tokens')
    )
    # Metadata edits also produce a new revision; the safe rule is that the
    # exact published artifact an admin approved must not change underneath
    # the approval, so ANY update to an approved assistant re-enters review.
    was_approved = row.approval_status == STATUS_APPROVED

    if payload.name is not None:
        row.name = payload.name.strip()
    if payload.description is not None:
        row.description = payload.description
    if payload.connection_id is not None:
        row.connection_id = payload.connection_id
    if payload.model is not None:
        row.model = payload.model
    if payload.system_prompt is not None:
        row.system_prompt = payload.system_prompt
    if payload.temperature is not None:
        row.temperature = payload.temperature
    if payload.max_tokens is not None:
        row.max_tokens = payload.max_tokens

    # Validate the new pin against the underlying connection permissions.
    _load_pinned_connection(db, row.connection_id, row.model)

    if was_approved:
        row.approval_status = STATUS_PENDING
        row.approver_id = None
        row.approver_name = None
        row.approved_at = None
        row.revoked_by = None
        row.revoked_at = None
        row.revoke_reason = None
        row.reject_reason = None
        row.version += 1

    record_audit(
        db,
        principal,
        AUDIT_ASSISTANT_UPDATE,
        'assistant',
        row.id,
        detail={
            'was_approved': was_approved,
            'binding_changed': binding_changed,
            'new_status': row.approval_status,
            'version': row.version,
        },
    )
    db.commit()
    db.refresh(row)
    return row


def delete_assistant(db: Session, principal: Principal, assistant_id: str) -> None:
    row = db.get(DelegationAssistant, assistant_id)
    if row is None:
        raise DelegationError(ASSISTANT_NOT_FOUND, f'Assistant {assistant_id} not found', 404)
    check_creator_management(principal, row)
    record_audit(db, principal, AUDIT_ASSISTANT_DELETE, 'assistant', row.id, detail={'name': row.name})
    db.delete(row)
    db.commit()


def list_assistants(db: Session, principal: Principal, scope: str = 'published') -> list[DelegationAssistant]:
    query = db.query(DelegationAssistant)
    if scope == 'published':
        return list(
            query.filter(DelegationAssistant.approval_status == STATUS_APPROVED)
            .order_by(DelegationAssistant.updated_at.desc())
            .all()
        )
    if scope == 'mine':
        return list(
            query.filter(DelegationAssistant.creator_id == principal.id)
            .order_by(DelegationAssistant.created_at.desc())
            .all()
        )
    if scope == 'all':
        require_admin(principal)
        return list(query.order_by(DelegationAssistant.created_at.desc()).all())
    raise DelegationError('INVALID_SCOPE', f'Unknown scope {scope!r}', 400)


def get_visible_assistant(db: Session, principal: Principal, assistant_id: str) -> DelegationAssistant:
    row = db.get(DelegationAssistant, assistant_id)
    if row is None:
        raise DelegationError(ASSISTANT_NOT_FOUND, f'Assistant {assistant_id} not found', 404)
    if row.approval_status == STATUS_APPROVED:
        return row
    if principal.is_admin or principal.id == row.creator_id:
        return row
    # Do not reveal the existence of another employee's unpublished draft.
    raise DelegationError(ASSISTANT_NOT_FOUND, f'Assistant {assistant_id} not found', 404)


def decide_approval(
    db: Session,
    principal: Principal,
    assistant_id: str,
    action: str,
    reason: str | None,
) -> DelegationAssistant:
    require_admin(principal)
    row = db.get(DelegationAssistant, assistant_id)
    if row is None:
        raise DelegationError(ASSISTANT_NOT_FOUND, f'Assistant {assistant_id} not found', 404)

    if action == 'approve':
        if row.approval_status not in (STATUS_PENDING, STATUS_REVOKED):
            raise DelegationError(
                'INVALID_APPROVAL_STATE',
                f'Cannot approve assistant in status {row.approval_status}',
                409,
            )
        # Re-validate the pin before granting the delegation.
        _load_pinned_connection(db, row.connection_id, row.model)
        row.approval_status = STATUS_APPROVED
        row.approver_id = principal.id
        row.approver_name = principal.name
        row.approved_at = _now()
        row.revoke_reason = None
        row.reject_reason = None
        audit_action = AUDIT_APPROVE
    elif action == 'revoke':
        if row.approval_status != STATUS_APPROVED:
            raise DelegationError(
                'INVALID_APPROVAL_STATE',
                f'Only approved assistants can be revoked (current status {row.approval_status})',
                409,
            )
        row.approval_status = STATUS_REVOKED
        row.revoked_by = principal.id
        row.revoked_at = _now()
        row.revoke_reason = reason or 'Administrator revoked approval'
        audit_action = AUDIT_REVOKE
    elif action == 'reject':
        if row.approval_status != STATUS_PENDING:
            raise DelegationError(
                'INVALID_APPROVAL_STATE',
                f'Only pending assistants can be rejected (current status {row.approval_status})',
                409,
            )
        row.approval_status = STATUS_REJECTED
        row.reject_reason = reason or 'Administrator rejected publication'
        audit_action = AUDIT_REJECT
    else:  # pragma: no cover - guarded by schema literal
        raise DelegationError('INVALID_ACTION', f'Unknown approval action {action!r}', 400)

    record_audit(
        db,
        principal,
        audit_action,
        'assistant',
        row.id,
        detail={
            'status': row.approval_status,
            'reason': reason,
            'model': row.model,
            'connection_id': row.connection_id,
        },
    )
    db.commit()
    db.refresh(row)
    return row


def mark_inflight_runs_cancelled(db: Session, assistant_id: str, reason: str) -> list[str]:
    """Mark every non-terminal run of an assistant for cancellation.

    Returns the run ids whose executor tasks should be signalled.  The status
    flip to ``cancelled`` is performed by the executor's terminal path so
    that a run which already received a provider response keeps its usage.
    """
    runs = (
        db.query(DelegationRun)
        .filter(
            DelegationRun.assistant_id == assistant_id,
            DelegationRun.status.in_([RUN_QUEUED, RUN_RUNNING]),
        )
        .all()
    )
    ids: list[str] = []
    for run in runs:
        run.cancel_requested = True
        run.cancel_reason = reason
        ids.append(run.id)
    if ids:
        record_audit(
            db,
            None,
            AUDIT_REVOKE,
            'assistant',
            assistant_id,
            result='success',
            detail={'inflight_run_ids': ids, 'cancel_reason': reason},
        )
    db.commit()
    return ids


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def create_run(db: Session, principal: Principal, assistant_id: str, payload: RunCreate) -> DelegationRun:
    assistant = db.get(DelegationAssistant, assistant_id)
    if assistant is None:
        raise DelegationError(ASSISTANT_NOT_FOUND, f'Assistant {assistant_id} not found', 404)
    connection = db.get(DelegationConnection, assistant.connection_id)

    # The three independent decisions, evaluated live at admission.
    authz_detail = build_authz_detail(principal, assistant, connection)

    # Effective generation parameters: runner may narrow within the
    # assistant's saved bounds; the identity pin is never runner-controlled.
    temperature = payload.temperature
    if temperature is None:
        temperature = assistant.temperature
    max_tokens = payload.max_tokens
    if max_tokens is None:
        max_tokens = assistant.max_tokens
    if max_tokens is not None and assistant.max_tokens is not None:
        max_tokens = min(max_tokens, assistant.max_tokens)

    run = DelegationRun(
        assistant_id=assistant.id,
        assistant_name=assistant.name,
        creator_id=assistant.creator_id,
        creator_name=assistant.creator_name,
        runner_id=principal.id,
        runner_name=principal.name,
        connection_id=connection.id if connection else assistant.connection_id,
        connection_name=connection.name if connection else '',
        provider_base_url=connection.base_url if connection else '',
        model=assistant.model,
        request_messages=[m.model_dump() for m in payload.messages],
        temperature=temperature,
        max_tokens=max_tokens,
        status=RUN_QUEUED,
        authz_detail=authz_detail,
    )
    db.add(run)
    record_audit(
        db,
        principal,
        AUDIT_RUN_CREATE,
        'run',
        run.id,
        detail={
            'assistant_id': assistant.id,
            'connection_id': run.connection_id,
            'model': run.model,
            'runner_id': principal.id,
            'message_count': len(payload.messages),
        },
    )
    db.commit()
    db.refresh(run)
    return run


def get_run(db: Session, run_id: str) -> DelegationRun:
    run = db.get(DelegationRun, run_id)
    if run is None:
        raise DelegationError(RUN_NOT_FOUND, f'Run {run_id} not found', 404)
    return run


def get_visible_run(db: Session, principal: Principal, run_id: str) -> DelegationRun:
    run = get_run(db, run_id)
    if principal.is_admin or run.runner_id == principal.id:
        return run
    assistant = db.get(DelegationAssistant, run.assistant_id)
    if assistant is not None and assistant.creator_id == principal.id:
        return run
    raise DelegationError(RUN_NOT_FOUND, f'Run {run_id} not found', 404)


def list_runs(db: Session, principal: Principal, assistant_id: str | None = None) -> list[DelegationRun]:
    query = db.query(DelegationRun)
    if principal.is_admin:
        if assistant_id:
            query = query.filter(DelegationRun.assistant_id == assistant_id)
    else:
        # Runners see their own runs; creators see runs of their assistants.
        creator_assistant_ids = [
            a.id for a in db.query(DelegationAssistant).filter(DelegationAssistant.creator_id == principal.id).all()
        ]
        query = query.filter(
            (DelegationRun.runner_id == principal.id)
            | (DelegationRun.assistant_id.in_(creator_assistant_ids or ['__none__']))
        )
        if assistant_id:
            query = query.filter(DelegationRun.assistant_id == assistant_id)
    return list(query.order_by(DelegationRun.created_at.desc()).limit(500).all())


def request_cancel_run(db: Session, principal: Principal, run_id: str) -> DelegationRun:
    run = get_visible_run(db, principal, run_id)
    if run.status in TERMINAL_RUN_STATUSES:
        raise DelegationError('RUN_TERMINAL', f'Run {run_id} is already {run.status}', 409)
    run.cancel_requested = True
    run.cancel_reason = 'user_cancel'
    record_audit(
        db,
        principal,
        AUDIT_RUN_CANCEL,
        'run',
        run.id,
        detail={'status_before': run.status},
    )
    db.commit()
    db.refresh(run)
    return run


def record_denied(
    db: Session,
    principal: Principal | None,
    action: str,
    target_type: str,
    target_id: str,
    error: DelegationError,
) -> None:
    record_audit(
        db,
        principal,
        AUDIT_RUN_DENIED if action.startswith('run') else action,
        target_type,
        target_id,
        result='denied',
        detail={'code': error.code, 'message': error.message},
    )
    db.commit()


# ---------------------------------------------------------------------------
# Usage / billing report (attributed to the ACTUAL funding connection)
# ---------------------------------------------------------------------------


def _aggregate(rows: list[DelegationRun], key_fn, label_fn) -> list[UsageGroup]:
    groups: dict[str, UsageGroup] = {}
    for run in rows:
        key = key_fn(run)
        if not key:
            continue
        group = groups.get(key)
        if group is None:
            group = UsageGroup(key=key, label=label_fn(run), runs=0, succeeded_runs=0)
            groups[key] = group
        group.runs += 1
        if run.status == 'succeeded':
            group.succeeded_runs += 1
        group.prompt_tokens += run.prompt_tokens
        group.completion_tokens += run.completion_tokens
        group.total_tokens += run.total_tokens
    return sorted(groups.values(), key=lambda g: (-g.total_tokens, g.key))


def usage_report(db: Session) -> UsageReport:
    # Permission is enforced by the admin-only router dependency.
    runs = list(db.query(DelegationRun).all())
    return UsageReport(
        total_runs=len(runs),
        succeeded_runs=sum(1 for r in runs if r.status == 'succeeded'),
        total_prompt_tokens=sum(r.prompt_tokens for r in runs),
        total_completion_tokens=sum(r.completion_tokens for r in runs),
        total_tokens=sum(r.total_tokens for r in runs),
        by_connection=_aggregate(
            runs,
            lambda r: r.connection_id,
            lambda r: f'{r.connection_name} ({r.provider_base_url})',
        ),
        by_assistant=_aggregate(
            runs,
            lambda r: r.assistant_id,
            lambda r: r.assistant_name,
        ),
        by_runner=_aggregate(
            runs,
            lambda r: r.runner_id,
            lambda r: r.runner_name,
        ),
    )


def list_audit_log(db: Session, limit: int = 200, target_id: str | None = None) -> list[DelegationAuditLog]:
    query = db.query(DelegationAuditLog)
    if target_id:
        query = query.filter(DelegationAuditLog.target_id == target_id)
    return list(query.order_by(DelegationAuditLog.ts.desc(), DelegationAuditLog.id.desc()).limit(limit).all())

"""Separate authorization decisions for the three trust boundaries.

The delegation model judges three identities independently and records the
result of each check on the run's ``authz_detail``:

1. **Creator** — the employee who published the assistant.  Creator identity
   only governs management operations (edit / delete / publish); it is *not*
   required to run the assistant.
2. **Runner** — the authenticated company user invoking a publication.  Any
   active ``user``/``admin`` may run an *approved* assistant; the runner never
   supplies model or connection.
3. **Underlying model/connection** — the department-funded connection that
   actually serves the call.  It must be active, carry a sealed credential
   and explicitly allow the pinned model.  This check is what prevents an
   assistant from riding a connection/model the funding agreement does not
   cover.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from open_webui.delegation.errors import (
    ADMIN_REQUIRED,
    ASSISTANT_PENDING,
    ASSISTANT_REJECTED,
    ASSISTANT_REVOKED,
    CONNECTION_CREDENTIAL_UNAVAILABLE,
    CONNECTION_DISABLED,
    CONNECTION_NOT_FOUND,
    CREATOR_FORBIDDEN,
    DelegationError,
    MODEL_NOT_ALLOWED,
    NOT_AUTHENTICATED,
    RUNNER_FORBIDDEN,
)
from open_webui.delegation.models import (
    STATUS_APPROVED,
    STATUS_PENDING,
    STATUS_REJECTED,
    STATUS_REVOKED,
    DelegationAssistant,
    DelegationAuditLog,
    DelegationConnection,
)
from open_webui.delegation.principal import Principal

_RUNNABLE_ROLES = {'admin', 'user', 'superadmin'}


def require_authenticated(principal: Principal | None) -> Principal:
    if principal is None or not principal.id:
        raise DelegationError(NOT_AUTHENTICATED, 'Authentication required', 401)
    return principal


def require_admin(principal: Principal | None) -> Principal:
    principal = require_authenticated(principal)
    if not principal.is_admin:
        raise DelegationError(ADMIN_REQUIRED, 'Administrator role required for this operation', 403)
    return principal


def check_runner(principal: Principal) -> dict[str, Any]:
    """Decision 2: may this principal invoke delegated assistants?"""
    require_authenticated(principal)
    if principal.role not in _RUNNABLE_ROLES:
        raise DelegationError(
            RUNNER_FORBIDDEN,
            f'Role {principal.role!r} is not allowed to run delegated assistants',
            403,
        )
    return {'runner_id': principal.id, 'runner_role': principal.role, 'runner_allowed': True}


def check_creator_management(principal: Principal, assistant: DelegationAssistant) -> dict[str, Any]:
    """Decision 1: may this principal manage (edit/delete/approve-publish) the assistant?"""
    require_authenticated(principal)
    is_creator = principal.id == assistant.creator_id
    is_admin = principal.is_admin
    if not (is_creator or is_admin):
        raise DelegationError(
            CREATOR_FORBIDDEN,
            'Only the assistant creator or an administrator may manage this assistant',
            403,
        )
    return {
        'creator_id': assistant.creator_id,
        'actor_id': principal.id,
        'is_creator': is_creator,
        'is_admin': is_admin,
        'management_allowed': True,
    }


def check_publication(assistant: DelegationAssistant) -> dict[str, Any]:
    """Approval gate: only currently-approved publications are runnable.

    This is evaluated against the live row at admission time, so revoking an
    approval commits before any subsequent request can pass.
    """
    status = assistant.approval_status
    if status == STATUS_APPROVED:
        return {'approval_status': status, 'approval_allowed': True}
    code_map = {
        STATUS_PENDING: (ASSISTANT_PENDING, 'Assistant has not been approved by an administrator yet', 409),
        STATUS_REVOKED: (ASSISTANT_REVOKED, 'Assistant approval has been revoked; new requests are rejected', 409),
        STATUS_REJECTED: (ASSISTANT_REJECTED, 'Assistant publication was rejected by an administrator', 409),
    }
    code, message, http_status = code_map.get(
        status, ('ASSISTANT_NOT_APPROVED', f'Assistant is not approved (status={status})', 409)
    )
    raise DelegationError(code, message, http_status)


def check_connection_pin(connection: DelegationConnection | None, model: str) -> dict[str, Any]:
    """Decision 3: is the pinned funded connection allowed to serve *model*?"""
    if connection is None:
        raise DelegationError(
            CONNECTION_NOT_FOUND,
            'The assistant is pinned to a funding connection that no longer exists',
            500,
        )
    if connection.status != 'active':
        raise DelegationError(
            CONNECTION_DISABLED,
            f'Funding connection {connection.id} is {connection.status}',
            409,
        )
    allowed = list(connection.allowed_models or [])
    if model not in allowed:
        raise DelegationError(
            MODEL_NOT_ALLOWED,
            f'Model {model!r} is not in the allow-list of funding connection {connection.id}',
            403,
        )
    if not connection.api_key_encrypted:
        raise DelegationError(
            CONNECTION_CREDENTIAL_UNAVAILABLE,
            f'Funding connection {connection.id} has no sealed credential',
            503,
        )
    return {
        'connection_id': connection.id,
        'connection_status': connection.status,
        'model': model,
        'model_allowed': True,
        'credential_sealed': True,
        'funding_owner_id': connection.owner_id,
    }


def build_authz_detail(
    principal: Principal,
    assistant: DelegationAssistant,
    connection: DelegationConnection | None,
) -> dict[str, Any]:
    """Run all three decisions and return the recorded snapshot.

    Raises :class:`DelegationError` on the first failed check; the router
    records a ``run.denied`` audit event for those.
    """
    runner_decision = check_runner(principal)
    approval_decision = check_publication(assistant)
    connection_decision = check_connection_pin(connection, assistant.model)
    return {
        'checked_at': datetime.now(timezone.utc).isoformat(),
        'creator': {
            'creator_id': assistant.creator_id,
            'creator_name': assistant.creator_name,
            # Running does not require being the creator; identity is recorded.
            'creator_is_runner': principal.id == assistant.creator_id,
        },
        'runner': runner_decision,
        'approval': approval_decision,
        'underlying_model_connection': connection_decision,
    }


def record_audit(
    db: Session,
    principal: Principal | None,
    action: str,
    target_type: str,
    target_id: str,
    result: str = 'success',
    detail: dict[str, Any] | None = None,
    actor_override: Principal | None = None,
) -> DelegationAuditLog:
    actor = actor_override or principal
    entry = DelegationAuditLog(
        actor_id=(actor.id if actor else '') or '',
        actor_name=(actor.name if actor else '') or '',
        actor_role=(actor.role if actor else '') or '',
        action=action,
        target_type=target_type,
        target_id=target_id,
        result=result,
        detail=detail or {},
    )
    db.add(entry)
    return entry

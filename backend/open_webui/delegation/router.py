"""FastAPI router for restricted inference delegation.

Mounted at ``/api/v1/delegation`` in the Open WebUI application.  The router
is also usable standalone (verification harnesses build a small app and
override :func:`get_principal`).
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from open_webui.delegation import runner, service
from open_webui.delegation.db import get_db
from open_webui.delegation.errors import DelegationError
from open_webui.delegation.permissions import require_admin
from open_webui.delegation.principal import Principal
from open_webui.delegation.schemas import (
    ApprovalAction,
    AssistantCreate,
    AssistantOut,
    AssistantUpdate,
    AuditOut,
    ConnectionCatalogItem,
    ConnectionCreate,
    ConnectionOut,
    ConnectionUpdate,
    RunCreate,
    RunOut,
    UsageReport,
    assistant_out,
    audit_out,
    catalog_item,
    connection_out,
    run_out,
)

log = logging.getLogger('open_webui.delegation.router')

router = APIRouter()


# ---------------------------------------------------------------------------
# Principal resolution
# ---------------------------------------------------------------------------

try:  # Integrated Open WebUI authentication (JWT or sk- API key).
    from open_webui.utils.auth import get_current_user as _owui_get_current_user

    async def get_principal(user=Depends(_owui_get_current_user)) -> Principal:
        return Principal.from_owui_user(user)

    _PRINCIPAL_MODE = 'openwebui'
except BaseException as _auth_import_exc:  # pragma: no cover - minimal envs
    log.warning('Open WebUI auth unavailable for delegation router (%s); using header fallback', _auth_import_exc)

    async def get_principal(request: Request) -> Principal:
        # Standalone/test fallback only.  In the shipped application the
        # Open WebUI dependency above is used and this branch is never hit.
        user_id = request.headers.get('x-delegation-user-id', '')
        if not user_id:
            raise DelegationError('NOT_AUTHENTICATED', 'Authentication required', 401)
        return Principal(
            id=user_id,
            email=request.headers.get('x-delegation-user-email'),
            name=request.headers.get('x-delegation-user-name', user_id),
            role=request.headers.get('x-delegation-user-role', 'user'),
        )

    _PRINCIPAL_MODE = 'header-fallback'


def principal_mode() -> str:
    return _PRINCIPAL_MODE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assistant_outs(db: Session, rows: list[Any]) -> list[AssistantOut]:
    connections = {c.id: c for c in service.list_connections(db)}
    return [assistant_out(row, connections.get(row.connection_id)) for row in rows]


# ---------------------------------------------------------------------------
# Funding connections (administrator only for secrets-management endpoints)
# ---------------------------------------------------------------------------


@router.get('/connections/catalog', response_model=list[ConnectionCatalogItem], tags=['delegation-connections'])
def get_connection_catalog(
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    """Non-secret catalog of active funded connections for assistant authors."""
    # Any authenticated employee may read the catalog; it contains no keys.
    return [catalog_item(c) for c in service.list_connection_catalog(db)]


@router.post('/connections', response_model=ConnectionOut, status_code=201, tags=['delegation-connections'])
def create_connection(
    payload: ConnectionCreate,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    return connection_out(service.create_connection(db, principal, payload))


@router.get('/connections', response_model=list[ConnectionOut], tags=['delegation-connections'])
def list_connections(
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    require_admin(principal)
    return [connection_out(c) for c in service.list_connections(db)]


@router.get('/connections/{connection_id}', response_model=ConnectionOut, tags=['delegation-connections'])
def get_connection(
    connection_id: str,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    require_admin(principal)
    row = service.get_connection(db, connection_id)
    if row is None:
        raise DelegationError('CONNECTION_NOT_FOUND', f'Connection {connection_id} not found', 404)
    return connection_out(row)


@router.patch('/connections/{connection_id}', response_model=ConnectionOut, tags=['delegation-connections'])
def update_connection(
    connection_id: str,
    payload: ConnectionUpdate,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    return connection_out(service.update_connection(db, principal, connection_id, payload))


# ---------------------------------------------------------------------------
# Published assistants
# ---------------------------------------------------------------------------


@router.post('/assistants', response_model=AssistantOut, status_code=201, tags=['delegation-assistants'])
def create_assistant(
    payload: AssistantCreate,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    row = service.create_assistant(db, principal, payload)
    connection = service.get_connection(db, row.connection_id)
    return assistant_out(row, connection)


@router.get('/assistants', response_model=list[AssistantOut], tags=['delegation-assistants'])
def list_assistants(
    scope: str = 'published',
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    return _assistant_outs(db, service.list_assistants(db, principal, scope))


@router.get('/assistants/{assistant_id}', response_model=AssistantOut, tags=['delegation-assistants'])
def get_assistant(
    assistant_id: str,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    row = service.get_visible_assistant(db, principal, assistant_id)
    connection = service.get_connection(db, row.connection_id)
    return assistant_out(row, connection)


@router.patch('/assistants/{assistant_id}', response_model=AssistantOut, tags=['delegation-assistants'])
def update_assistant(
    assistant_id: str,
    payload: AssistantUpdate,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    row = service.update_assistant(db, principal, assistant_id, payload)
    connection = service.get_connection(db, row.connection_id)
    return assistant_out(row, connection)


@router.delete('/assistants/{assistant_id}', status_code=204, tags=['delegation-assistants'])
def delete_assistant(
    assistant_id: str,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    service.delete_assistant(db, principal, assistant_id)
    return None


@router.post('/assistants/{assistant_id}/approval', response_model=AssistantOut, tags=['delegation-approvals'])
async def approve_or_revoke(
    assistant_id: str,
    payload: ApprovalAction,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    row = service.decide_approval(db, principal, assistant_id, payload.action, payload.reason)
    if payload.action == 'revoke':
        # Immediately mark in-flight runs and signal their executor tasks so
        # the provider calls are aborted and each run reaches a terminal state.
        run_ids = service.mark_inflight_runs_cancelled(db, assistant_id, 'assistant_revoked')
        runner.cancel_run_tasks(run_ids)
    connection = service.get_connection(db, row.connection_id)
    return assistant_out(row, connection)


# ---------------------------------------------------------------------------
# Delegated runs
# ---------------------------------------------------------------------------


@router.post('/assistants/{assistant_id}/runs', response_model=RunOut, status_code=202, tags=['delegation-runs'])
async def create_run(
    assistant_id: str,
    payload: RunCreate,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    try:
        run = service.create_run(db, principal, assistant_id, payload)
    except DelegationError as exc:
        service.record_denied(db, principal, 'run.create', 'assistant', assistant_id, exc)
        raise
    runner.schedule_run(run.id)
    return run_out(run)


@router.get('/runs', response_model=list[RunOut], tags=['delegation-runs'])
def list_runs(
    assistant_id: str | None = None,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    return [run_out(r) for r in service.list_runs(db, principal, assistant_id)]


@router.get('/runs/{run_id}', response_model=RunOut, tags=['delegation-runs'])
def get_run(
    run_id: str,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    return run_out(service.get_visible_run(db, principal, run_id))


@router.post('/runs/{run_id}/cancel', response_model=RunOut, tags=['delegation-runs'])
async def cancel_run(
    run_id: str,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    run = service.request_cancel_run(db, principal, run_id)
    runner.cancel_run_task(run.id)
    return run_out(run)


# ---------------------------------------------------------------------------
# Administrator reporting / audit
# ---------------------------------------------------------------------------


@router.get('/admin/usage', response_model=UsageReport, tags=['delegation-admin'])
def admin_usage(
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    require_admin(principal)
    return service.usage_report(db)


@router.get('/admin/audit', response_model=list[AuditOut], tags=['delegation-admin'])
def admin_audit(
    target_id: str | None = None,
    limit: int = 200,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_principal),
):
    require_admin(principal)
    limit = max(1, min(limit, 1000))
    return [audit_out(row) for row in service.list_audit_log(db, limit=limit, target_id=target_id)]

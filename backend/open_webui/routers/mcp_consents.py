"""REST API for revocable per-App/per-Connection read-only MCP tool grants.

All endpoints are scoped to the authenticated user: a user can only list,
create and revoke their own grants.  Grants never carry parameter data and
the audit endpoints return only redacted consent events.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status
from open_webui.models.mcp_consents import MCPToolConsents
from open_webui.models.users import UserModel
from open_webui.utils.auth import get_verified_user
from open_webui.utils.mcp_consent_service import grant_readonly_for_server
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

router = APIRouter()


class MCPConsentGrantForm(BaseModel):
    # The MCP connection id used in ``server:mcp:<server_id>`` tool ids.
    # When omitted, app_id is used as the server id.
    server_id: str | None = Field(default=None, min_length=1, max_length=500)
    # Optional explicit boundary ids (otherwise derived from the connection).
    app_id: str | None = Field(default=None, min_length=1, max_length=200)
    connection_id: str | None = Field(default=None, min_length=1, max_length=300)


class MCPConsentRevokeForm(BaseModel):
    grant_id: str | None = Field(default=None, max_length=100)
    app_id: str | None = Field(default=None, min_length=1, max_length=200)
    connection_id: str | None = Field(default=None, min_length=1, max_length=300)


@router.get('/')
async def list_mcp_consents(
    app_id: str | None = None,
    connection_id: str | None = None,
    user: UserModel = Depends(get_verified_user),
):
    grants = await MCPToolConsents.list_grants(user.id, app_id=app_id, connection_id=connection_id)
    return {'grants': grants}


@router.post('/')
async def create_mcp_consent(
    form_data: MCPConsentGrantForm,
    request: Request,
    user: UserModel = Depends(get_verified_user),
):
    server_id = form_data.server_id or form_data.app_id
    if not server_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail='server_id (or app_id) is required',
        )
    try:
        grant = await grant_readonly_for_server(
            request,
            user,
            server_id,
            app_id=form_data.app_id,
            connection_id=form_data.connection_id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        log.exception('Failed to create MCP consent grant')
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f'Unable to snapshot MCP tools for authorization: {type(exc).__name__}',
        ) from exc
    return {'status': True, 'grant': grant.to_dict()}


@router.delete('/{grant_id}')
async def revoke_mcp_consent(
    grant_id: str,
    user: UserModel = Depends(get_verified_user),
):
    revoked = await MCPToolConsents.revoke_grant(grant_id, user_id=user.id)
    if not revoked:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Consent grant not found')
    return {'status': True}


@router.post('/revoke')
async def revoke_mcp_consent_by_scope(
    form_data: MCPConsentRevokeForm,
    user: UserModel = Depends(get_verified_user),
):
    if form_data.grant_id:
        revoked = await MCPToolConsents.revoke_grant(form_data.grant_id, user_id=user.id)
    elif form_data.app_id and form_data.connection_id:
        grant = await MCPToolConsents.revoke_scope(user.id, form_data.app_id, form_data.connection_id)
        revoked = grant is not None
    else:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail='Provide grant_id or both app_id and connection_id',
        )
    if not revoked:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Consent grant not found')
    return {'status': True}


@router.get('/audit')
async def list_mcp_consent_audit(
    limit: int = 100,
    user: UserModel = Depends(get_verified_user),
):
    events = await MCPToolConsents.list_audit(user.id, limit=limit)
    return {'events': events}

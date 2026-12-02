"""Runtime bridge for MCP read-only consent.

Connects the stdlib decision engine
(:mod:`open_webui.utils.mcp_consent`) to Open WebUI's persisted grants and
audit table, and provides the identity mapping between an MCP connection
configuration and the engine's ``(user_id, app_id, connection_id)`` boundary.

Every function here fails *closed* for authorization purposes but never breaks
the chat pipeline: if the consent subsystem is unavailable the caller falls
back to the existing per-call approval gate.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from fastapi import HTTPException
from loguru import logger
from open_webui.models.mcp_consents import MCPToolConsents
from open_webui.utils.mcp_consent import (
    EVENT_CALL_ALLOWED,
    EVENT_CONFIRMATION_REQUIRED,
    AuditEvent,
    CallRequest,
    ConsentDecision,
    ConsentScope,
    ToolDescriptor,
    canonical_json,
    evaluate_consent,
    sha256_hex,
)

log = logging.getLogger(__name__)


def mcp_connection_identity(connection: Mapping[str, Any], server_id: str) -> tuple[str, str]:
    """Map a resolved ``tool_server.connections`` MCP entry to App/Connection ids.

    In the current product an MCP server registration *is* a connection whose
    stable identifier is ``info.id`` (the UI calls it the "Connection ID" and
    uses it in ``server:mcp:<id>`` tool ids and MCP-app bindings).  The
    consent model nevertheless keeps App and Connection as separate boundary
    dimensions:

    * ``app_id``     — the MCP App/server application identity (defaults to the
      registered ``info.id``; an explicit ``info.app_id`` wins).
    * ``connection_id`` — the specific configured endpoint connection.  Explicit
      ``connection_id``/``id`` fields win; otherwise a stable opaque id is
      derived from the endpoint (URL, or the Tether target), so changing the
      endpoint changes the consent boundary while rotating credentials does
      not.

    The acceptance simulation exercises distinct app/connection ids directly.
    """
    info = connection.get('info') if isinstance(connection.get('info'), Mapping) else {}
    info = info or {}

    app_id = str(info.get('app_id') or connection.get('app_id') or server_id or 'mcp-app')

    explicit_connection = connection.get('connection_id') or info.get('connection_id') or connection.get('id')
    if explicit_connection:
        connection_id = str(explicit_connection)
    else:
        endpoint = connection.get('url')
        if not endpoint:
            tether = connection.get('tether')
            if isinstance(tether, Mapping) and tether.get('device_id'):
                endpoint = f'tether://{tether.get("device_id")}/{tether.get("service") or "mcp"}'
        if not endpoint:
            endpoint = server_id
        connection_id = 'conn_' + sha256_hex(canonical_json({'endpoint': str(endpoint)}))[:16]

    return app_id, connection_id


def target_from_tool(tool: Mapping[str, Any] | None) -> dict[str, str] | None:
    """Return the consent target stamped onto an MCP tool dict at load time."""
    if not isinstance(tool, Mapping):
        return None
    target = tool.get('mcp')
    if not isinstance(target, Mapping):
        return None
    app_id = target.get('app_id')
    connection_id = target.get('connection_id')
    tool_name = target.get('tool_name')
    server_id = target.get('server_id')
    if not app_id or not connection_id or not tool_name:
        return None
    return {
        'server_id': str(server_id or app_id),
        'app_id': str(app_id),
        'connection_id': str(connection_id),
        'tool_name': str(tool_name),
    }


async def inventory_from_client(client: Any) -> dict[str, ToolDescriptor]:
    """Build the current tool inventory from a connected MCPClient."""
    definitions = getattr(client, 'tool_definitions', None) or {}
    inventory: dict[str, ToolDescriptor] = {}
    if isinstance(definitions, Mapping):
        for name, definition in definitions.items():
            if isinstance(name, str):
                inventory[name] = ToolDescriptor.from_mcp_definition(name, definition)
    return inventory


def _request_from_decision_context(
    *,
    metadata: Mapping[str, Any],
    target: Mapping[str, str],
    params: Mapping[str, Any],
) -> CallRequest:
    user_id = str(metadata.get('user_id') or '')
    # The authenticated caller is the session owner in the production chat
    # path; chat access control already rejects cross-user chat access.
    return CallRequest(
        user_id=user_id,
        app_id=target['app_id'],
        connection_id=target['connection_id'],
        tool_name=target['tool_name'],
        arguments=dict(params),
        session_id=metadata.get('session_id') if isinstance(metadata.get('session_id'), str) else None,
        session_owner_id=user_id or None,
    )


async def peek_mcp_consent(
    *,
    metadata: Mapping[str, Any],
    tool: Mapping[str, Any] | None,
    params: Mapping[str, Any],
) -> ConsentDecision | None:
    """Evaluate consent for one MCP call without writing an audit event.

    Returns ``None`` when the tool is not an consent-aware MCP tool or the
    caller identity is unavailable; callers then use the legacy gate.
    """
    target = target_from_tool(tool)
    if target is None:
        return None
    user_id = metadata.get('user_id')
    if not user_id:
        return None

    try:
        inventory = await inventory_from_client(tool.get('client'))  # type: ignore[union-attr]
        if target['tool_name'] not in inventory:
            # Fall back to the resolved spec carried on the tool dict.
            spec = tool.get('spec') if isinstance(tool, Mapping) else None
            inventory[target['tool_name']] = ToolDescriptor.from_spec(
                spec if isinstance(spec, Mapping) else {'name': target['tool_name']}
            )

        scope = ConsentScope(str(user_id), target['app_id'], target['connection_id'])
        grant = await MCPToolConsents.get_active_grant(scope.user_id, scope.app_id, scope.connection_id)
        latest = await MCPToolConsents.get_latest_grant(scope.user_id, scope.app_id, scope.connection_id)
        request = _request_from_decision_context(metadata=metadata, target=target, params=params)
        return evaluate_consent(request, inventory, grant, latest_grant=latest)
    except Exception:
        log.exception('MCP consent peek failed; falling back to the approval gate')
        return None


async def evaluate_and_audit_mcp_consent(
    *,
    metadata: Mapping[str, Any],
    tool: Mapping[str, Any] | None,
    params: Mapping[str, Any],
) -> ConsentDecision | None:
    """Evaluate consent and persist the redacted decision audit event."""
    decision = await peek_mcp_consent(metadata=metadata, tool=tool, params=params)
    if decision is None:
        return None

    try:
        event = AuditEvent(
            event_type=EVENT_CALL_ALLOWED if decision.allowed else EVENT_CONFIRMATION_REQUIRED,
            user_id=decision.scope.user_id,
            app_id=decision.scope.app_id,
            connection_id=decision.scope.connection_id,
            session_id=metadata.get('session_id') if isinstance(metadata.get('session_id'), str) else None,
            tool_name=decision.tool_name,
            grant_id=decision.grant_id,
            decision=decision.decision,
            reason=decision.reason,
            risk_codes=list(decision.risk_codes),
        )
        await MCPToolConsents.append_audit(event)
        logger.bind(mcp_consent_audit=True).info(
            'mcp consent decision user={} app={} connection={} tool={} decision={} reason={}',
            decision.scope.user_id,
            decision.scope.app_id,
            decision.scope.connection_id,
            decision.tool_name,
            decision.decision,
            decision.reason,
        )
    except Exception:
        log.warning('Failed to record MCP consent audit event', exc_info=True)
    return decision


async def grant_readonly_for_server(
    request: Any,
    user: Any,
    server_id: str,
    *,
    app_id: str | None = None,
    connection_id: str | None = None,
) -> Any:
    """Connect to an MCP connection, snapshot its read-only tools and grant.

    Used by the consent REST endpoint and by the tool-call resolve flow when
    the user checks "remember read-only authorization".  The inventory is
    always fetched server-side from the live connection; client-supplied tool
    lists are never trusted for the snapshot.
    """
    # Lazy import: utils.tools pulls in the broader tool stack.
    from open_webui.utils.tools import connect_mcp_server

    result = await connect_mcp_server(request, server_id, user, {})
    if result is None:
        raise HTTPException(status_code=404, detail='MCP connection not found or access denied')

    client, tool_specs, connection = result
    try:
        resolved_app, resolved_connection = mcp_connection_identity(connection or {}, server_id)
        final_app_id = app_id or resolved_app
        final_connection_id = connection_id or resolved_connection

        inventory = await inventory_from_client(client)
        if not inventory:
            inventory = {
                spec['name']: ToolDescriptor.from_spec(spec)
                for spec in tool_specs
                if isinstance(spec, Mapping) and spec.get('name')
            }
        if not inventory:
            raise HTTPException(status_code=502, detail='MCP connection advertised no tools')

        scope = ConsentScope(user.id, final_app_id, final_connection_id)
        grant = await MCPToolConsents.create_grant(scope, inventory, source='user_prompt')
        await MCPToolConsents.append_audit(
            AuditEvent(
                event_type='mcp_consent.granted',
                user_id=scope.user_id,
                app_id=scope.app_id,
                connection_id=scope.connection_id,
                decision='allow',
                reason='grant_match',
                grant_id=grant.id,
                tool_names=sorted(grant.tools.keys()),
            )
        )
        return grant
    finally:
        await client.disconnect()

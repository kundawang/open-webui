"""Restricted, short-lived trust for MCP App tool calls.

The MCP App iframe calls back into Open WebUI through ``/tools/id/{id}/mcp/app/rpc``.
Historically the frontend asked for a confirmation on *every* ``tools/call`` even
when the chat used ``Full access``, which makes a 2-second progress poll unusable.

This module implements the narrow exemption policy:

* default is still per-call confirmation (no grant -> confirm);
* a user may grant standing trust only for a tool that Open WebUI itself has
  verified as read-only through server-side policy (an operator-configured
  allowlist / connection config) -- never through the MCP server's own
  ``annotations.readOnlyHint`` or ``_meta`` claims, which are untrusted data;
* every call is re-checked server-side against the authenticated user, the app
  binding/instance, the chat, the tool identity fingerprint and the exact
  argument fingerprint;
* any of the following immediately falls back to confirmation: changed
  arguments, a changed/replaced tool definition, a write/unclassified tool, a
  different chat or app instance, an expired TTL, or a revoked grant;
* grants are short-lived (presets up to 30 minutes) and revocable at once.

The matching logic in :func:`evaluate_scope` is pure so the recorded
20-poll / parameter-change / revocation scenario can be replayed without a
database or network.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Mapping, Optional

# Config key holding the operator-managed read-only allowlist:
# ``{server_id: [tool_name, ...]}``. This is written through the admin API and
# lives in Open WebUI's own database; an MCP server can never modify it.
READONLY_POLICY_CONFIG_KEY = 'chat.mcp_app.readonly_tools'

# Short validity presets offered in the confirmation dialog (seconds).
TRUST_TTL_CHOICES: tuple[int, ...] = (300, 600, 900, 1800)
DEFAULT_TRUST_TTL_SECONDS = 600
MAX_TRUST_TTL_SECONDS = 1800
MIN_TRUST_TTL_SECONDS = 60

# One-time approvals back the classic "Allow once" button when the RPC endpoint
# enforces confirmation server-side. They are bound to one exact call and expire
# quickly.
ONCE_APPROVAL_TTL_SECONDS = 120

# Decision reasons surfaced to the frontend / acceptance recording.
REASON_TRUSTED = 'trusted'
REASON_ONCE_APPROVED = 'once_approved'
REASON_NO_GRANT = 'no_grant'
REASON_EXPIRED = 'expired'
REASON_REVOKED = 'revoked'
REASON_ARGS_CHANGED = 'args_changed'
REASON_TOOL_CHANGED = 'tool_changed'
REASON_SCOPE_MISMATCH = 'scope_mismatch'
REASON_NOT_READONLY = 'tool_not_readonly'
REASON_BAD_TTL = 'invalid_ttl'
REASON_SESSION = 'session_invalid'

DECISION_ALLOW = 'allow'
DECISION_CONFIRM = 'confirm'


def canonical_json(value: Any) -> str:
    """Deterministic JSON encoding used for fingerprints.

    ``sort_keys`` makes argument/definition comparison independent of key order
    (the same convention as ``tool_permissions.tool_permission_fingerprint``).
    """
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def arguments_fingerprint(arguments: Any) -> str:
    """Fingerprint of the exact call arguments.

    Polling calls repeat identical arguments; changing any value (e.g. a task
    id or a flag) changes the fingerprint and restores confirmation.
    """
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        # The router validates dict arguments; keep a stable representation for
        # defensive callers.
        arguments = {'__arguments__': arguments}
    return sha256_hex(canonical_json(arguments))


def tool_identity_fingerprint(tool_definition: Mapping[str, Any] | None) -> str:
    """Fingerprint of the server-supplied tool identity/definition.

    The whole definition is hashed (name, schema, description, annotations and
    ``_meta``). A server that swaps the polling tool for a different one or edits
    its schema/metadata between calls changes the fingerprint, so a previously
    trusted grant no longer matches. The fingerprint is an identity check; it
    is *not* used to decide read-only status.
    """
    return sha256_hex(canonical_json(dict(tool_definition or {})))


def validate_trust_ttl(ttl_seconds: Any) -> int:
    """Validate a requested grant lifetime.

    Accepts the UI presets and any integer within [60, 1800] seconds so API
    clients can pick a custom short window; never allows long-lived trust.
    """
    if type(ttl_seconds) is not int or isinstance(ttl_seconds, bool):
        raise ValueError('Trust duration must be an integer number of seconds')
    if ttl_seconds < MIN_TRUST_TTL_SECONDS or ttl_seconds > MAX_TRUST_TTL_SECONDS:
        raise ValueError(f'Trust duration must be between {MIN_TRUST_TTL_SECONDS} and {MAX_TRUST_TTL_SECONDS} seconds')
    return ttl_seconds


def normalize_readonly_policy(raw: Any) -> dict[str, frozenset[str]]:
    """Validate the stored operator policy into ``{server_id: {tool_name}}``."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        return {}
    policy: dict[str, frozenset[str]] = {}
    for server_id, tools in raw.items():
        if not isinstance(server_id, str) or not server_id:
            continue
        names: set[str] = set()
        if isinstance(tools, str):
            tools = [part.strip() for part in tools.split(',')]
        if isinstance(tools, (list, tuple, set)):
            for name in tools:
                if isinstance(name, str) and name.strip():
                    names.add(name.strip())
        if names:
            policy[server_id] = frozenset(names)
    return policy


def connection_readonly_tools(connection: Mapping[str, Any] | None) -> frozenset[str]:
    """Read the operator-configured read-only tool list on one MCP connection.

    This is Open WebUI configuration (admin-configured tool server), not data
    supplied by the MCP server itself.
    """
    if not isinstance(connection, Mapping):
        return frozenset()
    config = connection.get('config')
    if not isinstance(config, Mapping):
        return frozenset()
    raw = config.get('read_only_tools', [])
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(',')]
    if not isinstance(raw, (list, tuple, set)):
        return frozenset()
    return frozenset(name.strip() for name in raw if isinstance(name, str) and name.strip())


@dataclass(frozen=True)
class ReadonlyClassification:
    verified: bool
    source: Optional[str]  # 'server_policy' | 'connection_config' | None

    @property
    def trust_available(self) -> bool:
        return self.verified


def classify_readonly(
    server_id: str,
    tool_name: str,
    policy: Mapping[str, Any] | None = None,
    connection: Mapping[str, Any] | None = None,
) -> ReadonlyClassification:
    """Decide whether ``tool_name`` is a server-verified read-only tool.

    The decision deliberately ignores MCP-provided self-descriptions
    (``annotations.readOnlyHint``, ``_meta.readOnly``, ...). An MCP server is
    untrusted with respect to authorization: a write tool can claim to be
    read-only. Only operator-controlled Open WebUI configuration qualifies:

    1. the global ``chat.mcp_app.readonly_tools`` allowlist, or
    2. the ``config.read_only_tools`` list on the configured MCP connection.
    """
    normalized = normalize_readonly_policy(policy)
    if tool_name in normalized.get(server_id, frozenset()):
        return ReadonlyClassification(True, 'server_policy')
    if tool_name in connection_readonly_tools(connection):
        return ReadonlyClassification(True, 'connection_config')
    return ReadonlyClassification(False, None)


@dataclass(frozen=True)
class CallScope:
    """The identity context a grant is bound to."""

    user_id: str
    chat_id: str
    instance_id: str
    server_id: str
    app_tool_name: str
    binding: str
    tool_name: str
    arguments_fingerprint: str
    tool_fingerprint: str

    @classmethod
    def build(
        cls,
        *,
        user_id: str,
        chat_id: str | None,
        instance_id: str | None,
        server_id: str,
        app_tool_name: str,
        binding: str,
        tool_name: str,
        arguments: Any,
        tool_definition: Mapping[str, Any] | None,
    ) -> 'CallScope':
        # Older embeds/requestors may not carry an instance id; fall back to the
        # server/tool binding which is still a server-minted HMAC identity.
        instance = instance_id or binding or ''
        return cls(
            user_id=user_id or '',
            chat_id=chat_id or '',
            instance_id=instance,
            server_id=server_id or '',
            app_tool_name=app_tool_name or '',
            binding=binding or '',
            tool_name=tool_name or '',
            arguments_fingerprint=arguments_fingerprint(arguments),
            tool_fingerprint=tool_identity_fingerprint(tool_definition),
        )


@dataclass(frozen=True)
class GrantSnapshot:
    """Minimal grant/approval view used by :func:`evaluate_scope`.

    The DB model is adapted to this shape by the model layer; tests can build
    it directly.
    """

    id: str
    kind: str  # 'trust' | 'once'
    user_id: str
    chat_id: str
    instance_id: str
    server_id: str
    app_tool_name: str
    binding: str
    tool_name: str
    args_fingerprint: str
    tool_fingerprint: str
    expires_at: int
    revoked_at: Optional[int] = None
    consumed_at: Optional[int] = None


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    grant_id: Optional[str] = None

    @property
    def allowed(self) -> bool:
        return self.action == DECISION_ALLOW


def _scope_matches(grant: GrantSnapshot, scope: CallScope) -> bool:
    return (
        grant.user_id == scope.user_id
        and grant.chat_id == scope.chat_id
        and grant.instance_id == scope.instance_id
        and grant.server_id == scope.server_id
        and grant.app_tool_name == scope.app_tool_name
        and grant.binding == scope.binding
        and grant.tool_name == scope.tool_name
    )


def evaluate_scope(
    scope: CallScope,
    grants: list[GrantSnapshot],
    *,
    now: int | None = None,
    kinds: tuple[str, ...] = ('trust', 'once'),
) -> Decision:
    """Find a usable grant/approval for ``scope`` and explain every rejection.

    Returns the first matching usable credential (trust grants take precedence
    over one-time approvals) or a ``confirm`` decision with the most specific
    reason. The function is pure and never raises.
    """
    current = int(time.time()) if now is None else int(now)
    candidates = [g for g in grants if g.kind in kinds]

    # Prefer a standing trust grant that fully matches.
    for grant in candidates:
        if grant.kind != 'trust':
            continue
        if not _scope_matches(grant, scope):
            continue
        if grant.revoked_at is not None:
            return Decision(DECISION_CONFIRM, REASON_REVOKED, grant.id)
        if grant.expires_at <= current:
            return Decision(DECISION_CONFIRM, REASON_EXPIRED, grant.id)
        if grant.args_fingerprint != scope.arguments_fingerprint:
            return Decision(DECISION_CONFIRM, REASON_ARGS_CHANGED, grant.id)
        if grant.tool_fingerprint != scope.tool_fingerprint:
            return Decision(DECISION_CONFIRM, REASON_TOOL_CHANGED, grant.id)
        return Decision(DECISION_ALLOW, REASON_TRUSTED, grant.id)

    # One-time approvals (explicit "Allow once" after a dialog).
    for grant in candidates:
        if grant.kind != 'once':
            continue
        if not _scope_matches(grant, scope):
            continue
        if grant.consumed_at is not None or grant.revoked_at is not None:
            return Decision(DECISION_CONFIRM, REASON_REVOKED, grant.id)
        if grant.expires_at <= current:
            return Decision(DECISION_CONFIRM, REASON_EXPIRED, grant.id)
        if grant.args_fingerprint != scope.arguments_fingerprint:
            return Decision(DECISION_CONFIRM, REASON_ARGS_CHANGED, grant.id)
        if grant.tool_fingerprint != scope.tool_fingerprint:
            return Decision(DECISION_CONFIRM, REASON_TOOL_CHANGED, grant.id)
        return Decision(DECISION_ALLOW, REASON_ONCE_APPROVED, grant.id)

    # No credential matched the full scope. Distinguish why for the UI so the
    # user understands which safety boundary fired.
    same_scope_any = [g for g in candidates if _scope_matches(g, scope)]
    if not same_scope_any:
        # A credential exists for the same user/server/tool but a different
        # chat/instance/binding -> cross-chat or cross-instance isolation.
        related = [
            g
            for g in candidates
            if g.user_id == scope.user_id and g.server_id == scope.server_id and g.tool_name == scope.tool_name
        ]
        if related and any(g.chat_id != scope.chat_id for g in related):
            return Decision(DECISION_CONFIRM, REASON_SCOPE_MISMATCH)
        return Decision(DECISION_CONFIRM, REASON_NO_GRANT)

    grant = same_scope_any[0]
    if grant.revoked_at is not None:
        return Decision(DECISION_CONFIRM, REASON_REVOKED, grant.id)
    if grant.expires_at <= current:
        return Decision(DECISION_CONFIRM, REASON_EXPIRED, grant.id)
    if grant.args_fingerprint != scope.arguments_fingerprint:
        return Decision(DECISION_CONFIRM, REASON_ARGS_CHANGED, grant.id)
    if grant.tool_fingerprint != scope.tool_fingerprint:
        return Decision(DECISION_CONFIRM, REASON_TOOL_CHANGED, grant.id)
    return Decision(DECISION_CONFIRM, REASON_NO_GRANT, grant.id)

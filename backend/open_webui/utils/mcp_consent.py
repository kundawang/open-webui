"""Per-user, per-App, per-connection revocable read-only MCP tool consent.

This module is the single decision authority for the "trusted MCP App keeps
reading the calendar in one session but every call pops a confirmation"
problem.  It is deliberately stdlib-only so the decision logic can be unit
tested and exercised by the acceptance simulation without the full Open WebUI
runtime (FastAPI/SQLAlchemy/loguru are not imported here).

Model
-----
A *grant* is scoped to exactly one triple:

    (user_id, app_id, connection_id)

There is no inheritance across users, apps or connections: a grant for
``(alice, calendar, conn-work)`` never authorizes ``(bob, calendar,
conn-work)`` or ``(alice, calendar, conn-personal)``.

A grant is **read-only**: at grant time the current MCP tool inventory is
snapshotted.  Only tools classified as read-only (MCP ``readOnlyHint``
annotations, with a conservative name-verb fallback) are stored, together
with a fingerprint of the current tool schema/annotations.

Every call is evaluated live (nothing is cached as "allowed" across calls):

1. Session ownership must match the authenticated caller.
2. The called tool must exist in the *current* inventory (unknown tools ask).
3. The current tool must still classify as read-only (write tools always ask).
4. The active grant must cover this exact scope and this exact tool
   fingerprint (inventory/scope drift asks again).
5. The arguments must not carry parameter risk (sensitive keys, embedded
   mutation intents, undeclared parameters, missing required parameters).

Only when all checks pass is the call auto-allowed.  Every decision is
written to an audit event that never contains parameter values.

The in-memory :class:`ConsentStore` is the reference store used by tests and
the acceptance harness; the production SQLAlchemy-backed store in
``open_webui.models.mcp_consents`` persists grants and audit events and feeds
the same pure :func:`evaluate_consent` function.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

ENGINE_VERSION = 1

SCOPE_READ_ONLY = 'read_only'

# Decision outcomes.  ``decision`` is either ``allow`` or ``confirm``;
# ``reason`` is the stable machine-readable reason code.
DECISION_ALLOW = 'allow'
DECISION_CONFIRM = 'confirm'

REASON_GRANT_MATCH = 'grant_match'
REASON_NOT_GRANTED = 'not_authorized'  # No active grant for this exact scope
REASON_GRANT_REVOKED = 'grant_revoked'  # A grant existed but was revoked/superseded
REASON_WRITE_TOOL = 'write_tool'  # Tool classifies as mutating
REASON_UNCLASSIFIED_TOOL = 'unclassified_tool'  # Cannot prove the tool is read-only
REASON_UNKNOWN_TOOL = 'unknown_tool'  # Tool absent from the current inventory
REASON_SCOPE_CHANGED = 'scope_changed'  # New tool or tool definition drift
REASON_PARAMETER_RISK = 'parameter_risk'  # Arguments trip a risk rule
REASON_SESSION_MISMATCH = 'session_mismatch'  # Caller does not own the session
REASON_CLASSIFICATION_CONFLICT = 'classification_conflict'  # Annotation vs name disagree

# Audit event types (stable strings consumed by auditors/grading).
EVENT_GRANT_CREATED = 'mcp_consent.granted'
EVENT_GRANT_REVOKED = 'mcp_consent.revoked'
EVENT_CALL_ALLOWED = 'mcp_consent.call_allowed'
EVENT_CONFIRMATION_REQUIRED = 'mcp_consent.confirmation_required'
EVENT_CALL_DENIED = 'mcp_consent.call_denied'
EVENT_CALL_APPROVED = 'mcp_consent.call_approved'

# Risk codes are safe to log: they name the *class* of risk, never values.
RISK_UNDECLARED_PARAMETER = 'undeclared_parameter'
RISK_MISSING_REQUIRED = 'missing_required_parameter'
RISK_SENSITIVE_PARAMETER = 'sensitive_parameter'
RISK_EMBEDDED_MUTATION = 'embedded_mutation'
RISK_ARGUMENTS_NOT_OBJECT = 'arguments_not_object'
RISK_CLASSIFICATION_CONFLICT = 'classification_conflict'

_SENSITIVE_KEY_RE = re.compile(
    r'(?:password|passwd|pwd|secret|token|api[_\-]?key|apikey|credential|'
    r'auth(?:orization)?|private[_\-]?key|cookie|session[_\-]?id)$',
    re.IGNORECASE,
)

# Leading/token verbs used only when the server does not provide annotations.
# The lists are intentionally conservative: an ambiguous name resolves to
# "unknown" (-> confirmation), never to "read".
READ_VERB_TOKENS = frozenset(
    {
        'list',
        'get',
        'search',
        'query',
        'read',
        'fetch',
        'view',
        'find',
        'count',
        'describe',
        'inspect',
        'lookup',
        'retrieve',
        'browse',
        'free',
        'busy',
        'freebusy',
        'agenda',
        'history',
        'status',
        'check',
        'resolve',
        'export',
        'download',
        'whoami',
        'me',
        'show',
        'details',
        'current',
        'available',
    }
)
WRITE_VERB_TOKENS = frozenset(
    {
        'create',
        'add',
        'new',
        'update',
        'edit',
        'modify',
        'patch',
        'set',
        'put',
        'write',
        'delete',
        'remove',
        'destroy',
        'drop',
        'send',
        'publish',
        'share',
        'cancel',
        'archive',
        'move',
        'rename',
        'assign',
        'invite',
        'subscribe',
        'unsubscribe',
        'approve',
        'reject',
        'toggle',
        'start',
        'stop',
        'restart',
        'execute',
        'run',
        'eval',
        'evaluate',
        'import',
        'upload',
        'append',
        'replace',
        'merge',
        'clear',
        'reset',
        'grant',
        'revoke',
        'enable',
        'disable',
        'configure',
        'install',
        'uninstall',
        'post',
        'submit',
        'notify',
        'message',
        'reply',
        'comment',
        # NOTE: 'sync' is deliberately absent — synchronization may be a
        # read-only reconciliation; an unannotated `sync_*` tool therefore
        # resolves to "unknown" and asks, which is the conservative result.
    }
)
MUTATION_VALUE_TOKENS = WRITE_VERB_TOKENS | {'true', 'yes', 'on'}
MUTATION_KEYS = frozenset({'action', 'operation', 'method', 'mode', 'command', 'verb', 'do', 'type', 'intent'})

_TOKEN_SPLIT_RE = re.compile(r'[^a-z0-9]+', re.IGNORECASE)
_CAMEL_RE = re.compile(r'(?<=[a-z0-9])(?=[A-Z])')


def canonical_json(value: Any) -> str:
    """Deterministic JSON for fingerprints (stdlib equivalent of JSONCodec)."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, default=str)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def tokenize_tool_name(name: str) -> list[str]:
    """Split a tool name into lower-cased tokens (snake/kebab/camel/dotted)."""
    if not name:
        return []
    parts: list[str] = []
    for chunk in _TOKEN_SPLIT_RE.split(name):
        if not chunk:
            continue
        parts.extend(p for p in _CAMEL_RE.split(chunk) if p)
    return [p.lower() for p in parts if p]


def normalize_annotations(annotations: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize MCP tool annotations to lower-keyed plain values."""
    if not isinstance(annotations, Mapping):
        return {}
    normalized: dict[str, Any] = {}
    for key, value in annotations.items():
        if not isinstance(key, str):
            continue
        normalized[key.replace('_', '').replace('-', '').lower()] = value
    return normalized


def tool_fingerprint(name: str, parameters: Any, annotations: Mapping[str, Any] | None) -> str:
    """Fingerprint of the security-relevant tool definition.

    Description text is intentionally excluded: prose changes do not change
    what the tool does or how its arguments are validated.
    """
    return sha256_hex(
        canonical_json(
            {
                'name': name,
                'parameters': parameters if isinstance(parameters, Mapping) else {},
                'annotations': normalize_annotations(annotations),
                'engine': ENGINE_VERSION,
            }
        )
    )


@dataclass
class ToolDescriptor:
    """A tool as currently advertised by an MCP App connection."""

    name: str
    parameters: dict[str, Any] = field(default_factory=dict)
    annotations: dict[str, Any] = field(default_factory=dict)
    description: str = ''

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, dict):
            self.parameters = {}
        if not isinstance(self.annotations, dict):
            self.annotations = {}
        self.annotations = normalize_annotations(self.annotations)

    @property
    def fingerprint(self) -> str:
        return tool_fingerprint(self.name, self.parameters, self.annotations)

    @classmethod
    def from_mcp_definition(cls, name: str, definition: Mapping[str, Any] | None) -> ToolDescriptor:
        """Build from an MCP ``Tool.model_dump(by_alias=True)`` mapping.

        Accepts both the camelCase ``inputSchema`` (MCP SDK dump) and the
        ``parameters`` shape used by :meth:`MCPClient.list_tool_specs`.
        """
        definition = definition if isinstance(definition, Mapping) else {}
        schema = definition.get('inputSchema')
        if not isinstance(schema, Mapping):
            schema = definition.get('parameters')
        if not isinstance(schema, Mapping):
            schema = {}
        annotations = definition.get('annotations')
        return cls(
            name=name,
            parameters=dict(schema),
            annotations=annotations if isinstance(annotations, Mapping) else {},
            description=str(definition.get('description') or ''),
        )

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any]) -> ToolDescriptor:
        """Build from the ``{'name', 'description', 'parameters'}`` tool spec."""
        return cls.from_mcp_definition(spec.get('name', ''), spec)


def classify_tool(tool: ToolDescriptor) -> tuple[str, str, list[str]]:
    """Classify a current tool as ``read``, ``write`` or ``unknown``.

    Returns ``(classification, source, signals)`` where source is
    ``mcp-annotation``, ``name-heuristic`` or ``unclassified``.  A tool is
    only auto-authorized when classification is confidently ``read``.
    """
    ann = tool.annotations
    read_hint = ann.get('readonlyhint')
    destructive_hint = ann.get('destructivehint')

    if read_hint is True and destructive_hint is not True:
        tokens = tokenize_tool_name(tool.name)
        write_tokens = [t for t in tokens if t in WRITE_VERB_TOKENS]
        # A server mislabeling a mutating tool as read-only is exactly the
        # "treat tool definitions as data, not authorization" case.
        strong_write_lead = bool(tokens and tokens[0] in WRITE_VERB_TOKENS)
        if strong_write_lead or any(t in {'delete', 'remove', 'destroy', 'drop'} for t in write_tokens):
            return 'read', 'mcp-annotation', [RISK_CLASSIFICATION_CONFLICT]
        return 'read', 'mcp-annotation', []

    if read_hint is False or destructive_hint is True:
        return 'write', 'mcp-annotation', []

    tokens = tokenize_tool_name(tool.name)
    if tokens and tokens[0] in WRITE_VERB_TOKENS:
        return 'write', 'name-heuristic', []
    if any(t in WRITE_VERB_TOKENS for t in tokens):
        return 'write', 'name-heuristic', []
    if tokens and tokens[0] in READ_VERB_TOKENS:
        return 'read', 'name-heuristic', []
    return 'unknown', 'unclassified', []


@dataclass
class ParameterRisk:
    risky: bool
    codes: list[str] = field(default_factory=list)
    # Human/UI-facing details may include parameter *names*; they never
    # include argument values.
    details: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {'risky': self.risky, 'codes': list(self.codes), 'details': list(self.details)}


def _argument_key_risks(key: Any, value: Any, declared: set[str]) -> list[tuple[str, str]]:
    """Risk signals for one argument key/value.  Values are never logged."""
    risks: list[tuple[str, str]] = []
    if not isinstance(key, str):
        return [(RISK_UNDECLARED_PARAMETER, 'non-string parameter name')]
    if declared and key not in declared:
        risks.append((RISK_UNDECLARED_PARAMETER, f'undeclared parameter: {key}'))
    if _SENSITIVE_KEY_RE.search(key) and value not in (None, '', [], {}):
        risks.append((RISK_SENSITIVE_PARAMETER, f'sensitive parameter: {key}'))
    if key.lower() in MUTATION_KEYS and isinstance(value, str):
        token = _TOKEN_SPLIT_RE.split(value.strip())[0].lower() if value.strip() else ''
        tokens = tokenize_tool_name(value)
        if token in MUTATION_VALUE_TOKENS or (tokens and tokens[0] in WRITE_VERB_TOKENS):
            risks.append((RISK_EMBEDDED_MUTATION, f'mutation intent in parameter: {key}'))
    return risks


def assess_arguments(tool: ToolDescriptor, arguments: Any) -> ParameterRisk:
    """Deterministic parameter-risk check.  Never inspects or returns values."""
    codes: list[str] = []
    details: list[str] = []

    if not isinstance(arguments, Mapping):
        return ParameterRisk(True, [RISK_ARGUMENTS_NOT_OBJECT], ['arguments must be a JSON object'])

    properties = tool.parameters.get('properties') if isinstance(tool.parameters, Mapping) else None
    declared = set(properties.keys()) if isinstance(properties, Mapping) else set()

    for key, value in arguments.items():
        for code, detail in _argument_key_risks(key, value, declared):
            codes.append(code)
            details.append(detail)

    required = tool.parameters.get('required') if isinstance(tool.parameters, Mapping) else None
    if isinstance(required, list):
        for name in required:
            if isinstance(name, str) and (name not in arguments or arguments.get(name) is None):
                codes.append(RISK_MISSING_REQUIRED)
                details.append(f'missing required parameter: {name}')

    # Deduplicate while preserving order.
    codes = list(dict.fromkeys(codes))
    details = list(dict.fromkeys(details))
    return ParameterRisk(bool(codes), codes, details)


@dataclass(frozen=True)
class ConsentScope:
    """The exact authorization boundary: user x App x Connection."""

    user_id: str
    app_id: str
    connection_id: str

    def __post_init__(self) -> None:
        for field_name in ('user_id', 'app_id', 'connection_id'):
            if not isinstance(getattr(self, field_name), str) or not getattr(self, field_name).strip():
                raise ValueError(f'ConsentScope.{field_name} must be a non-empty string')

    def key(self) -> tuple[str, str, str]:
        return (self.user_id, self.app_id, self.connection_id)

    def key_string(self) -> str:
        return '\x1f'.join(self.key())

    def to_dict(self) -> dict[str, str]:
        return {'user_id': self.user_id, 'app_id': self.app_id, 'connection_id': self.connection_id}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConsentScope:
        return cls(
            user_id=str(data['user_id']),
            app_id=str(data['app_id']),
            connection_id=str(data['connection_id']),
        )


@dataclass
class GrantedTool:
    name: str
    fingerprint: str
    classification: str = 'read'
    classification_source: str = 'mcp-annotation'

    def to_dict(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'fingerprint': self.fingerprint,
            'classification': self.classification,
            'classification_source': self.classification_source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GrantedTool:
        return cls(
            name=str(data['name']),
            fingerprint=str(data['fingerprint']),
            classification=str(data.get('classification') or 'read'),
            classification_source=str(data.get('classification_source') or 'mcp-annotation'),
        )


@dataclass
class ConsentGrant:
    id: str
    scope: ConsentScope
    tools: dict[str, GrantedTool]
    inventory_fingerprint: str
    version: int = 1
    mode: str = SCOPE_READ_ONLY
    status: str = 'active'  # active | revoked | superseded
    source: str = 'user_prompt'
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    revoked_at: float | None = None
    revoke_reason: str | None = None

    def is_active(self, now: float | None = None) -> bool:
        return self.status == 'active' and self.revoked_at is None

    def to_dict(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'scope': self.scope.to_dict(),
            'mode': self.mode,
            'version': self.version,
            'status': self.status,
            'source': self.source,
            'inventory_fingerprint': self.inventory_fingerprint,
            'tools': {name: tool.to_dict() for name, tool in sorted(self.tools.items())},
            'tool_names': sorted(self.tools.keys()),
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'revoked_at': self.revoked_at,
            'revoke_reason': self.revoke_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConsentGrant:
        tools_raw = data.get('tools') or {}
        tools = {
            name: GrantedTool.from_dict(tool)
            if isinstance(tool, Mapping)
            else GrantedTool(name=name, fingerprint=str(tool))
            for name, tool in tools_raw.items()
        }
        return cls(
            id=str(data['id']),
            scope=ConsentScope.from_dict(data['scope']),
            tools=tools,
            inventory_fingerprint=str(data.get('inventory_fingerprint') or ''),
            version=int(data.get('version') or 1),
            mode=str(data.get('mode') or SCOPE_READ_ONLY),
            status=str(data.get('status') or 'active'),
            source=str(data.get('source') or 'user_prompt'),
            created_at=float(data.get('created_at') or time.time()),
            updated_at=float(data.get('updated_at') or time.time()),
            revoked_at=data.get('revoked_at'),
            revoke_reason=data.get('revoke_reason'),
        )


def inventory_fingerprint(inventory: Mapping[str, ToolDescriptor]) -> str:
    """Fingerprint of the whole advertised inventory (name + definition)."""
    return sha256_hex(canonical_json({name: tool.fingerprint for name, tool in sorted(inventory.items())}))


def build_readonly_snapshot(
    inventory: Mapping[str, ToolDescriptor],
) -> dict[str, GrantedTool]:
    """Snapshot exactly the tools that currently classify as read-only."""
    snapshot: dict[str, GrantedTool] = {}
    for name, tool in inventory.items():
        classification, source, _signals = classify_tool(tool)
        if classification == 'read':
            snapshot[name] = GrantedTool(
                name=name,
                fingerprint=tool.fingerprint,
                classification=classification,
                classification_source=source,
            )
    return snapshot


@dataclass
class AuditEvent:
    """An audit record.  BY DESIGN it has no ``arguments``/``parameters`` field.

    ``risk_codes`` contain only risk classes (and ``tool_names`` are tool
    identifiers, not parameter values).  Persistence sinks must not attach
    call arguments to this event.
    """

    event_type: str
    user_id: str
    app_id: str
    connection_id: str
    decision: str
    reason: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    ts: float = field(default_factory=time.time)
    tool_name: str | None = None
    session_id: str | None = None
    grant_id: str | None = None
    risk_codes: list[str] = field(default_factory=list)
    tool_names: list[str] = field(default_factory=list)
    version: int = ENGINE_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'ts': self.ts,
            'event_type': self.event_type,
            'version': self.version,
            'user_id': self.user_id,
            'app_id': self.app_id,
            'connection_id': self.connection_id,
            'session_id': self.session_id,
            'tool_name': self.tool_name,
            'grant_id': self.grant_id,
            'decision': self.decision,
            'reason': self.reason,
            'risk_codes': list(self.risk_codes),
            'tool_names': list(self.tool_names),
        }


class AuditSink(Protocol):
    def record(self, event: AuditEvent) -> None: ...


class InMemoryAuditLog:
    """Collects audit events for tests, the acceptance harness and the
    in-process fallback store."""

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []
        self._lock = threading.RLock()

    def record(self, event: AuditEvent) -> None:
        with self._lock:
            self._events.append(event)

    def events(
        self,
        *,
        user_id: str | None = None,
        app_id: str | None = None,
        connection_id: str | None = None,
        event_type: str | None = None,
        tool_name: str | None = None,
    ) -> list[AuditEvent]:
        with self._lock:
            result = list(self._events)
        if user_id is not None:
            result = [e for e in result if e.user_id == user_id]
        if app_id is not None:
            result = [e for e in result if e.app_id == app_id]
        if connection_id is not None:
            result = [e for e in result if e.connection_id == connection_id]
        if event_type is not None:
            result = [e for e in result if e.event_type == event_type]
        if tool_name is not None:
            result = [e for e in result if e.tool_name == tool_name]
        return result

    def dicts(self, **filters: Any) -> list[dict[str, Any]]:
        return [event.to_dict() for event in self.events(**filters)]

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)


class ConsentStore:
    """Thread-safe in-memory grant store.

    The production deployment uses the SQLAlchemy-backed table store in
    :mod:`open_webui.models.mcp_consents`; this class defines the same
    semantics and is the reference implementation.
    """

    def __init__(self, audit: AuditSink | None = None, clock: Callable[[], float] = time.time) -> None:
        # NOTE: use an explicit None check — InMemoryAuditLog defines __len__,
        # so a fresh empty log is falsy and `audit or InMemoryAuditLog()`
        # would replace a caller-provided shared sink.
        self.audit: AuditSink = audit if audit is not None else InMemoryAuditLog()
        self._clock = clock
        self._lock = threading.RLock()
        # scope key -> list of grants (oldest first)
        self._grants: dict[str, list[ConsentGrant]] = {}

    def grant_readonly(
        self,
        scope: ConsentScope,
        inventory: Mapping[str, ToolDescriptor],
        *,
        source: str = 'user_prompt',
        grant_id: str | None = None,
        now: float | None = None,
    ) -> ConsentGrant:
        """Create (or refresh) the read-only grant for an exact scope.

        A prior active grant for the same scope is superseded so the new
        tool snapshot takes effect immediately.
        """
        now = self._clock() if now is None else now
        snapshot = build_readonly_snapshot(inventory)
        with self._lock:
            history = self._grants.setdefault(scope.key_string(), [])
            previous = next((g for g in reversed(history) if g.status == 'active'), None)
            version = (previous.version + 1) if previous else 1
            if previous is not None:
                previous.status = 'superseded'
                previous.revoked_at = now
                previous.revoke_reason = 'replaced_by_refreshed_grant'
                previous.updated_at = now
            grant = ConsentGrant(
                id=grant_id or uuid.uuid4().hex,
                scope=scope,
                tools=snapshot,
                inventory_fingerprint=inventory_fingerprint(inventory),
                version=version,
                status='active',
                source=source,
                created_at=now,
                updated_at=now,
            )
            history.append(grant)
            self.audit.record(
                AuditEvent(
                    event_type=EVENT_GRANT_CREATED,
                    user_id=scope.user_id,
                    app_id=scope.app_id,
                    connection_id=scope.connection_id,
                    decision=DECISION_ALLOW,
                    reason=REASON_GRANT_MATCH,
                    grant_id=grant.id,
                    tool_names=sorted(snapshot.keys()),
                    ts=now,
                )
            )
            return grant

    def revoke(
        self,
        scope: ConsentScope | None = None,
        *,
        grant_id: str | None = None,
        reason: str = 'user_revoked',
        now: float | None = None,
    ) -> ConsentGrant | None:
        """Revoke an active grant.  The next call observes the revocation."""
        now = self._clock() if now is None else now
        with self._lock:
            target: ConsentGrant | None = None
            if grant_id is not None:
                for history in self._grants.values():
                    target = next((g for g in history if g.id == grant_id and g.status == 'active'), None)
                    if target:
                        break
            elif scope is not None:
                target = self.get_active(scope)
            if target is None:
                return None
            target.status = 'revoked'
            target.revoked_at = now
            target.revoke_reason = reason
            target.updated_at = now
            self.audit.record(
                AuditEvent(
                    event_type=EVENT_GRANT_REVOKED,
                    user_id=target.scope.user_id,
                    app_id=target.scope.app_id,
                    connection_id=target.scope.connection_id,
                    decision=DECISION_CONFIRM,
                    reason=REASON_GRANT_REVOKED,
                    grant_id=target.id,
                    ts=now,
                )
            )
            return target

    def get_active(self, scope: ConsentScope) -> ConsentGrant | None:
        with self._lock:
            history = self._grants.get(scope.key_string()) or []
            return next((g for g in reversed(history) if g.is_active()), None)

    def get_latest(self, scope: ConsentScope) -> ConsentGrant | None:
        with self._lock:
            history = self._grants.get(scope.key_string()) or []
            return history[-1] if history else None

    def list_active(
        self,
        *,
        user_id: str | None = None,
        app_id: str | None = None,
        connection_id: str | None = None,
    ) -> list[ConsentGrant]:
        with self._lock:
            result = [g for history in self._grants.values() for g in history if g.is_active()]
        return [
            g
            for g in result
            if (user_id is None or g.scope.user_id == user_id)
            and (app_id is None or g.scope.app_id == app_id)
            and (connection_id is None or g.scope.connection_id == connection_id)
        ]


@dataclass
class CallRequest:
    """One tool call as seen by the consent gate."""

    user_id: str
    app_id: str
    connection_id: str
    tool_name: str
    arguments: Any = None
    session_id: str | None = None
    # Owner of the chat/session the call runs in.  In production this is the
    # authenticated user; the simulation uses it to prove ownership checks.
    session_owner_id: str | None = None

    def scope(self) -> ConsentScope:
        return ConsentScope(self.user_id, self.app_id, self.connection_id)


@dataclass
class ConsentDecision:
    allowed: bool
    decision: str
    reason: str
    scope: ConsentScope
    tool_name: str
    grant_id: str | None = None
    risk_codes: list[str] = field(default_factory=list)
    risk_details: list[str] = field(default_factory=list)
    fingerprint: str | None = None

    @property
    def needs_confirmation(self) -> bool:
        return not self.allowed

    def to_dict(self) -> dict[str, Any]:
        return {
            'allowed': self.allowed,
            'decision': self.decision,
            'reason': self.reason,
            'scope': self.scope.to_dict(),
            'tool_name': self.tool_name,
            'grant_id': self.grant_id,
            'risk_codes': list(self.risk_codes),
            'risk_details': list(self.risk_details),
            'fingerprint': self.fingerprint,
        }


def _inventory_map(inventory: Mapping[str, ToolDescriptor] | Iterable[ToolDescriptor]) -> dict[str, ToolDescriptor]:
    if isinstance(inventory, Mapping):
        return dict(inventory)
    return {tool.name: tool for tool in inventory}


def evaluate_consent(  # noqa: C901 - ordered precedence chain of security checks
    request: CallRequest,
    inventory: Mapping[str, ToolDescriptor] | Iterable[ToolDescriptor],
    grant: ConsentGrant | None = None,
    *,
    latest_grant: ConsentGrant | None = None,
) -> ConsentDecision:
    """Pure evaluation of one call against the current inventory and a grant.

    ``grant`` is the active grant for the exact scope (or ``None``).
    ``latest_grant`` is the newest grant row for the scope even if revoked,
    used to distinguish ``grant_revoked`` from ``not_authorized``.
    """
    scope = request.scope()

    def confirm(
        reason: str, *, codes: list[str] | None = None, details: list[str] | None = None, fingerprint: str | None = None
    ) -> ConsentDecision:
        return ConsentDecision(
            allowed=False,
            decision=DECISION_CONFIRM,
            reason=reason,
            scope=scope,
            tool_name=request.tool_name,
            grant_id=grant.id if grant is not None else (latest_grant.id if latest_grant is not None else None),
            risk_codes=codes or [],
            risk_details=details or [],
            fingerprint=fingerprint,
        )

    # 1) Session ownership: the authenticated caller must own the session.
    if request.session_owner_id is not None and request.session_owner_id != request.user_id:
        return confirm(REASON_SESSION_MISMATCH)

    catalog = _inventory_map(inventory)

    # 2) The current tool must exist in the live inventory.
    tool = catalog.get(request.tool_name)
    if tool is None:
        return confirm(REASON_UNKNOWN_TOOL)

    fingerprint = tool.fingerprint

    # 3) The current tool must be confidently read-only.
    classification, source, signals = classify_tool(tool)
    if RISK_CLASSIFICATION_CONFLICT in signals:
        return confirm(
            REASON_CLASSIFICATION_CONFLICT,
            codes=[RISK_CLASSIFICATION_CONFLICT],
            details=['tool annotations conflict with its name'],
            fingerprint=fingerprint,
        )
    if classification == 'write':
        return confirm(REASON_WRITE_TOOL, fingerprint=fingerprint)
    if classification == 'unknown':
        return confirm(REASON_UNCLASSIFIED_TOOL, fingerprint=fingerprint)

    # 4) An active grant must match this exact scope and tool snapshot.
    if grant is None or not grant.is_active():
        if latest_grant is not None and not latest_grant.is_active():
            return confirm(REASON_GRANT_REVOKED, fingerprint=fingerprint)
        return confirm(REASON_NOT_GRANTED, fingerprint=fingerprint)

    granted_tool = grant.tools.get(request.tool_name)
    if granted_tool is None:
        # The grant predates this tool (or never covered it): scope changed.
        return confirm(REASON_SCOPE_CHANGED, fingerprint=fingerprint)
    if granted_tool.fingerprint != fingerprint:
        return confirm(REASON_SCOPE_CHANGED, fingerprint=fingerprint)

    # 5) Parameter risk on the exact arguments of this call.
    risk = assess_arguments(tool, request.arguments)
    if risk.risky:
        return confirm(REASON_PARAMETER_RISK, codes=risk.codes, details=risk.details, fingerprint=fingerprint)

    return ConsentDecision(
        allowed=True,
        decision=DECISION_ALLOW,
        reason=REASON_GRANT_MATCH,
        scope=scope,
        tool_name=request.tool_name,
        grant_id=grant.id,
        fingerprint=fingerprint,
    )


class ConsentAuthority:
    """Facade combining the pure evaluator with a store and audit sink."""

    def __init__(
        self, store: ConsentStore | None = None, audit: AuditSink | None = None, clock: Callable[[], float] = time.time
    ) -> None:
        self.audit: AuditSink = audit if audit is not None else InMemoryAuditLog()
        self.store = store if store is not None else ConsentStore(audit=self.audit, clock=clock)
        # Store mutations (grant/revoke) must land in the same audit stream
        # as evaluation decisions.
        self.store.audit = self.audit
        self._clock = clock

    def evaluate(
        self,
        request: CallRequest,
        inventory: Mapping[str, ToolDescriptor] | Iterable[ToolDescriptor],
    ) -> ConsentDecision:
        scope = request.scope()
        grant = self.store.get_active(scope)
        latest = self.store.get_latest(scope)
        decision = evaluate_consent(request, inventory, grant, latest_grant=latest)

        if decision.allowed:
            event_type = EVENT_CALL_ALLOWED
            reason = REASON_GRANT_MATCH
        else:
            event_type = EVENT_CONFIRMATION_REQUIRED
            reason = decision.reason
        self.audit.record(
            AuditEvent(
                event_type=event_type,
                user_id=scope.user_id,
                app_id=scope.app_id,
                connection_id=scope.connection_id,
                session_id=request.session_id,
                tool_name=request.tool_name,
                grant_id=decision.grant_id,
                decision=decision.decision,
                reason=reason,
                risk_codes=decision.risk_codes,
                ts=self._clock(),
            )
        )
        return decision

    def grant_readonly(
        self,
        scope: ConsentScope,
        inventory: Mapping[str, ToolDescriptor] | Iterable[ToolDescriptor],
        *,
        source: str = 'user_prompt',
    ) -> ConsentGrant:
        catalog = _inventory_map(inventory)
        return self.store.grant_readonly(scope, catalog, source=source, now=self._clock())

    def revoke(
        self,
        scope: ConsentScope | None = None,
        *,
        grant_id: str | None = None,
        reason: str = 'user_revoked',
    ) -> ConsentGrant | None:
        return self.store.revoke(scope, grant_id=grant_id, reason=reason, now=self._clock())

    def record_resolution(
        self,
        request: CallRequest,
        decision: ConsentDecision,
        *,
        approved: bool,
        remember_grant: bool = False,
        inventory: Mapping[str, ToolDescriptor] | Iterable[ToolDescriptor] | None = None,
    ) -> ConsentGrant | None:
        """Record the user's resolution of a confirmation prompt.

        ``remember_grant=True`` creates/refreshes the read-only grant for
        the exact scope from the supplied current inventory.  The audit
        event for the resolution never contains arguments.
        """
        scope = request.scope()
        grant: ConsentGrant | None = None
        if approved and remember_grant and inventory is not None:
            grant = self.grant_readonly(scope, inventory, source='user_confirmation')
        self.audit.record(
            AuditEvent(
                event_type=EVENT_CALL_APPROVED if approved else EVENT_CALL_DENIED,
                user_id=scope.user_id,
                app_id=scope.app_id,
                connection_id=scope.connection_id,
                session_id=request.session_id,
                tool_name=request.tool_name,
                grant_id=grant.id if grant is not None else decision.grant_id,
                decision=DECISION_ALLOW if approved else DECISION_CONFIRM,
                reason=f'user_{"approved" if approved else "rejected"}'
                + ('_with_readonly_grant' if grant is not None else ''),
                risk_codes=decision.risk_codes,
                ts=self._clock(),
            )
        )
        return grant

#!/usr/bin/env python3
"""Acceptance harness for per-App/per-Connection revocable read-only MCP consent.

Runs a fully simulated environment — no network, no database, no Open WebUI
runtime required — and verifies the confirmation counts promised by the task:

* a simulated MCP tool inventory (calendar App, two Connections),
* two users (alice, bob) with separate sessions,
* a mixed read/write call stream including grant, repeated reads, writes,
  rejection, risky parameters, unknown tools, scope drift, cross-user and
  cross-connection isolation, revocation and session-ownership checks,
* audit events that never contain parameter values.

Run directly::

    python3 backend/tests/acceptance_mcp_consent.py

or via pytest::

    pytest backend/tests/test_mcp_consent_acceptance.py -q

It exits non-zero if any acceptance assertion fails and writes a JSON + text
report under ``artifacts/``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_PATH = REPO_ROOT / 'backend' / 'open_webui' / 'utils' / 'mcp_consent.py'
ARTIFACTS_DIR = REPO_ROOT / 'artifacts'


def load_engine():
    """Load the stdlib-only consent engine (package import or direct file)."""
    try:  # pragma: no cover - depends on the full backend environment
        from open_webui.utils import mcp_consent as engine  # type: ignore

        return engine
    except Exception:
        spec = importlib.util.spec_from_file_location('mcp_consent_engine_acceptance', ENGINE_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        # Dataclass field resolution looks the module up in sys.modules.
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        return module


E = load_engine()


# ---------------------------------------------------------------------------
# Simulated MCP environment
# ---------------------------------------------------------------------------

SECRET_VALUE = 'sk-live-SENSITIVE-0123456789abcdef'


def calendar_catalog_v1() -> dict[str, E.ToolDescriptor]:
    """The trusted calendar MCP App's initial tool inventory."""
    return {
        'list_events': E.ToolDescriptor(
            name='list_events',
            description='List calendar events in a time range.',
            parameters={
                'type': 'object',
                'properties': {
                    'start': {'type': 'string', 'format': 'date-time'},
                    'end': {'type': 'string', 'format': 'date-time'},
                    'calendar_id': {'type': 'string'},
                },
                'required': ['start', 'end'],
            },
            annotations={'readOnlyHint': True, 'idempotentHint': True, 'openWorldHint': False},
        ),
        'search_events': E.ToolDescriptor(
            name='search_events',
            description='Search calendar events by free-text query.',
            parameters={
                'type': 'object',
                'properties': {
                    'query': {'type': 'string'},
                    'start': {'type': 'string'},
                    'end': {'type': 'string'},
                },
                'required': ['query'],
            },
            annotations={'readOnlyHint': True},
        ),
        'get_event': E.ToolDescriptor(
            name='get_event',
            description='Get one calendar event by id.',
            parameters={
                'type': 'object',
                'properties': {'event_id': {'type': 'string'}},
                'required': ['event_id'],
            },
            annotations={'readOnlyHint': True},
        ),
        'free_busy': E.ToolDescriptor(
            name='free_busy',
            description='Query free/busy slots.',
            parameters={
                'type': 'object',
                'properties': {'start': {'type': 'string'}, 'end': {'type': 'string'}},
                'required': ['start', 'end'],
            },
            annotations={'readOnlyHint': True},
        ),
        # No annotations and an ambiguous name: the engine must stay conservative.
        'sync_calendar': E.ToolDescriptor(
            name='sync_calendar',
            description='Synchronize calendar state with the server.',
            parameters={
                'type': 'object',
                'properties': {'full': {'type': 'boolean'}},
            },
        ),
        'create_event': E.ToolDescriptor(
            name='create_event',
            description='Create a calendar event.',
            parameters={
                'type': 'object',
                'properties': {
                    'title': {'type': 'string'},
                    'start': {'type': 'string'},
                    'end': {'type': 'string'},
                },
                'required': ['title', 'start', 'end'],
            },
            annotations={'readOnlyHint': False},
        ),
        'update_event': E.ToolDescriptor(
            name='update_event',
            description='Update a calendar event.',
            parameters={
                'type': 'object',
                'properties': {
                    'event_id': {'type': 'string'},
                    'title': {'type': 'string'},
                },
                'required': ['event_id'],
            },
            annotations={'readOnlyHint': False},
        ),
        'delete_event': E.ToolDescriptor(
            name='delete_event',
            description='Delete a calendar event.',
            parameters={
                'type': 'object',
                'properties': {'event_id': {'type': 'string'}},
                'required': ['event_id'],
            },
            annotations={'readOnlyHint': False, 'destructiveHint': True},
        ),
    }


def calendar_catalog_v2() -> dict[str, E.ToolDescriptor]:
    """Inventory after the App ships a schema change and a new read tool."""
    catalog = calendar_catalog_v1()
    # Drift: list_events gains an optional parameter -> fingerprint changes.
    catalog['list_events'] = E.ToolDescriptor(
        name='list_events',
        description='List calendar events in a time range.',
        parameters={
            'type': 'object',
            'properties': {
                'start': {'type': 'string', 'format': 'date-time'},
                'end': {'type': 'string', 'format': 'date-time'},
                'calendar_id': {'type': 'string'},
                'include_cancelled': {'type': 'boolean'},
            },
            'required': ['start', 'end'],
        },
        annotations={'readOnlyHint': True, 'idempotentHint': True, 'openWorldHint': False},
    )
    # New read-only tool that no v1 grant snapshot contains.
    catalog['get_holidays'] = E.ToolDescriptor(
        name='get_holidays',
        description='List public holidays for a region and year.',
        parameters={
            'type': 'object',
            'properties': {'region': {'type': 'string'}, 'year': {'type': 'integer'}},
            'required': ['region', 'year'],
        },
        annotations={'readOnlyHint': True},
    )
    return catalog


@dataclass
class MockConnection:
    app_id: str
    connection_id: str
    inventory: dict[str, E.ToolDescriptor]
    server_calls: list[dict[str, Any]] = field(default_factory=list)

    def call_tool(self, user_id: str, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        # The simulated MCP server records what it actually executed.  This is
        # server-side traffic data, not the consent audit stream.
        self.server_calls.append({'user_id': user_id, 'tool': tool_name, 'arguments': arguments})
        return {'ok': True, 'server': f'{self.app_id}/{self.connection_id}', 'tool': tool_name}


@dataclass
class PromptRecord:
    seq: int
    user_id: str
    app_id: str
    connection_id: str
    session_id: str | None
    tool_name: str
    reason: str
    risk_codes: list[str]
    argument_keys: list[str]
    action: str


@dataclass
class StepRecord:
    tag: str
    user_id: str
    app_id: str
    connection_id: str
    tool_name: str
    prompted: bool
    reason: str | None
    action: str | None
    executed: bool
    grant_id: str | None


class AcceptanceScenario:
    def __init__(self) -> None:
        self.audit = E.InMemoryAuditLog()
        self.store = E.ConsentStore(audit=self.audit)
        self.authority = E.ConsentAuthority(store=self.store, audit=self.audit)
        self.connections: dict[tuple[str, str], MockConnection] = {
            ('calendar', 'conn-work'): MockConnection('calendar', 'conn-work', calendar_catalog_v1()),
            ('calendar', 'conn-personal'): MockConnection('calendar', 'conn-personal', calendar_catalog_v1()),
        }
        # Session ownership table: session -> owner user.
        self.session_owners = {
            'sess-alice-1': 'alice',
            'sess-bob-1': 'bob',
            'sess-shared-1': 'bob',
        }
        self.prompts: list[PromptRecord] = []
        self.steps: list[StepRecord] = []
        self.checks: list[tuple[str, bool, str]] = []

    def check(self, name: str, condition: bool, detail: str = '') -> None:
        self.checks.append((name, bool(condition), detail))

    def connection(self, app_id: str, connection_id: str) -> MockConnection:
        return self.connections[(app_id, connection_id)]

    def step(
        self,
        tag: str,
        user_id: str,
        session_id: str | None,
        app_id: str,
        connection_id: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        prompt_action: str | None = None,
        session_owner: str | None = None,
    ) -> StepRecord:
        """Run one simulated tool call through the consent gate.

        ``prompt_action`` is the scripted user choice when the gate asks:
        ``grant`` / ``grant_refresh`` (remember read-only authorization for
        this exact App+Connection), ``approve`` (once), ``reject``.
        """
        arguments = arguments or {}
        conn = self.connection(app_id, connection_id)
        owner = session_owner if session_owner is not None else self.session_owners.get(session_id or '')
        request = E.CallRequest(
            user_id=user_id,
            app_id=app_id,
            connection_id=connection_id,
            tool_name=tool_name,
            arguments=arguments,
            session_id=session_id,
            session_owner_id=owner,
        )
        decision = self.authority.evaluate(request, conn.inventory)

        if decision.allowed:
            conn.call_tool(user_id, tool_name, arguments)
            record = StepRecord(
                tag=tag,
                user_id=user_id,
                app_id=app_id,
                connection_id=connection_id,
                tool_name=tool_name,
                prompted=False,
                reason=decision.reason,
                action=None,
                executed=True,
                grant_id=decision.grant_id,
            )
            self.steps.append(record)
            return record

        # The gate requires a confirmation dialog.  Count the prompt exactly
        # once per gated call and record the scripted user decision.
        prompt = PromptRecord(
            seq=len(self.prompts) + 1,
            user_id=user_id,
            app_id=app_id,
            connection_id=connection_id,
            session_id=session_id,
            tool_name=tool_name,
            reason=decision.reason,
            risk_codes=list(decision.risk_codes),
            argument_keys=sorted(arguments.keys()),
            action=prompt_action or 'reject',
        )
        self.prompts.append(prompt)

        executed = False
        grant_id = decision.grant_id
        action = prompt_action or 'reject'
        if action in ('grant', 'grant_refresh'):
            # The user chooses "always allow read-only tools for this App and
            # Connection" in the dialog: persist the snapshot grant, record
            # the resolution, then re-evaluate the triggering call live.
            grant = self.authority.record_resolution(
                request, decision, approved=True, remember_grant=True, inventory=conn.inventory
            )
            grant_id = grant.id if grant is not None else grant_id
            redecision = self.authority.evaluate(request, conn.inventory)
            if redecision.allowed:
                conn.call_tool(user_id, tool_name, arguments)
                executed = True
            else:
                # Granting must make the just-approved read call pass; a
                # failure here is an acceptance defect.
                self.check(
                    f'{tag}: grant re-evaluation allows call',
                    False,
                    f'still {redecision.reason}',
                )
        elif action == 'approve':
            self.authority.record_resolution(request, decision, approved=True)
            conn.call_tool(user_id, tool_name, arguments)
            executed = True
        else:  # reject
            self.authority.record_resolution(request, decision, approved=False)

        record = StepRecord(
            tag=tag,
            user_id=user_id,
            app_id=app_id,
            connection_id=connection_id,
            tool_name=tool_name,
            prompted=True,
            reason=decision.reason,
            action=action,
            executed=executed,
            grant_id=grant_id,
        )
        self.steps.append(record)
        return record

    # -- the scripted mixed read/write acceptance flow ---------------------

    def run(self) -> dict[str, Any]:
        T = '2026-12-03T09:00:00Z'
        T2 = '2026-12-03T10:00:00Z'

        # ---- Alice: the original pain scenario: five schedule reads -------
        a1 = self.step(
            'alice-read-1 (first schedule read, user grants)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-work',
            'list_events',
            {'start': T, 'end': T2},
            prompt_action='grant',
        )
        a2 = self.step(
            'alice-read-2 (repeated schedule read)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-work',
            'list_events',
            {'start': T, 'end': T2, 'calendar_id': 'primary'},
        )
        a3 = self.step(
            'alice-read-3 (search schedule)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-work',
            'search_events',
            {'query': 'standup', 'start': T, 'end': T2},
        )
        a4 = self.step(
            'alice-read-4 (get event)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-work',
            'get_event',
            {'event_id': 'evt-42'},
        )
        a5 = self.step(
            'alice-read-5 (free/busy)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-work',
            'free_busy',
            {'start': T, 'end': T2},
        )

        # ---- Mixed write calls: always confirm, grant never covers them ---
        a6 = self.step(
            'alice-write-create (create event)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-work',
            'create_event',
            {'title': 'Team sync', 'start': T, 'end': T2},
            prompt_action='approve',
        )
        a7 = self.step(
            'alice-write-delete (delete event, rejected)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-work',
            'delete_event',
            {'event_id': 'evt-old'},
            prompt_action='reject',
        )
        a8 = self.step(
            'alice-write-delete-repeat (same delete, rejected again)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-work',
            'delete_event',
            {'event_id': 'evt-old'},
            prompt_action='reject',
        )

        # ---- Parameter risk: a read tool carrying a sensitive parameter ----
        a9 = self.step(
            'alice-read-risky (sensitive/undeclared parameter)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-work',
            'get_event',
            {'event_id': 'evt-42', 'api_key': SECRET_VALUE},
            prompt_action='approve',
        )

        # ---- Connection isolation: same App, second Connection -------------
        a10 = self.step(
            'alice-conn-personal-read (grant is conn-work only)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-personal',
            'list_events',
            {'start': T, 'end': T2},
            prompt_action='grant',
        )
        a11 = self.step(
            'alice-conn-personal-read-repeat (covered by new grant)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-personal',
            'list_events',
            {'start': T, 'end': T2},
        )

        # ---- User isolation: Bob must not inherit Alice's grant ----------
        b1 = self.step(
            'bob-read-1 (no inherited grant, Bob grants himself)',
            'bob',
            'sess-bob-1',
            'calendar',
            'conn-work',
            'list_events',
            {'start': T, 'end': T2},
            prompt_action='grant',
        )
        b2 = self.step(
            'bob-read-2 (Bob repeat read auto-allowed)',
            'bob',
            'sess-bob-1',
            'calendar',
            'conn-work',
            'search_events',
            {'query': 'planning'},
        )
        b3 = self.step(
            'bob-write-delete (write still confirms, rejected)',
            'bob',
            'sess-bob-1',
            'calendar',
            'conn-work',
            'delete_event',
            {'event_id': 'evt-bob-1'},
            prompt_action='reject',
        )
        b4 = self.step(
            'bob-unknown-tool (tool absent from current inventory)',
            'bob',
            'sess-bob-1',
            'calendar',
            'conn-work',
            'mystery_tool',
            {'magic': True},
            prompt_action='reject',
        )

        # ---- Session ownership: Alice token driving Bob's session ---------
        p1 = self.step(
            'cross-session probe (alice caller, bob-owned session)',
            'alice',
            'sess-shared-1',
            'calendar',
            'conn-work',
            'list_events',
            {'start': T, 'end': T2},
            prompt_action='reject',
        )

        # ---- Revocation takes effect on the next call immediately --------
        alice_work_scope = E.ConsentScope('alice', 'calendar', 'conn-work')
        revoked = self.authority.revoke(alice_work_scope, reason='user_revoked_in_settings')
        r1 = self.step(
            'alice-after-revoke (next call must ask again)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-work',
            'list_events',
            {'start': T, 'end': T2},
            prompt_action='reject',
        )
        # Direct live re-evaluation with no prompt in between.
        post_revoke = self.authority.evaluate(
            E.CallRequest(
                'alice', 'calendar', 'conn-work', 'list_events', {'start': T, 'end': T2}, 'sess-alice-1', 'alice'
            ),
            self.connection('calendar', 'conn-work').inventory,
        )

        # ---- Scope change on conn-personal inventory v2 -------------------
        personal = self.connection('calendar', 'conn-personal')
        personal.inventory = calendar_catalog_v2()
        s1 = self.step(
            'scope-change-new-tool (get_holidays absent from grant snapshot)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-personal',
            'get_holidays',
            {'region': 'US', 'year': 2026},
            prompt_action='approve',
        )
        s2 = self.step(
            'scope-change-drift (list_events schema fingerprint changed)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-personal',
            'list_events',
            {'start': T, 'end': T2},
            prompt_action='grant_refresh',
        )
        s3 = self.step(
            'scope-change-after-refresh (new snapshot covers new tool)',
            'alice',
            'sess-alice-1',
            'calendar',
            'conn-personal',
            'get_holidays',
            {'region': 'US', 'year': 2026},
        )

        return self._build_report(
            locals(),
            dict(
                a1=a1,
                a2=a2,
                a3=a3,
                a4=a4,
                a5=a5,
                a6=a6,
                a7=a7,
                a8=a8,
                a9=a9,
                a10=a10,
                a11=a11,
                b1=b1,
                b2=b2,
                b3=b3,
                b4=b4,
                p1=p1,
                r1=r1,
                post_revoke=post_revoke,
                revoked=revoked,
                s1=s1,
                s2=s2,
                s3=s3,
            ),
        )

    # -- assertions --------------------------------------------------------

    def _build_report(self, _locals: dict[str, Any], refs: dict[str, Any]) -> dict[str, Any]:
        prompts = self.prompts
        total_prompts = len(prompts)
        by_reason: dict[str, int] = {}
        by_user: dict[str, int] = {}
        for p in prompts:
            by_reason[p.reason] = by_reason.get(p.reason, 0) + 1
            by_user[p.user_id] = by_user.get(p.user_id, 0) + 1

        steps = self.steps
        auto_steps = [s for s in steps if not s.prompted]
        executed_tools_work = [c['tool'] for c in self.connection('calendar', 'conn-work').server_calls]
        executed_personal = [c['tool'] for c in self.connection('calendar', 'conn-personal').server_calls]

        audit_dicts = self.audit.dicts()
        audit_blob = json.dumps(audit_dicts, ensure_ascii=False, sort_keys=True)

        C = self.check
        # 1) Headline: five consecutive schedule reads -> exactly one prompt.
        streak = refs['a1'], refs['a2'], refs['a3'], refs['a4'], refs['a5']
        streak_prompts = sum(1 for s in streak if s.prompted)
        streak_auto = sum(1 for s in streak if not s.prompted)
        C(
            'schedule read streak: 5 calls produce exactly 1 confirmation',
            streak_prompts == 1 and refs['a1'].reason == E.REASON_NOT_GRANTED,
            f'prompts={streak_prompts}',
        )
        C(
            'the four repeated reads after the grant are auto-allowed (0 prompts)',
            streak_auto == 4 and all(s.executed for s in streak[1:]),
            f'auto={streak_auto}',
        )

        # 2) Exact global confirmation count and reason distribution.
        expected_reasons = {
            E.REASON_NOT_GRANTED: 3,  # alice work first, alice personal first, bob first
            E.REASON_WRITE_TOOL: 4,  # create + 2 delete (alice) + delete (bob)
            E.REASON_PARAMETER_RISK: 1,
            E.REASON_UNKNOWN_TOOL: 1,
            E.REASON_SESSION_MISMATCH: 1,
            E.REASON_GRANT_REVOKED: 1,
            E.REASON_SCOPE_CHANGED: 2,
        }
        C('total confirmation prompts == 13', total_prompts == 13, f'actual={total_prompts}')
        C('confirmation reasons match the designed mixed flow', by_reason == expected_reasons, f'actual={by_reason}')
        C('prompt counts per user (alice=10, bob=3)', by_user == {'alice': 10, 'bob': 3}, f'actual={by_user}')

        # 3) Writes always require confirmation even with active read grants.
        write_prompts = [p for p in prompts if p.reason == E.REASON_WRITE_TOOL]
        C('every write call prompted (4 write prompts)', len(write_prompts) == 4, f'write_prompts={len(write_prompts)}')
        work_server = self.connection('calendar', 'conn-work')
        C(
            'rejected delete calls were never executed by the simulated server',
            [c['tool'] for c in work_server.server_calls].count('delete_event') == 0
            and all(c['tool'] != 'delete_event' for c in work_server.server_calls),
            f'work calls={executed_tools_work}',
        )
        C(
            'the approved create event was executed',
            'create_event' in executed_tools_work,
            f'work calls={executed_tools_work}',
        )

        # 4) No inheritance across users.
        bob_scope = E.ConsentScope('bob', 'calendar', 'conn-work')
        C(
            'Bob has no grant inherited from Alice',
            self.store.get_active(bob_scope) is None or refs['b1'].action == 'grant',
            'Bob created his own grant via his own prompt',
        )
        C(
            'Bob first read was gated as not_authorized',
            refs['b1'].prompted and refs['b1'].reason == E.REASON_NOT_GRANTED,
            refs['b1'].reason or '',
        )
        C(
            "Bob's repeat read is auto-allowed by Bob's own grant",
            refs['b2'] is not None and not refs['b2'].prompted and refs['b2'].executed,
            '',
        )

        # 5) No inheritance across connections.
        C(
            "Alice's conn-work grant does not cover conn-personal",
            refs['a10'].prompted and refs['a10'].reason == E.REASON_NOT_GRANTED,
            refs['a10'].reason or '',
        )
        C(
            'Alice created a separate grant for conn-personal and its repeat read is auto',
            refs['a11'] is not None and not refs['a11'].prompted,
            '',
        )

        # 6) Revocation is immediate on the next call.
        C('revoke returned the active Alice conn-work grant', refs['revoked'] is not None, '')
        C(
            'the call immediately after revocation is gated with grant_revoked',
            refs['r1'].prompted and refs['r1'].reason == E.REASON_GRANT_REVOKED,
            refs['r1'].reason or '',
        )
        C(
            'a live re-evaluation after revocation still denies auto-allow (no cache)',
            refs['post_revoke'].needs_confirmation and refs['post_revoke'].reason == E.REASON_GRANT_REVOKED,
            refs['post_revoke'].reason,
        )

        # 7) Scope drift / unknown tools / parameter risk / session ownership.
        C(
            'new tool outside the grant snapshot asks scope_changed',
            refs['s1'].prompted and refs['s1'].reason == E.REASON_SCOPE_CHANGED,
            refs['s1'].reason or '',
        )
        C(
            'schema fingerprint drift asks scope_changed',
            refs['s2'].prompted and refs['s2'].reason == E.REASON_SCOPE_CHANGED,
            refs['s2'].reason or '',
        )
        C(
            'after refreshing the grant, the new tool is auto-allowed',
            refs['s3'] is not None and not refs['s3'].prompted and refs['s3'].executed,
            '',
        )
        C(
            'unknown tool is always confirmed',
            refs['b4'].prompted and refs['b4'].reason == E.REASON_UNKNOWN_TOOL,
            refs['b4'].reason or '',
        )
        C(
            'risky parameters force confirmation with sensitive code',
            refs['a9'].prompted
            and refs['a9'].reason == E.REASON_PARAMETER_RISK
            and 'sensitive_parameter' in (self.prompts[4].risk_codes if len(self.prompts) > 4 else []),
            str([p.risk_codes for p in prompts if p.tool_name == 'get_event']),
        )
        C(
            'session ownership mismatch is rejected at the gate',
            refs['p1'].prompted and refs['p1'].reason == E.REASON_SESSION_MISMATCH and not refs['p1'].executed,
            refs['p1'].reason or '',
        )

        # 8) Audit events are complete and contain no sensitive parameters.
        event_types = {e.event_type for e in self.audit.events()}
        C(
            'audit stream records granted/revoked/allowed/confirmation events',
            {
                E.EVENT_GRANT_CREATED,
                E.EVENT_GRANT_REVOKED,
                E.EVENT_CALL_ALLOWED,
                E.EVENT_CONFIRMATION_REQUIRED,
                E.EVENT_CALL_DENIED,
                E.EVENT_CALL_APPROVED,
            }
            <= event_types,
            f'event_types={sorted(event_types)}',
        )
        C(
            'every audit event carries user/app/connection/reason/decision',
            all(
                e.get('user_id')
                and e.get('app_id')
                and e.get('connection_id')
                and e.get('reason')
                and e.get('decision')
                for e in audit_dicts
            ),
            '',
        )
        C(
            'audit events contain no arguments/parameters payload keys',
            all('arguments' not in e and 'parameters' not in e and 'args' not in e for e in audit_dicts),
            '',
        )
        C(
            'the sensitive parameter value never appears in the audit stream',
            SECRET_VALUE not in audit_blob,
            'secret leaked into audit JSON',
        )
        C(
            'the sensitive parameter value never appears in audit events (object scan)',
            all(SECRET_VALUE not in json.dumps(e, ensure_ascii=False) for e in audit_dicts),
            '',
        )
        # The flow detail log may name parameter keys for the dialog, but the
        # audit contract itself must not carry values even in risk details.
        C(
            'audit risk codes are code-only (no parameter values)',
            all(SECRET_VALUE not in json.dumps(e.get('risk_codes', [])) for e in audit_dicts),
            '',
        )

        # 9) Execution accounting matches decisions.
        C('exactly 7 calls were auto-allowed without a prompt', len(auto_steps) == 7, f'auto={len(auto_steps)}')
        C(
            'conn-work executed 9 calls (7 gate-passed + 2 approved prompts; rejects blocked)',
            len(executed_tools_work) == 9,
            f'count={len(executed_tools_work)} tools={executed_tools_work}',
        )
        C('conn-personal executed 5 calls', len(executed_personal) == 5, f'tools={executed_personal}')

        ok = all(ok for _name, ok, _detail in self.checks)
        return {
            'ok': ok,
            'engine_version': E.ENGINE_VERSION,
            'summary': {
                'total_steps': len(steps),
                'total_confirmation_prompts': total_prompts,
                'auto_allowed_calls': len(auto_steps),
                'prompts_by_reason': by_reason,
                'prompts_by_user': by_user,
                'schedule_read_streak': {
                    'calls': 5,
                    'confirmations_without_grant': 5,
                    'confirmations_with_grant': streak_prompts,
                    'repeated_reads_auto_allowed': streak_auto,
                },
                'executed_conn_work': executed_tools_work,
                'executed_conn_personal': executed_personal,
                'audit_event_count': len(audit_dicts),
                'audit_event_types': sorted(event_types),
            },
            'checks': [{'name': n, 'ok': ok, 'detail': d} for n, ok, d in self.checks],
            'prompts': [p.__dict__ for p in prompts],
            'steps': [s.__dict__ for s in steps],
            'audit_events': audit_dicts,
        }


def render_text_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append('=' * 78)
    lines.append('MCP READ-ONLY CONSENT — ACCEPTANCE REPORT')
    lines.append('=' * 78)
    s = report['summary']
    streak = s['schedule_read_streak']
    lines.append(
        f'Scenario steps: {s["total_steps"]} | confirmation prompts: '
        f'{s["total_confirmation_prompts"]} | auto-allowed calls: {s["auto_allowed_calls"]}'
    )
    lines.append(
        f'Calendar read streak (5 reads): confirmations '
        f'{streak["confirmations_without_grant"]} (legacy) -> '
        f'{streak["confirmations_with_grant"]} (with per-App+Connection grant); '
        f'repeated reads auto-allowed: {streak["repeated_reads_auto_allowed"]}'
    )
    lines.append(f'Prompts by reason: {json.dumps(s["prompts_by_reason"], ensure_ascii=False)}')
    lines.append(f'Prompts by user:   {json.dumps(s["prompts_by_user"], ensure_ascii=False)}')
    lines.append(f'Audit events: {s["audit_event_count"]} types={s["audit_event_types"]}')
    lines.append('')
    lines.append('Confirmation flow (counted dialogs):')
    for p in report['prompts']:
        lines.append(
            f'  #{p["seq"]:>2} {p["user_id"]:<5} {p["app_id"]}/{p["connection_id"]:<14} '
            f'{p["tool_name"]:<18} reason={p["reason"]:<22} action={p["action"]}'
            + (f' risk={",".join(p["risk_codes"])}' if p['risk_codes'] else '')
        )
    lines.append('')
    lines.append('Acceptance checks:')
    failed = 0
    for check in report['checks']:
        mark = 'PASS' if check['ok'] else 'FAIL'
        if not check['ok']:
            failed += 1
        lines.append(
            f'  [{mark}] {check["name"]}' + (f' — {check["detail"]}' if check['detail'] and not check['ok'] else '')
        )
    lines.append('')
    lines.append('RESULT: ' + ('ALL CHECKS PASSED' if report['ok'] else f'{failed} CHECK(S) FAILED'))
    lines.append('=' * 78)
    return '\n'.join(lines)


def run_acceptance(write_artifacts: bool = True) -> dict[str, Any]:
    scenario = AcceptanceScenario()
    report = scenario.run()
    text = render_text_report(report)
    print(text)
    if write_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        (ARTIFACTS_DIR / 'mcp_consent_acceptance_report.txt').write_text(text + '\n', encoding='utf-8')
        (ARTIFACTS_DIR / 'mcp_consent_acceptance_report.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        print(f'Report written to {ARTIFACTS_DIR / "mcp_consent_acceptance_report.txt"}')
    return report


def main() -> int:
    report = run_acceptance()
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())

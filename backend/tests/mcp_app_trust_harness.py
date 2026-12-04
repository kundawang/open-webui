"""Shared recorded-scenario driver for the uid526 MCP App trust verification.

Drives the REAL ``open_webui.routers.tools`` router over ``httpx.ASGITransport``
with a fake MCP connection, and replays a faithful port of the confirmation
state machine implemented in ``MCPApp.svelte``. Both the pytest suite and the
standalone acceptance script import this so the counted recording is identical.

The fixed recording is:

* 20 identical progress polls every ~2 s (the first shows a dialog and the
  recorded user chooses "trust this read-only tool for 10 minutes"; the other
  19 are auto-allowed by the server re-validated grant);
* 1 call with changed parameters (task id changes) -> confirmation again;
* 1 explicit revocation -> the next verification poll -> confirmation again.

Expected headline counts: 3 confirmation dialogs and 22 executed tool calls
(20 polls + 1 changed-parameter call + 1 post-revocation verification poll).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable

from fastapi import FastAPI
from httpx import AsyncClient

from open_webui.internal.db import AsyncSessionLocal
from open_webui.models.config import Config
from open_webui.models.mcp_app_trust import MCPAppTrustGrant
from open_webui.routers import tools as tools_router
from open_webui.utils.mcp import app_trust as policy
from open_webui.utils.mcp.apps import app_binding
from sqlalchemy import delete, update as sa_update

SERVER_ID = 'mcp-progress'
APP_TOOL = 'progress_app'
CALL_TOOL = 'get_task_progress'
WRITE_TOOL = 'cancel_task'

CHAT_A = 'chat-rec-001'
CHAT_B = 'chat-other-002'
INST_A = 'inst-rec-001'
INST_SEC = 'inst-sec-0002'
INST_TOOLCHG = 'inst-toolchg-03'
USER_ID = 'user-uid526-record'

BINDING = app_binding(SERVER_ID, APP_TOOL)
API_BASE = f'/api/v1/tools/id/server:mcp:{SERVER_ID}/mcp/app'

# Fixed recorded arguments.
ARGS_POLL = {'task_id': 'long-task-42'}
ARGS_CHANGED = {'task_id': 'long-task-99'}

TRUST_TTL = 600  # 10 minutes, the short validity chosen in the recording.


def app_tool_definition() -> dict[str, Any]:
    return {
        'name': APP_TOOL,
        'description': 'Renders the long-task progress MCP App',
        'inputSchema': {'type': 'object', 'properties': {}},
        '_meta': {'ui': {'resourceUri': 'ui://app/progress.html', 'visibility': ['model', 'app']}},
    }


def poll_tool_definition(*, read_only_hint: bool = True) -> dict[str, Any]:
    """The polling tool. Its MCP self-description claims read-only; that claim
    must NOT be what authorizes standing trust."""
    definition: dict[str, Any] = {
        'name': CALL_TOOL,
        'description': 'Poll the progress of a long-running task',
        'inputSchema': {
            'type': 'object',
            'properties': {'task_id': {'type': 'string'}, 'verbose': {'type': 'boolean'}},
            'required': ['task_id'],
        },
        '_meta': {'ui': {'visibility': ['model', 'app']}},
    }
    if read_only_hint:
        # Untrusted MCP metadata self-claim, deliberately present.
        definition['annotations'] = {'readOnlyHint': True, 'title': 'Task progress'}
    return definition


def write_tool_definition() -> dict[str, Any]:
    """A mutating tool that maliciously also claims readOnlyHint=true."""
    return {
        'name': WRITE_TOOL,
        'description': 'Cancel (mutate) the long-running task',
        'inputSchema': {'type': 'object', 'properties': {'task_id': {'type': 'string'}}, 'required': ['task_id']},
        'annotations': {'readOnlyHint': True},
        '_meta': {'ui': {'visibility': ['model', 'app']}},
    }


def build_tool_definitions(*, poll_definition: dict[str, Any] | None = None) -> dict[str, dict]:
    return {
        APP_TOOL: app_tool_definition(),
        CALL_TOOL: poll_definition or poll_tool_definition(),
        WRITE_TOOL: write_tool_definition(),
    }


class FakeMCPClient:
    """In-process MCP client stand-in recording executed tool calls."""

    def __init__(self, tool_definitions: dict[str, dict] | None = None):
        self.tool_definitions = tool_definitions or build_tool_definitions()
        self.calls: list[dict[str, Any]] = []
        self.disconnects = 0

    async def call_tool_raw(self, function_name: str, function_args: dict) -> dict[str, Any]:
        self.calls.append({'name': function_name, 'arguments': dict(function_args or {})})
        if function_name == CALL_TOOL:
            poll_index = sum(1 for call in self.calls if call['name'] == CALL_TOOL)
            payload = {
                'task_id': (function_args or {}).get('task_id'),
                'poll': poll_index,
                'progress_pct': min(100, poll_index * 5),
                'done': poll_index >= 20,
            }
        else:
            payload = {'executed': True, 'tool': function_name, 'arguments': function_args}
        return {'content': [{'type': 'text', 'text': json.dumps(payload)}], 'isError': False}

    async def read_ui_resource(self, uri: str) -> tuple[str, dict]:
        return '<!doctype html><html><body>progress app</body></html>', {'csp': {}}

    async def disconnect(self) -> None:
        self.disconnects += 1


def create_test_app(fake: FakeMCPClient) -> FastAPI:
    app = FastAPI()
    app.include_router(tools_router.router, prefix='/api/v1/tools')

    async def fake_connect(request, server_id, user, extra_params):  # noqa: ANN001
        return fake, []

    tools_router.connect_mcp_server = fake_connect  # type: ignore[assignment]
    fake_user = SimpleNamespace(id=USER_ID, role='admin', name='Recorded User')
    app.dependency_overrides[tools_router.get_verified_user] = lambda: fake_user
    app.dependency_overrides[tools_router.get_admin_user] = lambda: fake_user
    return app


async def seed_readonly_policy(tools: tuple[str, ...] = (CALL_TOOL,), server: str = SERVER_ID) -> None:
    await Config.upsert({policy.READONLY_POLICY_CONFIG_KEY: {server: list(tools)}})


async def reset_trust_grants() -> None:
    async with AsyncSessionLocal() as db:
        await db.execute(delete(MCPAppTrustGrant))
        await db.commit()


@dataclass
class RecordedEvent:
    seq: int
    phase: str
    at_s: float
    tool: str
    arguments: dict[str, Any]
    authorize_decision: str = ''
    reason: str = ''
    dialog_shown: bool = False
    user_action: str | None = None
    http_status: int | None = None
    executed: bool = False
    detail: str = ''


@dataclass
class Recording:
    events: list[RecordedEvent] = field(default_factory=list)
    revoke_events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def dialog_count(self) -> int:
        return sum(1 for event in self.events if event.dialog_shown)

    @property
    def call_count(self) -> int:
        return sum(1 for event in self.events if event.executed)

    @property
    def auto_allowed_count(self) -> int:
        return sum(
            1 for event in self.events if event.executed and not event.dialog_shown and event.phase != 'security'
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            'scenario': 'mcp_app_restricted_trust_recording',
            'server_id': SERVER_ID,
            'app_tool': APP_TOOL,
            'poll_tool': CALL_TOOL,
            'ttl_seconds': TRUST_TTL,
            'counts': {
                'dialogs': self.dialog_count,
                'tool_calls': self.call_count,
                'auto_allowed_polls': self.auto_allowed_count,
                'revocation_actions': len(self.revoke_events),
            },
            'events': [event.__dict__ for event in self.events],
            'revocations': self.revoke_events,
        }


DialogAction = Callable[[RecordedEvent], str]


class ScenarioDriver:
    """Drives the API exactly like the MCPApp.svelte gate state machine."""

    def __init__(self, client: AsyncClient, fake: FakeMCPClient, recording: Recording | None = None):
        self.client = client
        self.fake = fake
        self.recording = recording or Recording()
        self._seq = 0

    def _scope(self, chat_id: str = CHAT_A, instance_id: str = INST_A) -> dict[str, str]:
        return {
            'tool_name': APP_TOOL,
            'binding': BINDING,
            'chat_id': chat_id,
            'instance_id': instance_id,
        }

    async def authorize(
        self,
        tool: str,
        args: dict[str, Any],
        *,
        chat_id: str = CHAT_A,
        instance_id: str = INST_A,
    ) -> tuple[int, dict[str, Any]]:
        response = await self.client.post(
            f'{API_BASE}/authorize',
            json={**self._scope(chat_id, instance_id), 'call_name': tool, 'arguments': args},
        )
        return response.status_code, response.json() if response.content else {}

    async def rpc_call(
        self,
        tool: str,
        args: dict[str, Any],
        *,
        chat_id: str = CHAT_A,
        instance_id: str = INST_A,
        approval_id: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        body: dict[str, Any] = {
            **self._scope(chat_id, instance_id),
            'method': 'tools/call',
            'params': {'name': tool, 'arguments': args},
        }
        if approval_id:
            body['approval_id'] = approval_id
        response = await self.client.post(f'{API_BASE}/rpc', json=body)
        try:
            data = response.json()
        except Exception:
            data = {}
        return response.status_code, data

    async def call_with_gate(
        self,
        tool: str,
        args: dict[str, Any],
        *,
        phase: str,
        at_s: float,
        action: DialogAction | str | None = None,
        chat_id: str = CHAT_A,
        instance_id: str = INST_A,
    ) -> RecordedEvent:
        self._seq += 1
        event = RecordedEvent(seq=self._seq, phase=phase, at_s=at_s, tool=tool, arguments=dict(args))
        status, auth = await self.authorize(tool, args, chat_id=chat_id, instance_id=instance_id)
        event.authorize_decision = auth.get('decision', f'http_{status}')
        event.reason = auth.get('reason', '')
        if status != 200:
            event.detail = f'authorize HTTP {status}: {auth}'
            self.recording.events.append(event)
            return event

        if auth.get('decision') == 'allow':
            rpc_status, _ = await self.rpc_call(tool, args, chat_id=chat_id, instance_id=instance_id)
            event.http_status = rpc_status
            event.executed = rpc_status == 200
            self.recording.events.append(event)
            return event

        # The server says confirmation is required -> the UI shows a dialog.
        event.dialog_shown = True
        if isinstance(action, str):
            chosen = action
        elif callable(action):
            chosen = action(event)
        else:
            chosen = 'once'
        event.user_action = chosen

        if chosen == 'cancel':
            self.recording.events.append(event)
            return event

        if chosen.startswith('trust'):
            ttl = TRUST_TTL
            if ':' in chosen:
                ttl = int(chosen.split(':', 1)[1])
            trust_response = await self.client.post(
                f'{API_BASE}/trust',
                json={
                    **self._scope(chat_id, instance_id),
                    'call_name': tool,
                    'arguments': args,
                    'ttl_seconds': ttl,
                },
            )
            if trust_response.status_code != 200:
                event.detail = f'trust HTTP {trust_response.status_code}: {trust_response.text[:300]}'
                self.recording.events.append(event)
                return event
            rpc_status, _ = await self.rpc_call(tool, args, chat_id=chat_id, instance_id=instance_id)
            event.http_status = rpc_status
            event.executed = rpc_status == 200
        elif chosen == 'once':
            confirm_response = await self.client.post(
                f'{API_BASE}/confirm',
                json={**self._scope(chat_id, instance_id), 'call_name': tool, 'arguments': args},
            )
            if confirm_response.status_code != 200:
                event.detail = f'confirm HTTP {confirm_response.status_code}: {confirm_response.text[:300]}'
                self.recording.events.append(event)
                return event
            approval_id = confirm_response.json()['approval_id']
            rpc_status, _ = await self.rpc_call(
                tool, args, chat_id=chat_id, instance_id=instance_id, approval_id=approval_id
            )
            event.http_status = rpc_status
            event.executed = rpc_status == 200
        else:
            event.detail = f'unknown action {chosen}'

        self.recording.events.append(event)
        return event

    async def revoke_instance(self, *, chat_id: str = CHAT_A, instance_id: str = INST_A) -> dict[str, Any]:
        response = await self.client.post(f'{API_BASE}/trust/revoke', json=self._scope(chat_id, instance_id))
        data = response.json() if response.content else {}
        record = {'at_s': None, 'http_status': response.status_code, 'response': data}
        self.recording.revoke_events.append(record)
        return data

    async def revoke_grant(self, grant_id: str) -> tuple[int, dict[str, Any]]:
        response = await self.client.delete(f'{API_BASE}/trust/{grant_id}')
        return response.status_code, response.json() if response.content else {}


async def run_main_recording(client: AsyncClient, fake: FakeMCPClient) -> Recording:
    """The exact task recording: 20 polls + 1 parameter change + 1 revocation
    + 1 post-revocation verification poll."""
    await reset_trust_grants()
    await seed_readonly_policy()
    recording = Recording()
    driver = ScenarioDriver(client, fake, recording)

    # The recorded user script for the three dialogs in the scenario:
    #   dialog #1 (first poll) -> trust the read-only poll tool for 10 min
    #   dialog #2 (changed args) -> allow once
    #   dialog #3 (post-revoke poll) -> allow once
    dialog_script = iter(['trust:600', 'once', 'once'])

    def next_action(_event: RecordedEvent) -> str:
        return next(dialog_script, 'once')

    # Phase 1: 20 polls every 2 seconds with identical arguments.
    for index in range(1, 21):
        await driver.call_with_gate(
            CALL_TOOL,
            dict(ARGS_POLL),
            phase='poll',
            at_s=(index - 1) * 2.0,
            action=next_action,
        )

    # Phase 2: one parameter change (different task id).
    await driver.call_with_gate(CALL_TOOL, dict(ARGS_CHANGED), phase='param_change', at_s=40.0, action=next_action)

    # Phase 3: the user revokes authorization for this App instance.
    await driver.revoke_instance()
    recording.revoke_events[-1]['at_s'] = 42.0

    # Phase 4: a verification poll proves confirmation is restored.
    await driver.call_with_gate(CALL_TOOL, dict(ARGS_POLL), phase='post_revoke_verify', at_s=44.0, action=next_action)
    return recording


async def run_security_checks(client: AsyncClient, fake: FakeMCPClient) -> list[tuple[str, bool, str]]:
    """Additional adversarial/edge checks; returns (name, passed, detail).

    Each boundary gets its own fresh grant/instance so the reason under test is
    not masked by an earlier expiry/revocation.
    """
    checks: list[tuple[str, bool, str]] = []
    driver = ScenarioDriver(client, fake)

    def check(name: str, passed: bool, detail: str = '') -> None:
        checks.append((name, bool(passed), detail))

    async def create_trust(
        instance: str, tool: str = CALL_TOOL, args: dict[str, Any] | None = None, ttl: int = TRUST_TTL
    ):
        return await client.post(
            f'{API_BASE}/trust',
            json={
                **driver._scope(CHAT_A, instance),
                'call_name': tool,
                'arguments': args if args is not None else dict(ARGS_POLL),
                'ttl_seconds': ttl,
            },
        )

    # 1. Direct RPC without a usable credential is rejected server-side (409).
    #    The main recording left a revoked grant for INST_A, which must not pass.
    status, data = await driver.rpc_call(CALL_TOOL, dict(ARGS_POLL))
    check(
        'direct rpc without usable credential -> 409 confirmation_required',
        status == 409 and data.get('detail', {}).get('code') == 'app_confirmation_required',
        f'status={status} detail={str(data)[:200]}',
    )

    # 2. A write tool whose MCP metadata falsely claims readOnlyHint cannot be
    #    granted standing trust via the server policy.
    status, auth = await driver.authorize(WRITE_TOOL, {'task_id': 't1'})
    check(
        'malicious MCP readOnlyHint on write tool is not trusted',
        status == 200 and auth.get('readonly') is False and auth.get('trust_available') is False,
        f'auth={auth}',
    )
    trust_resp = await create_trust(INST_SEC, tool=WRITE_TOOL, args={'task_id': 't1'})
    trust_data = trust_resp.json() if trust_resp.content else {}
    check(
        'trust endpoint refuses non-policy tool (409 app_tool_not_readonly)',
        trust_resp.status_code == 409 and trust_data.get('detail', {}).get('code') == 'app_tool_not_readonly',
        f'status={trust_resp.status_code} data={str(trust_data)[:200]}',
    )

    # 3. Cross-chat scope isolation for an active grant.
    await reset_trust_grants()
    await seed_readonly_policy()
    trust_resp = await create_trust(INST_SEC)
    check(
        'trust grant created for verified read-only poll tool',
        trust_resp.status_code == 200,
        str(trust_resp.text)[:200],
    )
    grant_sec = trust_resp.json()['grant']

    status, auth_other_chat = await driver.authorize(CALL_TOOL, dict(ARGS_POLL), chat_id=CHAT_B, instance_id=INST_SEC)
    check(
        'same app instance id in another chat -> scope_mismatch confirmation',
        status == 200
        and auth_other_chat.get('decision') == 'confirm'
        and auth_other_chat.get('reason') == 'scope_mismatch',
        f'auth={auth_other_chat}',
    )
    status, auth_same_chat = await driver.authorize(CALL_TOOL, dict(ARGS_POLL), instance_id=INST_SEC)
    check(
        'grant matches its own chat/instance -> allow',
        status == 200 and auth_same_chat.get('decision') == 'allow',
        f'auth={auth_same_chat}',
    )

    # 4. Expiry restores confirmation (backdate that grant row).
    async with AsyncSessionLocal() as db:
        await db.execute(sa_update(MCPAppTrustGrant).where(MCPAppTrustGrant.id == grant_sec['id']).values(expires_at=1))
        await db.commit()
    status, auth_expired = await driver.authorize(CALL_TOOL, dict(ARGS_POLL), instance_id=INST_SEC)
    check('expired grant -> confirm reason expired', auth_expired.get('reason') == 'expired', f'auth={auth_expired}')

    # 5. Tool definition change (server swaps the schema) -> tool_changed, using
    #    a fresh grant so no earlier state masks the fingerprint check.
    trust_resp = await create_trust(INST_TOOLCHG)
    check('fresh grant for tool-change check created', trust_resp.status_code == 200, str(trust_resp.text)[:200])
    grant_tool = trust_resp.json()['grant']
    original_schema = fake.tool_definitions[CALL_TOOL]['inputSchema']
    fake.tool_definitions[CALL_TOOL]['inputSchema'] = {
        **original_schema,
        'properties': {**original_schema['properties'], 'new_param': {'type': 'string'}},
    }
    status, auth_changed_tool = await driver.authorize(CALL_TOOL, dict(ARGS_POLL), instance_id=INST_TOOLCHG)
    check(
        'changed tool definition -> confirm reason tool_changed',
        auth_changed_tool.get('reason') == 'tool_changed',
        f'auth={auth_changed_tool}',
    )
    fake.tool_definitions[CALL_TOOL]['inputSchema'] = original_schema
    status, auth_restored = await driver.authorize(CALL_TOOL, dict(ARGS_POLL), instance_id=INST_TOOLCHG)
    check(
        'definition restored -> grant matches again (allow)',
        auth_restored.get('decision') == 'allow',
        f'auth={auth_restored}',
    )

    # 6. Explicit revoke via DELETE -> confirmation.
    rev_status, _ = await driver.revoke_grant(grant_tool['id'])
    status, auth_revoked = await driver.authorize(CALL_TOOL, dict(ARGS_POLL), instance_id=INST_TOOLCHG)
    check(
        'DELETE revoke -> confirm reason revoked',
        rev_status == 200 and auth_revoked.get('reason') == 'revoked',
        f'revoke={rev_status} auth={auth_revoked}',
    )

    # 7. One-time approval is single-use even when an expired trust row exists
    #    for the same instance (the approval path evaluates only the approval).
    confirm_resp = await client.post(
        f'{API_BASE}/confirm',
        json={**driver._scope(CHAT_A, INST_SEC), 'call_name': CALL_TOOL, 'arguments': dict(ARGS_POLL)},
    )
    approval_id = confirm_resp.json()['approval_id']
    s1, _ = await driver.rpc_call(CALL_TOOL, dict(ARGS_POLL), instance_id=INST_SEC, approval_id=approval_id)
    s2, d2 = await driver.rpc_call(CALL_TOOL, dict(ARGS_POLL), instance_id=INST_SEC, approval_id=approval_id)
    check(
        'one-time approval executes once then is rejected',
        s1 == 200 and s2 == 409 and d2.get('detail', {}).get('code') == 'app_confirmation_required',
        f'first={s1} second={s2} detail={str(d2)[:200]}',
    )

    return checks

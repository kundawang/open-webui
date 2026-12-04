"""Tests for the restricted MCP App repeat-confirmation trust policy (uid526).

Covers:
  * pure policy: fingerprints, server-side read-only classification that ignores
    MCP self-claims, TTL validation and every re-confirmation trigger;
  * the real router over ASGI with a faked MCP connection, including the exact
    recorded scenario (20 polls + 1 parameter change + 1 revocation) and its
    dialog/call counts;
  * adversarial checks (write-tool self-claim, cross-chat, expiry, tool
    identity change, revoke, single-use once approval).

Run with the project test interpreter, e.g.:
  /home/lk/.cache/owui-venv/owui-test-venv/bin/python -m pytest backend/tests/test_mcp_app_trust.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

# Allow importing the shared scenario driver when pytest imports this as a
# package module (backend/tests has __init__.py).
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

import mcp_app_trust_harness as scenario  # noqa: E402
from open_webui.internal.db import Base, async_engine  # noqa: E402
from open_webui.utils.mcp import app_trust as policy  # noqa: E402


# ---------------------------------------------------------------------------
# Pure policy unit tests (no database / network)
# ---------------------------------------------------------------------------


def test_arguments_fingerprint_is_order_independent_and_sensitive():
    fp1 = policy.arguments_fingerprint({'task_id': 't1', 'verbose': True})
    fp2 = policy.arguments_fingerprint({'verbose': True, 'task_id': 't1'})
    assert fp1 == fp2 and len(fp1) == 64
    assert policy.arguments_fingerprint({'task_id': 't2', 'verbose': True}) != fp1
    assert policy.arguments_fingerprint({'task_id': 't1', 'verbose': False}) != fp1
    assert policy.arguments_fingerprint(None) == policy.arguments_fingerprint({})


def test_tool_identity_fingerprint_tracks_definition():
    tool = scenario.poll_tool_definition()
    fp1 = policy.tool_identity_fingerprint(tool)
    assert policy.tool_identity_fingerprint({**tool, 'name': scenario.CALL_TOOL}) == fp1
    changed = {**tool, 'inputSchema': {**tool['inputSchema'], 'properties': {'x': {'type': 'string'}}}}
    assert policy.tool_identity_fingerprint(changed) != fp1
    assert policy.tool_identity_fingerprint(None) == policy.tool_identity_fingerprint({})


@pytest.mark.parametrize('ttl', [60, 300, 600, 900, 1800])
def test_trust_ttl_accepts_short_windows(ttl):
    assert policy.validate_trust_ttl(ttl) == ttl


@pytest.mark.parametrize('bad', [0, 59, 1801, 10**9, '600', True, False, None])
def test_trust_ttl_rejects_long_or_invalid(bad):
    with pytest.raises(ValueError):
        policy.validate_trust_ttl(bad)


def test_readonly_classification_ignores_mcp_self_claims():
    poll = scenario.poll_tool_definition(read_only_hint=True)
    write = scenario.write_tool_definition()
    # No server-side policy at all -> nothing is grantable as standing trust,
    # even though both MCP definitions self-declare readOnlyHint=true.
    assert policy.classify_readonly(scenario.SERVER_ID, scenario.CALL_TOOL, None, None).verified is False
    assert policy.classify_readonly(scenario.SERVER_ID, scenario.WRITE_TOOL, None, None).verified is False
    assert poll['annotations']['readOnlyHint'] is True and write['annotations']['readOnlyHint'] is True

    # Operator global allowlist verifies the poll tool only.
    classification = policy.classify_readonly(
        scenario.SERVER_ID, scenario.CALL_TOOL, {scenario.SERVER_ID: [scenario.CALL_TOOL]}, None
    )
    assert classification.verified is True and classification.source == 'server_policy'
    # The malicious write tool is not on the list despite its metadata claim.
    write_class = policy.classify_readonly(
        scenario.SERVER_ID, scenario.WRITE_TOOL, {scenario.SERVER_ID: [scenario.CALL_TOOL]}, None
    )
    assert write_class.verified is False and write_class.source is None

    # Per-connection operator config is a second trusted source.
    connection = {'config': {'read_only_tools': [scenario.CALL_TOOL]}}
    conn_class = policy.classify_readonly(scenario.SERVER_ID, scenario.CALL_TOOL, {}, connection)
    assert conn_class.verified is True and conn_class.source == 'connection_config'
    # A comma-separated string is accepted too.
    connection_csv = {'config': {'read_only_tools': f'{scenario.CALL_TOOL},other_ro'}}
    assert policy.classify_readonly(scenario.SERVER_ID, scenario.CALL_TOOL, {}, connection_csv).verified is True


def _scope(**overrides) -> policy.CallScope:
    base = dict(
        user_id=scenario.USER_ID,
        chat_id=scenario.CHAT_A,
        instance_id=scenario.INST_A,
        server_id=scenario.SERVER_ID,
        app_tool_name=scenario.APP_TOOL,
        binding=scenario.BINDING,
        tool_name=scenario.CALL_TOOL,
        arguments_fingerprint=policy.arguments_fingerprint(scenario.ARGS_POLL),
        tool_fingerprint=policy.tool_identity_fingerprint(scenario.build_tool_definitions()[scenario.CALL_TOOL]),
    )
    base.update(overrides)
    return policy.CallScope(**base)


def _grant(**overrides) -> policy.GrantSnapshot:
    scope = _scope()
    base = dict(
        id='grant-1',
        kind=policy.KIND_TRUST if hasattr(policy, 'KIND_TRUST') else 'trust',
        user_id=scope.user_id,
        chat_id=scope.chat_id,
        instance_id=scope.instance_id,
        server_id=scope.server_id,
        app_tool_name=scope.app_tool_name,
        binding=scope.binding,
        tool_name=scope.tool_name,
        args_fingerprint=scope.arguments_fingerprint,
        tool_fingerprint=scope.tool_fingerprint,
        expires_at=10_000,
        revoked_at=None,
        consumed_at=None,
    )
    base.update(overrides)
    return policy.GrantSnapshot(**base)


def test_evaluate_scope_decision_matrix():
    scope = _scope()
    now = 1_000

    # No credential -> default confirmation.
    decision = policy.evaluate_scope(scope, [], now=now)
    assert decision.action == policy.DECISION_CONFIRM and decision.reason == policy.REASON_NO_GRANT

    # Matching valid trust -> allow.
    grant = _grant(expires_at=now + 600)
    decision = policy.evaluate_scope(scope, [grant], now=now)
    assert decision.allowed and decision.reason == policy.REASON_TRUSTED and decision.grant_id == 'grant-1'

    # Identical arguments but different key order share the fingerprint (built via
    # canonical JSON); a changed parameter does not.
    changed_args_scope = _scope(arguments_fingerprint=policy.arguments_fingerprint(scenario.ARGS_CHANGED))
    decision = policy.evaluate_scope(changed_args_scope, [grant], now=now)
    assert not decision.allowed and decision.reason == policy.REASON_ARGS_CHANGED

    # Tool definition changed identity.
    changed_tool_scope = _scope(tool_fingerprint='a' * 64)
    decision = policy.evaluate_scope(changed_tool_scope, [grant], now=now)
    assert decision.reason == policy.REASON_TOOL_CHANGED

    # Cross-chat.
    other_chat_scope = _scope(chat_id=scenario.CHAT_B)
    decision = policy.evaluate_scope(other_chat_scope, [grant], now=now)
    assert decision.reason == policy.REASON_SCOPE_MISMATCH

    # Cross-instance.
    other_inst_scope = _scope(instance_id=scenario.INST_SEC)
    decision = policy.evaluate_scope(other_inst_scope, [grant], now=now)
    assert decision.reason in {policy.REASON_SCOPE_MISMATCH, policy.REASON_NO_GRANT}

    # Expired.
    expired = _grant(id='g-exp', expires_at=now - 1)
    decision = policy.evaluate_scope(scope, [expired], now=now)
    assert decision.reason == policy.REASON_EXPIRED

    # Revoked.
    revoked = _grant(id='g-rev', expires_at=now + 600, revoked_at=now - 1)
    decision = policy.evaluate_scope(scope, [revoked], now=now)
    assert decision.reason == policy.REASON_REVOKED

    # One-time approval matching -> allow; consumed -> confirm.
    once = _grant(id='once-1', kind='once', expires_at=now + 120)
    decision = policy.evaluate_scope(scope, [once], now=now, kinds=('trust', 'once'))
    assert decision.allowed and decision.reason == policy.REASON_ONCE_APPROVED
    consumed = _grant(id='once-2', kind='once', expires_at=now + 120, consumed_at=now)
    decision = policy.evaluate_scope(scope, [consumed], now=now, kinds=('trust', 'once'))
    assert not decision.allowed and decision.reason == policy.REASON_REVOKED


# ---------------------------------------------------------------------------
# HTTP integration through the real router + recorded scenario
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def db_tables():
    # Import the builtin tool module so the full model table graph registers.
    import open_webui.tools.builtin  # noqa: F401

    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, checkfirst=True)
    yield


@pytest_asyncio.fixture
async def harness(monkeypatch, db_tables):
    fake = scenario.FakeMCPClient()
    app = scenario.create_test_app(fake)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://testserver') as client:
        await scenario.reset_trust_grants()
        yield SimpleNamespace(client=client, fake=fake, app=app)
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_recorded_scenario_counts_three_dialogs_twenty_two_calls(harness):
    recording = await scenario.run_main_recording(harness.client, harness.fake)

    counts = recording.to_dict()['counts']
    # The contract from the task: 20 polls + 1 parameter change + 1 revocation
    # verification -> 3 popups (first poll trust, changed param, post-revoke).
    assert counts['dialogs'] == 3, counts
    assert counts['tool_calls'] == 22, counts
    assert counts['auto_allowed_polls'] == 19, counts
    assert counts['revocation_actions'] == 1

    poll_events = [event for event in recording.events if event.phase == 'poll']
    assert len(poll_events) == 20
    assert poll_events[0].dialog_shown and poll_events[0].user_action == 'trust:600'
    assert all(not event.dialog_shown and event.authorize_decision == 'allow' for event in poll_events[1:])

    change = next(event for event in recording.events if event.phase == 'param_change')
    assert change.dialog_shown and change.reason == 'args_changed' and change.user_action == 'once'
    assert change.arguments == scenario.ARGS_CHANGED and change.executed

    verify = next(event for event in recording.events if event.phase == 'post_revoke_verify')
    assert verify.dialog_shown and verify.reason == 'revoked' and verify.user_action == 'once'
    assert verify.executed

    # The fake MCP server actually received exactly the recorded call sequence.
    poll_calls = [call for call in harness.fake.calls if call['name'] == scenario.CALL_TOOL]
    assert len(poll_calls) == 22
    assert poll_calls[0]['arguments'] == scenario.ARGS_POLL
    assert poll_calls[20]['arguments'] == scenario.ARGS_CHANGED  # 21st call = change
    assert poll_calls[21]['arguments'] == scenario.ARGS_POLL  # post-revoke verify


@pytest.mark.asyncio
async def test_security_boundaries(harness):
    checks = await scenario.run_security_checks(harness.client, harness.fake)
    failures = [(name, detail) for name, passed, detail in checks if not passed]
    assert not failures, 'security checks failed: ' + '; '.join(f'{name}: {detail}' for name, detail in failures)
    assert len(checks) >= 10


@pytest.mark.asyncio
async def test_default_is_per_call_confirmation_without_any_grant(harness):
    await scenario.reset_trust_grants()
    await scenario.seed_readonly_policy()
    driver = scenario.ScenarioDriver(harness.client, harness.fake)

    # Three identical polls with no trust: every call surfaces a dialog and the
    # recorded user allows once each time -> 3 dialogs / 3 calls (baseline).
    for _ in range(3):
        event = await driver.call_with_gate(
            scenario.CALL_TOOL, dict(scenario.ARGS_POLL), phase='poll-baseline', at_s=0, action='once'
        )
        assert event.dialog_shown and event.executed
    assert driver.recording.dialog_count == 3
    assert driver.recording.call_count == 3
    assert len([c for c in harness.fake.calls if c['name'] == scenario.CALL_TOOL]) == 3


@pytest.mark.asyncio
async def test_trust_list_and_instance_revoke_endpoints(harness):
    await scenario.reset_trust_grants()
    await scenario.seed_readonly_policy()
    client = harness.client

    # Create a grant through the same endpoint the dialog uses.
    trust_resp = await client.post(
        f'{scenario.API_BASE}/trust',
        json={
            **scenario.ScenarioDriver(client, harness.fake)._scope(),
            'call_name': scenario.CALL_TOOL,
            'arguments': dict(scenario.ARGS_POLL),
            'ttl_seconds': 300,
        },
    )
    assert trust_resp.status_code == 200, trust_resp.text
    grant_id = trust_resp.json()['grant']['id']

    # The Revoke bar lists active grants for this App instance.
    list_resp = await client.get(
        f'{scenario.API_BASE}/trust',
        params={'chat_id': scenario.CHAT_A, 'instance_id': scenario.INST_A},
    )
    assert list_resp.status_code == 200
    grants = list_resp.json()['grants']
    assert [g['id'] for g in grants] == [grant_id]
    assert grants[0]['tool_name'] == scenario.CALL_TOOL

    # Revoking the whole instance (the dialog/bar "revoke" action) clears it.
    revoke_resp = await client.post(
        f'{scenario.API_BASE}/trust/revoke',
        json={
            'tool_name': scenario.APP_TOOL,
            'binding': scenario.BINDING,
            'chat_id': scenario.CHAT_A,
            'instance_id': scenario.INST_A,
        },
    )
    assert revoke_resp.status_code == 200
    assert revoke_resp.json()['revoked_count'] == 1
    list_after = await client.get(
        f'{scenario.API_BASE}/trust',
        params={'chat_id': scenario.CHAT_A, 'instance_id': scenario.INST_A},
    )
    assert list_after.json()['grants'] == []

    # Admin readonly-policy endpoints are wired and enforce admin dependency.
    policy_resp = await client.get('/api/v1/tools/mcp/app/readonly-policy')
    assert policy_resp.status_code == 200
    assert policy_resp.json()['policy'] == {scenario.SERVER_ID: [scenario.CALL_TOOL]}

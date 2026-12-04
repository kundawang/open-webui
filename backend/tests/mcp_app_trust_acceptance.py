#!/usr/bin/env python3
"""Standalone acceptance recording for uid526 — restricted MCP App trust.

Reproduces the task's recorded scenario against the REAL tools router and the
REAL server-side trust policy/store (the MCP server and HTTP transport are
faked in-process; no network):

  * 20 progress polls every 2 s with identical arguments;
  * the first confirmation chooses "trust the server-verified read-only poll
    tool for 10 minutes" scoped to this chat + App instance + exact arguments;
  * polls 2-20 are auto-allowed after the server re-validates session, app
    binding/instance, tool identity and the grant;
  * 1 call with changed parameters restores the confirmation dialog;
  * 1 revocation (Revoke) invalidates the grant immediately;
  * 1 verification poll after revocation shows the dialog again.

It then runs adversarial checks (MCP self-claimed read-only on a write tool,
cross-chat, expiry, tool-definition change, delete-revoke, one-time approval
replay).

Headline acceptance numbers:
  dialogs = 3 (first poll trust, changed parameter, post-revocation verify)
  tool calls executed = 22 (20 polls + 1 changed + 1 post-revoke verify)
  auto-allowed identical polls = 19
  baseline without trust would be 22 dialogs for the same 22 calls.

Usage: python -I tests/mcp_app_trust_acceptance.py [backend_dir]
Exit code 0 only if every check passes. Writes the recording to
<repo>/artifacts/mcp_app_trust_recording.json and a report to
<repo>/artifacts/mcp_app_trust_report.md.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else SCRIPT_DIR.parents[0]
if not (BACKEND_DIR / 'open_webui').is_dir():
    BACKEND_DIR = Path('/home/lk/feedback-tblukifqeVmDOfPb/uid526/backend')
REPO_ROOT = BACKEND_DIR.parents[0] if BACKEND_DIR.name == 'backend' else BACKEND_DIR

_WORK = Path(tempfile.mkdtemp(prefix='uid526-mcp-app-trust-accept-'))
os.environ.setdefault('WEBUI_SECRET_KEY', 'uid526-mcp-app-trust-accept-secret')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')
os.environ.setdefault('DATA_DIR', str(_WORK / 'data'))
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_WORK / "acceptance.db"}')
os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
os.environ['no_proxy'] = '127.0.0.1,localhost,::1'
Path(os.environ['DATA_DIR']).mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

import mcp_app_trust_harness as scenario  # noqa: E402
from httpx import ASGITransport, AsyncClient  # noqa: E402
from open_webui.internal.db import Base, async_engine  # noqa: E402


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, passed: bool, detail: str = '') -> None:
        checks.append((name, bool(passed), detail))
        print(f'[{"PASS" if passed else "FAIL"}] {name}' + (f' -- {detail}' if detail and not passed else ''))

    started = time.time()

    async def run() -> tuple[object, object, list]:
        # Register the full model table graph and create the SQLite schema.
        import open_webui.tools.builtin  # noqa: F401

        async with async_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, checkfirst=True)

        fake = scenario.FakeMCPClient()
        app = scenario.create_test_app(fake)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url='http://uid526-accept') as client:
            recording = await scenario.run_main_recording(client, fake)
            security = await scenario.run_security_checks(client, fake)
        return recording, fake, security

    recording, fake, security = asyncio.run(run())

    counts = recording.to_dict()['counts']
    print('\n=== Recorded scenario counts (20 polls + 1 param change + 1 revocation) ===')
    print(json.dumps(counts, indent=2))
    print(
        f'Fake MCP server received {len(fake.calls)} total call_tool_raw invocations '
        f'({sum(1 for c in fake.calls if c["name"] == scenario.CALL_TOOL)} progress polls)'
    )

    # --- Headline count contract -------------------------------------------------
    check(
        'dialog count == 3 (trust grant, param change, post-revoke verify)',
        counts['dialogs'] == 3,
        f'actual={counts["dialogs"]}',
    )
    check(
        'executed tool-call count == 22 (20 polls + 1 change + 1 verify)',
        counts['tool_calls'] == 22,
        f'actual={counts["tool_calls"]}',
    )
    check(
        'identical polls auto-allowed without dialog == 19',
        counts['auto_allowed_polls'] == 19,
        f'actual={counts["auto_allowed_polls"]}',
    )
    check(
        'revocation action recorded exactly once',
        counts['revocation_actions'] == 1,
        f'actual={counts["revocation_actions"]}',
    )

    poll_events = [e for e in recording.events if e.phase == 'poll']
    check(
        'all 20 poll events present with 2s spacing',
        len(poll_events) == 20 and [e.at_s for e in poll_events] == [i * 2.0 for i in range(20)],
        f'polls={len(poll_events)}',
    )
    check(
        'first poll dialog offers and records trust:600',
        poll_events[0].dialog_shown
        and poll_events[0].user_action == 'trust:600'
        and poll_events[0].authorize_decision == 'confirm'
        and poll_events[0].reason == 'no_grant',
    )
    check(
        'polls 2-20 skipped the dialog and were server-allowed',
        all(not e.dialog_shown and e.authorize_decision == 'allow' and e.executed for e in poll_events[1:]),
        str(
            [(e.seq, e.authorize_decision, e.reason) for e in poll_events[1:] if not (e.authorize_decision == 'allow')]
        ),
    )
    change = next(e for e in recording.events if e.phase == 'param_change')
    check(
        'parameter change restores confirmation (args_changed)',
        change.dialog_shown and change.reason == 'args_changed' and change.user_action == 'once' and change.executed,
        f'reason={change.reason} action={change.user_action}',
    )
    verify = next(e for e in recording.events if e.phase == 'post_revoke_verify')
    check(
        'post-revocation poll restores confirmation (revoked)',
        verify.dialog_shown and verify.reason == 'revoked' and verify.user_action == 'once' and verify.executed,
        f'reason={verify.reason}',
    )
    check(
        'revoke endpoint reported revoked_count >= 1',
        recording.revoke_events[0]['response'].get('revoked_count', 0) >= 1,
        str(recording.revoke_events[0]['response']),
    )

    expected_call_args = [dict(scenario.ARGS_POLL)] * 20 + [dict(scenario.ARGS_CHANGED)] + [dict(scenario.ARGS_POLL)]
    progress_calls = [c['arguments'] for c in fake.calls if c['name'] == scenario.CALL_TOOL]
    # The main recording runs before the adversarial security checks, so its 22
    # calls are the first 22 progress-tool invocations on the shared fake.
    main_call_args = progress_calls[: len(expected_call_args)]
    divergence = next(
        ((i, a, b) for i, (a, b) in enumerate(zip(main_call_args, expected_call_args)) if a != b),
        None,
    )
    check(
        'MCP server call argument sequence matches the recording (20 same + changed + same)',
        main_call_args == expected_call_args and len(main_call_args) == len(expected_call_args),
        f'got {len(progress_calls)} progress calls total; main sequence divergence: {divergence}',
    )

    # --- Security / policy checks ------------------------------------------------
    for name, passed, detail in security:
        check(name, passed, detail)

    # --- Persist the recording + human report -----------------------------------
    artifacts_dir = REPO_ROOT / 'artifacts'
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    recording_path = artifacts_dir / 'mcp_app_trust_recording.json'
    payload = recording.to_dict()
    payload['acceptance'] = {
        'passed': all(passed for _n, passed, _d in checks),
        'checks_total': len(checks),
        'checks_passed': sum(1 for _n, passed, _d in checks if passed),
        'duration_seconds': round(time.time() - started, 2),
        'baseline_without_trust_dialogs': counts['tool_calls'],
        'policy': {
            'default': 'confirm_every_call',
            'trust_scope': [
                'user',
                'chat',
                'app_instance',
                'server',
                'app_tool_binding',
                'called_tool',
                'args_fingerprint',
                'tool_fingerprint',
            ],
            'ttl_choices_seconds': list(scenario.policy.TRUST_TTL_CHOICES),
            'readonly_sources': ['server_policy_config', 'connection_config'],
            'mcp_self_metadata_used_for_readonly': False,
            'reconfirm_triggers': [
                'args_changed',
                'tool_changed',
                'write_or_unclassified_tool',
                'cross_chat',
                'cross_instance',
                'ttl_expiry',
                'revocation',
            ],
        },
    }
    recording_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')

    report_path = artifacts_dir / 'mcp_app_trust_report.md'
    failed = [c for c in checks if not c[1]]
    lines = [
        '# MCP App restricted trust — recorded scenario verification (uid526)',
        '',
        f'- Result: **{"PASS" if not failed else "FAIL"}** ({sum(1 for _, p, _ in checks if p)}/{len(checks)} checks passed)',
        '- Recording: `artifacts/mcp_app_trust_recording.json`',
        '',
        '## Count reconciliation (the requested 20 polls / 1 param change / 1 revocation)',
        '',
        '| Metric | Expected | Actual |',
        '| --- | --- | --- |',
        f'| Confirmation dialogs | 3 | {counts["dialogs"]} |',
        f'| Executed tool calls | 22 | {counts["tool_calls"]} |',
        f'| Auto-allowed identical polls | 19 | {counts["auto_allowed_polls"]} |',
        f'| Revocation actions | 1 | {counts["revocation_actions"]} |',
        f'| Baseline dialogs without trust (one per call) | 22 | {counts["tool_calls"]} |',
        '',
        'Dialog timeline:',
        '1. Poll #1 (identical args) → dialog → user trusts `get_task_progress` (server-verified read-only) for 600 s, scoped to this chat + App instance + exact args/tool identity.',
        '2. Polls #2–#20 → server re-validates the grant on every call → **no dialog**, 19 calls executed.',
        '3. Parameter change (`task_id: long-task-42` → `long-task-99`) → fingerprint mismatch → **dialog** → allow once → 1 call.',
        '4. User clicks Revoke for the App instance → grant revoked immediately.',
        '5. Post-revocation verification poll (original args) → grant revoked → **dialog** → allow once → 1 call.',
        '',
        '## Security checks',
        '',
    ]
    for name, passed, detail in checks:
        lines.append(f'- [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if not passed and detail else ''))
    lines += [
        '',
        '## Policy guarantees implemented',
        '',
        '- Default remains per-call confirmation; the exemption is opt-in and narrow.',
        '- Standing trust is only created for tools classified read-only by Open WebUI server-side policy '
        '(`chat.mcp_app.readonly_tools` admin allowlist or the MCP connection `config.read_only_tools`). '
        'MCP `annotations.readOnlyHint` / `_meta` self-claims are never used (a write tool falsely claiming read-only is refused).',
        '- Every call re-validates the authenticated session, chat ownership, HMAC app binding, App instance, '
        'server/tool visibility and the grant (TTL, revocation, argument fingerprint, tool-definition fingerprint).',
        '- Parameter changes, tool definition changes, write/unclassified tools, cross-chat or cross-instance use, '
        'expiry and revocation all restore confirmation immediately.',
        '',
    ]
    report_path.write_text('\n'.join(lines), encoding='utf-8')

    print(f'\nRecording written: {recording_path}')
    print(f'Report written:    {report_path}')
    print(f'\nACCEPTANCE {"OK" if not failed else "FAILED"}: {len(checks) - len(failed)}/{len(checks)} checks passed')
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())

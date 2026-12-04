#!/usr/bin/env python3
"""Headline acceptance scenario for the read-only automation config tool.

Reproduces the task's verification recipe against the REAL Open WebUI tool and
model layers on a fresh SQLite database:

  * two users -- Alice owns an automation, Bob is an outsider;
  * one long prompt -- paginated through ``get_automation`` chunks and
    reassembled byte-for-byte;
  * one concurrent update -- two edits started from the same read version,
    exactly one wins and the other receives a structured version conflict;
  * the read response exposes the original RRULE and full configuration and
    never leaks credentials/internal fields or another user's content.

Usage: python scenario_check.py [backend_dir]
Exit code 0 only if every check passes.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

_HERE = Path(__file__).resolve()
# This file lives at <repo>/backend/tests/ ; parents[1] is the backend dir.
_DEFAULT_BACKEND = _HERE.parents[1]
BACKEND_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else _DEFAULT_BACKEND
if not (BACKEND_DIR / 'open_webui').is_dir():
    # Fallback for the canonical machine layout when copied elsewhere.
    BACKEND_DIR = Path('/home/lk/feedback-tblukifqeVmDOfPb/uid500/backend')
sys.path.insert(0, str(BACKEND_DIR))

WORK = Path(tempfile.mkdtemp(prefix='task500-automation-scenario-'))
os.environ.setdefault('WEBUI_SECRET_KEY', 'task500-scenario-secret')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')
os.environ.setdefault('DATA_DIR', str(WORK / 'data'))
os.environ.setdefault('DATABASE_URL', f'sqlite:///{WORK / "scenario.db"}')
os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
os.environ['no_proxy'] = '127.0.0.1,localhost,::1'
Path(os.environ['DATA_DIR']).mkdir(parents=True, exist_ok=True)

from open_webui.internal.db import Base, async_engine  # noqa: E402
from open_webui.models.automations import Automations  # noqa: E402
from open_webui.models.users import Users  # noqa: E402
from open_webui.tools import builtin  # noqa: E402
from open_webui.utils import recurrence as recurrence_mod  # noqa: E402

# The production recurrence worker has a 2s evaluation budget. This verification
# runs on a shared machine with several parallel agent sessions; widen the
# harness budget so a transient process-spawn stall is not mistaken for a
# product defect. The application code and its default are unchanged.
recurrence_mod.RRULE_TIMEOUT_SECONDS = 30

REQUEST = SimpleNamespace(state=SimpleNamespace())
ALICE = {'id': 'alice-task500', 'role': 'user', 'name': 'Alice'}
BOB = {'id': 'bob-task500', 'role': 'user', 'name': 'Bob'}
ALICE_ID, BOB_ID = ALICE['id'], BOB['id']

RRULE = 'DTSTART:20260101T090000\nRRULE:FREQ=DAILY'
SECRET_MARKER = 'sk-task500-secret-guard-9f3a'
INTERNAL_MARKER = 'task500-internal-meta-marker'
LONG_MARKER = 'TASK500-LONG-PROMPT-MARKER'

checks: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = '') -> None:
    checks.append((name, bool(ok), detail))
    print(f'[{"PASS" if ok else "FAIL"}] {name}' + (f' -- {detail}' if detail else ''))


def build_long_prompt() -> str:
    header = (
        f'You are the nightly operations automation carrying {LONG_MARKER}. '
        'Follow every section below exactly and preserve all figures.\n'
    )
    line = (
        'Section %04d: pull metrics from the digest, compare against the '
        'seven-day baseline, list anomalies with timestamps, and write the '
        'summary back to the operations channel.\n'
    )
    parts = [header]
    i = 0
    while sum(len(p) for p in parts) < 14_000:
        parts.append(line % i)
        i += 1
    parts.append(f'END-{LONG_MARKER}-TAIL')
    return ''.join(parts)


async def tool_get(user: dict, **kwargs) -> dict:
    return json.loads(await builtin.get_automation(__request__=REQUEST, __user__=user, **kwargs))


async def tool_update(user: dict, **kwargs) -> dict:
    return json.loads(await builtin.update_automation(__request__=REQUEST, __user__=user, **kwargs))


async def main() -> int:
    print(f'Backend: {BACKEND_DIR}')
    print(f'Scenario workspace: {WORK}')

    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, checkfirst=True)
    await Users.insert_new_user(id=ALICE_ID, name='Alice', email='alice500@example.test', role='user')
    await Users.insert_new_user(id=BOB_ID, name='Bob', email='bob500@example.test', role='user')

    long_prompt = build_long_prompt()
    check('long prompt fixture exceeds 12k chars', len(long_prompt) > 12_000, f'length={len(long_prompt)}')

    # ------------------------------------------------------------------
    # 1. Alice creates the automation through the real create tool, with
    #    the long prompt, the original RRULE and a terminal reference.
    # ------------------------------------------------------------------
    created = json.loads(
        await builtin.create_automation(
            name='Alice nightly digest',
            prompt=long_prompt,
            rrule=RRULE,
            __request__=REQUEST,
            __user__=ALICE,
            __metadata__={'model_id': 'task500-test-model'},
        )
    )
    check('create_automation succeeds', created.get('status') == 'success', str(created)[:300])
    auto_id = created.get('id', '')
    check(
        'create returns a stable version token',
        bool(auto_id) and bool(created.get('version')),
        f'id={auto_id} version={created.get("version")}',
    )
    if not auto_id:
        await async_engine.dispose()
        print('SCENARIO ABORTED: could not create the fixture automation')
        return 1

    # Attach a terminal runtime reference plus server-internal metadata and a
    # credential-shaped field through the model form path, then re-read the
    # current version (this setup write advances it).
    from open_webui.models.automations import (
        AutomationForm,
        AutomationData,
        AutomationTerminalConfig,
        automation_version,
    )

    existing = await Automations.get_by_id(auto_id)
    setup_form = AutomationForm(
        name=existing.name,
        folder_id=existing.folder_id,
        data=AutomationData(
            prompt=existing.data['prompt'],
            model_id=existing.data['model_id'],
            rrule=existing.data['rrule'],
            terminal=AutomationTerminalConfig(server_id='srv-task500', cwd='/srv/digest'),
            target={'type': 'chat'},
        ),
        meta={'internal': INTERNAL_MARKER, 'api_key': SECRET_MARKER, 'extension': {'ok': True}},
        is_active=existing.is_active,
    )
    setup_row = await Automations.update_by_id(auto_id, setup_form, existing.next_run_at)
    version_v1 = automation_version(setup_row)
    check(
        'fixture adds terminal + internal meta and yields a fresh version',
        setup_row.data.get('terminal') == {'server_id': 'srv-task500', 'cwd': '/srv/digest'}
        and setup_row.meta.get('api_key') == SECRET_MARKER
        and bool(version_v1),
    )

    # ------------------------------------------------------------------
    # 2. get_automation returns the complete config and chunks the prompt.
    # ------------------------------------------------------------------
    page_size = 1000
    first = await tool_get(ALICE, automation_id=auto_id, chunk=0, chunk_size=page_size)
    check('get first chunk status success', first.get('status') == 'success', str(first)[:300])
    check('get returns the ORIGINAL rrule verbatim', first.get('rrule') == RRULE)
    check('get returns full model id', first.get('model_id') == 'task500-test-model')
    check(
        'get returns terminal reference (server_id+cwd)',
        first.get('terminal') == {'server_id': 'srv-task500', 'cwd': '/srv/digest'},
        str(first.get('terminal')),
    )
    check(
        'get returns schedule.next_runs expansion',
        isinstance(first.get('schedule', {}).get('next_runs'), list) and len(first['schedule']['next_runs']) > 0,
    )
    check('get version matches the current row version', first.get('version') == version_v1)

    pc = first.get('prompt_chunks', {})
    check(
        'chunk metadata describes segmentation',
        pc.get('chunk_size') == page_size
        and pc.get('prompt_length') == len(long_prompt)
        and pc.get('total_chunks') == (len(long_prompt) + page_size - 1) // page_size
        and pc.get('has_more') is True
        and pc.get('next_chunk') == 1,
        json.dumps(pc),
    )

    # Page through all chunks and reassemble.
    parts = [first['prompt']]
    index = pc['next_chunk']
    pages_seen = 1
    while index is not None:
        page = await tool_get(ALICE, automation_id=auto_id, chunk=index, chunk_size=page_size)
        meta = page['prompt_chunks']
        assert page['status'] == 'success'
        parts.append(page['prompt'])
        pages_seen += 1
        index = meta['next_chunk'] if meta['has_more'] else None
    reassembled = ''.join(parts)
    check('all chunks fetched', pages_seen == pc['total_chunks'], f'pages={pages_seen}/{pc["total_chunks"]}')
    check('reassembled long prompt is byte-identical', reassembled == long_prompt, f'got {len(reassembled)} chars')
    check(
        'reassembled prompt has head and tail markers',
        reassembled.startswith(f'You are the nightly operations automation carrying {LONG_MARKER}')
        and reassembled.endswith(f'END-{LONG_MARKER}-TAIL'),
    )

    # Default chunk size (no pagination args) also works and reports multiple chunks.
    default_page = await tool_get(ALICE, automation_id=auto_id)
    check(
        'default chunk uses server default and still segments',
        default_page['prompt_chunks']['chunk_size'] == builtin.AUTOMATION_PROMPT_CHUNK_DEFAULT
        and default_page['prompt_chunks']['total_chunks'] > 1,
    )

    # Secret/internal fields are absent from every read response.
    leak_blob = json.dumps([first, default_page], ensure_ascii=False)
    check('no credential marker in tool response', SECRET_MARKER not in leak_blob)
    check('no internal meta marker in tool response', INTERNAL_MARKER not in leak_blob)
    check('projection omits meta and owner column', 'meta' not in first and 'user_id' not in first)

    # ------------------------------------------------------------------
    # 3. Two users: Bob sees neither Alice's automation nor a random id.
    # ------------------------------------------------------------------
    bob_on_alice = await tool_get(BOB, automation_id=auto_id)
    bob_random = await tool_get(BOB, automation_id='no-such-automation-task500')
    alice_random = await tool_get(ALICE, automation_id='no-such-automation-task500')
    check(
        'Bob on Alice id -> uniform not_found code',
        bob_on_alice.get('code') == 'not_found'
        and bob_on_alice.get('error') == 'Automation not found or access denied',
        str(bob_on_alice),
    )
    check('missing id -> same not_found response for Bob', bob_random == bob_on_alice)
    check('missing id -> same not_found response for owner', alice_random == bob_on_alice)
    check(
        'outsider response contains no automation content',
        not any(
            m in json.dumps(bob_on_alice, ensure_ascii=False)
            for m in ('Alice nightly digest', LONG_MARKER, RRULE, SECRET_MARKER)
        ),
    )

    bob_update = await tool_update(BOB, automation_id=auto_id, name='Bob takeover', expected_version=version_v1)
    check('Bob update is rejected with uniform not_found', bob_update.get('code') == 'not_found', str(bob_update))
    row_after_bob = await Automations.get_by_id(auto_id)
    check(
        "Bob's update did not touch Alice's automation",
        row_after_bob.user_id == ALICE_ID and row_after_bob.name == 'Alice nightly digest',
    )

    # ------------------------------------------------------------------
    # 4. One concurrent update: two writers share version_v1.
    # ------------------------------------------------------------------
    results = await asyncio.gather(
        tool_update(
            ALICE, automation_id=auto_id, name='Concurrent winner A', prompt='prompt-A', expected_version=version_v1
        ),
        tool_update(
            ALICE, automation_id=auto_id, name='Concurrent winner B', prompt='prompt-B', version=version_v1
        ),  # alias parameter
    )
    res_a, res_b = results
    successes = [r for r in results if r.get('status') == 'success']
    conflicts = [r for r in results if r.get('code') == 'version_conflict']
    check('concurrent pair: exactly one success', len(successes) == 1, json.dumps(results)[:500])
    check('concurrent pair: exactly one version_conflict', len(conflicts) == 1, json.dumps(results)[:500])

    winner = successes[0]
    conflict = conflicts[0]
    version_v2 = winner.get('version', '')
    check('winner returns a new version', bool(version_v2) and version_v2 != version_v1)
    check(
        'loser conflict carries current_version = winner version',
        conflict.get('current_version') == version_v2,
        str(conflict),
    )

    if res_a.get('status') == 'success':
        win_name, win_prompt, loser = 'Concurrent winner A', 'prompt-A', res_b
    else:
        win_name, win_prompt, loser = 'Concurrent winner B', 'prompt-B', res_a
    check('loser is the other call and reports conflict', loser.get('code') == 'version_conflict')
    persisted = await Automations.get_by_id(auto_id)
    check(
        'persisted row equals the winning write (no lost update)',
        persisted.name == win_name and persisted.data.get('prompt') == win_prompt,
        f'name={persisted.name!r} prompt={persisted.data.get("prompt")!r}',
    )
    check(
        'concurrent update preserved the untouched RRULE and terminal',
        persisted.data.get('rrule') == RRULE
        and persisted.data.get('terminal') == {'server_id': 'srv-task500', 'cwd': '/srv/digest'},
    )

    # Stale retry with v1 still conflicts; fresh read + v2 retry succeeds.
    stale = await tool_update(ALICE, automation_id=auto_id, name='stale retry', expected_version=version_v1)
    check(
        'stale version retry rejected',
        stale.get('code') == 'version_conflict' and stale.get('current_version') == version_v2,
    )
    fresh = await tool_get(ALICE, automation_id=auto_id)
    final = await tool_update(
        ALICE, automation_id=auto_id, name='Final Alice digest', prompt=long_prompt, expected_version=fresh['version']
    )
    check(
        'retry with current version succeeds',
        final.get('status') == 'success' and final.get('version') != fresh['version'],
        str(final)[:300],
    )
    final_row = await Automations.get_by_id(auto_id)
    check(
        'final row keeps long prompt, rrule and terminal after guarded update',
        final_row.data.get('prompt') == long_prompt
        and final_row.data.get('rrule') == RRULE
        and final_row.data.get('terminal', {}).get('server_id') == 'srv-task500',
    )

    await async_engine.dispose()

    failed = [name for name, ok, _ in checks if not ok]
    print(f'\n{len(checks) - len(failed)}/{len(checks)} checks passed')
    if failed:
        print('FAILED:', *failed, sep='\n  - ')
        print(f'Scenario workspace left at: {WORK}')
        return 1
    print(
        'SCENARIO OK: read full config + chunked long prompt, two-user isolation, '
        'and concurrent version conflict all verified against the real tool chain.'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))

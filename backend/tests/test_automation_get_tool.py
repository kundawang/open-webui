"""Verification for the read-only automation configuration tool ``get_automation``.

The task's acceptance recipe runs against the REAL Open WebUI tool + model
layers on a fresh SQLite database with two users, one concurrent version-guarded
update and one long prompt:

* ``get_automation`` returns the complete config (original RRULE, full prompt via
  chunks, model, target and terminal reference) plus a stable ``version``;
* long prompts are paginated in deterministic chunks that reassemble exactly;
* credential-shaped keys and server-internal metadata never appear;
* a missing id and another user's id return the SAME not-found response and
  never leak content;
* two concurrent updates started from one read version produce exactly one
  winner and one ``version_conflict`` carrying the current version; a retry
  with the current version succeeds;
* partial updates preserve the fields the tool does not expose (terminal and
  meta) instead of overwriting them.

The socket/event helpers are not needed by the automation tools; everything
here is the production model/tool path.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio
from open_webui.internal.db import Base, async_engine
from open_webui.models.automations import (
    AutomationData,
    AutomationForm,
    Automations,
    AutomationTerminalConfig,
    automation_version,
)
from open_webui.models.users import Users
from open_webui.tools import builtin
from open_webui.utils.tools import get_builtin_tool_spec, get_builtin_tools

REQUEST = SimpleNamespace(state=SimpleNamespace())
ALICE = {'id': 'alice-uid500', 'role': 'user', 'name': 'Alice'}
BOB = {'id': 'bob-uid500', 'role': 'user', 'name': 'Bob'}
ADMIN = {'id': 'admin-uid500', 'role': 'admin', 'name': 'Admin'}
ALICE_ID = ALICE['id']
BOB_ID = BOB['id']

RRULE_DAILY_9 = 'DTSTART:20260101T090000\nRRULE:FREQ=DAILY'
LONG_PROMPT_MARKER = 'LONG-PROMPT-MARKER-uid500'


def build_long_prompt(length: int = 24_000) -> str:
    """Build a long prompt with periodic unique markers and a tail sentinel."""
    header = f'You are the nightly report automation ({LONG_PROMPT_MARKER}).\n'
    line = (
        'Section %04d: collect metrics, summarize anomalies, and append the '
        'result to the operations digest. Keep every figure exact.\n'
    )
    parts = [header]
    section = 0
    while sum(len(p) for p in parts) < length - 200:
        parts.append(line % section)
        section += 1
    parts.append(f'END-{LONG_PROMPT_MARKER}-TAIL')
    prompt = ''.join(parts)
    return prompt[:length] if len(prompt) > length else prompt


@pytest_asyncio.fixture
async def db():
    # Fresh schema per test so the two-user / concurrency scenario is isolated.
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(lambda sync_conn: Base.metadata.create_all(sync_conn, checkfirst=True))
    await Users.insert_new_user(id=ALICE_ID, name='Alice', email='alice-uid500@example.test', role='user')
    await Users.insert_new_user(id=BOB_ID, name='Bob', email='bob-uid500@example.test', role='user')
    yield
    await async_engine.dispose()


async def call_get(user: dict, **kwargs) -> dict:
    raw = await builtin.get_automation(__request__=REQUEST, __user__=user, **kwargs)
    return json.loads(raw)


async def call_update(user: dict, **kwargs) -> dict:
    raw = await builtin.update_automation(__request__=REQUEST, __user__=user, **kwargs)
    return json.loads(raw)


async def make_automation(
    owner_id: str = ALICE_ID,
    *,
    name: str = 'Nightly digest',
    prompt: str = 'Summarize today',
    rrule: str = RRULE_DAILY_9,
    model_id: str = 'gpt-test-model',
    terminal: dict | None = None,
    meta: dict | None = None,
    active: bool = True,
) -> object:
    form = AutomationForm(
        name=name,
        folder_id=None,
        data=AutomationData(
            prompt=prompt,
            model_id=model_id,
            rrule=rrule,
            terminal=AutomationTerminalConfig(**terminal) if terminal else None,
            target={'type': 'chat'},
        ),
        meta=meta,
        is_active=active,
    )
    return await Automations.insert(owner_id, form, 1_700_000_000_000_000_000)


def test_get_automation_spec_is_read_only_and_hides_context_params():
    spec = get_builtin_tool_spec(builtin.get_automation)
    assert spec['name'] == 'get_automation'
    props = spec['parameters']['properties']
    assert set(props) == {'automation_id', 'chunk', 'chunk_size'}
    assert spec['parameters']['required'] == ['automation_id']
    assert props['chunk']['type'] == 'integer'
    assert props['chunk_size']['type'] == 'integer'
    # Runtime context injection parameters must never reach the model schema.
    assert '__request__' not in props and '__user__' not in props

    update_spec = get_builtin_tool_spec(builtin.update_automation)
    update_props = update_spec['parameters']['properties']
    assert 'expected_version' in update_props and 'version' in update_props
    assert '__request__' not in update_props and '__user__' not in update_props


@pytest.mark.asyncio
async def test_get_automation_is_registered_under_the_automation_category(db, monkeypatch):
    async def fake_get_many(*keys):
        return {key: True for key in keys}

    async def fake_subagent_models(*_args, **_kwargs):
        return []

    monkeypatch.setattr('open_webui.utils.tools.Config.get_many', staticmethod(fake_get_many))
    monkeypatch.setattr('open_webui.utils.tools.UserModel', lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr('open_webui.utils.subagents.get_subagent_models', fake_subagent_models)

    tools = await get_builtin_tools(
        SimpleNamespace(state=SimpleNamespace()),
        {'__user__': ADMIN},
        features={},
        model={},
    )

    assert 'get_automation' in tools
    tool = tools['get_automation']
    assert tool['type'] == 'builtin'
    assert tool['tool_id'] == 'builtin:get_automation'
    assert tool['spec']['name'] == 'get_automation'

    auto = await make_automation(ADMIN['id'], name='Registered automation')
    result = json.loads(await tool['callable'](automation_id=auto.id))
    assert result['status'] == 'success'
    assert result['id'] == auto.id
    assert result['version'] == automation_version(auto)
    assert result['rrule'] == RRULE_DAILY_9


@pytest.mark.asyncio
async def test_two_users_missing_and_forbidden_return_identical_safe_response(db):
    auto = await make_automation(
        ALICE_ID,
        name='Alice secret automation',
        prompt='Alice-only prompt with the secret word ALICE-PRIVATE-PROMPT',
        meta={'server_internal': 'do-not-leak', 'api_key': 'sk-alice-secret-123'},
    )

    # Bob tries Alice's id and a random nonexistent id.
    bob_forbidden = await call_get(BOB, automation_id=auto.id)
    bob_missing = await call_get(BOB, automation_id='does-not-exist-uid500')
    alice_missing = await call_get(ALICE, automation_id='does-not-exist-uid500')

    for response in (bob_forbidden, bob_missing, alice_missing):
        assert response['code'] == 'not_found'
        assert response['error'] == 'Automation not found or access denied'
        # No content, identity or internal metadata may ride along.
        serialized = json.dumps(response, ensure_ascii=False)
        assert 'ALICE-PRIVATE-PROMPT' not in serialized
        assert 'sk-alice-secret-123' not in serialized
        assert 'Alice secret automation' not in serialized
        assert auto.id not in serialized

    # The two failure shapes are indistinguishable to the caller.
    assert bob_forbidden == bob_missing

    # Bob cannot update Alice's automation either; the row is untouched.
    bob_update = await call_update(
        BOB, automation_id=auto.id, name='Bob hijack', prompt='BOB-HIJACK', expected_version='1'
    )
    assert bob_update['code'] == 'not_found'
    persisted = await Automations.get_by_id(auto.id)
    assert persisted.user_id == ALICE_ID
    assert persisted.name == 'Alice secret automation'
    assert persisted.data['prompt'].startswith('Alice-only prompt')


@pytest.mark.asyncio
async def test_long_prompt_chunks_reassemble_and_projection_hides_internals(db):
    long_prompt = build_long_prompt()
    assert len(long_prompt) > 20_000
    auto = await make_automation(
        ALICE_ID,
        name='Long report automation',
        prompt=long_prompt,
        terminal={'server_id': 'srv-prod-01', 'cwd': '/srv/reports'},
        meta={
            'internal_trace': 'trace-uid500-internal',
            'credentials': {'terminal_token': 'tok-super-secret-xyz'},
            'normal_extension': {'keep_me': 'not-a-credential'},
        },
    )

    # Small chunks make the segmentation explicit and exercise several pages.
    page_size = 500
    first = await call_get(ALICE, automation_id=auto.id, chunk=0, chunk_size=page_size)
    assert first['status'] == 'success'
    assert first['id'] == auto.id
    assert first['version'] == automation_version(auto)
    assert first['rrule'] == RRULE_DAILY_9  # original schedule rule is returned whole
    assert first['model_id'] == 'gpt-test-model'
    assert first['terminal'] == {'server_id': 'srv-prod-01', 'cwd': '/srv/reports'}
    assert first['target']['type'] == 'chat'
    assert first['target'].get('channel_id') is None

    chunks_meta = first['prompt_chunks']
    assert chunks_meta['chunk_size'] == page_size
    assert chunks_meta['prompt_length'] == len(long_prompt)
    assert chunks_meta['total_chunks'] == (len(long_prompt) + page_size - 1) // page_size
    assert chunks_meta['index'] == 0
    assert chunks_meta['has_more'] is True
    assert chunks_meta['next_chunk'] == 1
    assert len(first['prompt']) == page_size

    # Version is stable across repeated reads of the unchanged row.
    repeat = await call_get(ALICE, automation_id=auto.id, chunk=0, chunk_size=page_size)
    assert repeat['version'] == first['version']

    # Page through every chunk and reassemble exactly.
    reassembled_parts = [first['prompt']]
    index = chunks_meta['next_chunk']
    seen = {0}
    while index is not None:
        page = await call_get(ALICE, automation_id=auto.id, chunk=index, chunk_size=page_size)
        meta = page['prompt_chunks']
        assert meta['index'] == index
        seen.add(index)
        reassembled_parts.append(page['prompt'])
        index = meta['next_chunk'] if meta['has_more'] else None

    assert len(seen) == chunks_meta['total_chunks']
    reassembled = ''.join(reassembled_parts)
    assert reassembled == long_prompt
    assert reassembled.startswith(f'You are the nightly report automation ({LONG_PROMPT_MARKER})')
    assert reassembled.endswith('END-LONG-PROMPT-MARKER-uid500-TAIL')

    # Default chunk size returns the whole short-ish first window and sane metadata.
    default_page = await call_get(ALICE, automation_id=auto.id)
    assert default_page['prompt_chunks']['chunk_size'] == builtin.AUTOMATION_PROMPT_CHUNK_DEFAULT
    assert default_page['prompt_chunks']['total_chunks'] > 1
    assert len(default_page['prompt']) == builtin.AUTOMATION_PROMPT_CHUNK_DEFAULT

    # Out-of-range chunk is a structured error, not a crash or empty leak.
    overflow = await call_get(ALICE, automation_id=auto.id, chunk=9999, chunk_size=page_size)
    assert overflow['code'] == 'chunk_out_of_range'
    assert overflow['prompt_chunks']['total_chunks'] == chunks_meta['total_chunks']

    # Sensitive/internal fields never leave the tool in any response, including
    # error pages; the terminal reference is safe metadata on success pages.
    all_responses = [first, repeat, default_page, overflow]
    for response in all_responses:
        serialized = json.dumps(response, ensure_ascii=False)
        assert 'tok-super-secret-xyz' not in serialized
        assert 'trace-uid500-internal' not in serialized
        assert 'sk-alice' not in serialized
        assert 'meta' not in response  # server extension metadata is not projected
        assert 'user_id' not in response
    for response in (first, repeat, default_page):
        assert 'srv-prod-01' in json.dumps(response, ensure_ascii=False)


@pytest.mark.asyncio
async def test_concurrent_updates_version_conflict_and_retry(db):
    auto = await make_automation(ALICE_ID, name='Race automation', prompt='original prompt')
    initial = await call_get(ALICE, automation_id=auto.id)
    version_v1 = initial['version']
    assert version_v1 == str(auto.updated_at)

    # Two clients edit from the SAME read version concurrently: one wins, one
    # must lose with a structured version_conflict instead of last-write-wins.
    # gather preserves call order: results[0] is the A write, results[1] the B write.
    result_a, result_b = await asyncio.gather(
        call_update(
            ALICE,
            automation_id=auto.id,
            name='Race winner A',
            prompt='prompt A',
            expected_version=version_v1,
        ),
        call_update(
            ALICE,
            automation_id=auto.id,
            name='Race winner B',
            prompt='prompt B',
            version=version_v1,  # alias parameter must work identically
        ),
    )
    results = [result_a, result_b]

    successes = [r for r in results if r.get('status') == 'success']
    conflicts = [r for r in results if r.get('code') == 'version_conflict']
    assert len(successes) == 1, results
    assert len(conflicts) == 1, results

    winner = successes[0]
    loser_conflict = conflicts[0]
    version_v2 = winner['version']
    assert version_v2 != version_v1
    assert loser_conflict['current_version'] == version_v2
    assert 'get_automation again' in loser_conflict['error']

    # The persisted row is exactly the winning call's payload; the losing
    # write's name/prompt never overwrote it.
    if result_a.get('status') == 'success':
        expected_name, expected_prompt = 'Race winner A', 'prompt A'
        assert result_b['code'] == 'version_conflict'
    else:
        expected_name, expected_prompt = 'Race winner B', 'prompt B'
        assert result_a['code'] == 'version_conflict'
    assert winner['name'] == expected_name
    persisted = await Automations.get_by_id(auto.id)
    assert persisted.name == expected_name
    assert persisted.data['prompt'] == expected_prompt

    # Reading again yields the current version; a stale retry still conflicts.
    current = await call_get(ALICE, automation_id=auto.id)
    assert current['version'] == version_v2
    stale_retry = await call_update(ALICE, automation_id=auto.id, name='Stale retry', expected_version=version_v1)
    assert stale_retry['code'] == 'version_conflict'
    assert stale_retry['current_version'] == version_v2

    # Retry with the fresh version succeeds and returns yet another version.
    final_update = await call_update(
        ALICE,
        automation_id=auto.id,
        name='Final name',
        prompt='final prompt',
        expected_version=version_v2,
    )
    assert final_update['status'] == 'success'
    assert final_update['version'] != version_v2
    final_row = await Automations.get_by_id(auto.id)
    assert final_row.name == 'Final name'
    assert final_row.data['prompt'] == 'final prompt'

    # A malformed version token is rejected clearly.
    bad = await call_update(ALICE, automation_id=auto.id, name='Bad version', expected_version='not-a-version')
    assert bad['code'] == 'invalid_version'


@pytest.mark.asyncio
async def test_partial_update_preserves_schedule_terminal_and_meta(db):
    meta = {'internal_ext': {'x': 1}, 'owner_note': 'keep me server-side'}
    auto = await make_automation(
        ALICE_ID,
        name='Preserve me',
        prompt='Original full prompt that must survive',
        rrule=RRULE_DAILY_9,
        model_id='model-xyz',
        terminal={'server_id': 'srv-7', 'cwd': '/work'},
        meta=meta,
    )
    version_before = (await call_get(ALICE, automation_id=auto.id))['version']

    # Update only the name (no version, legacy/agent partial update path).
    updated = await call_update(ALICE, automation_id=auto.id, name='Renamed only')
    assert updated['status'] == 'success'
    assert updated['version'] != version_before
    assert updated['terminal'] == {'server_id': 'srv-7', 'cwd': '/work'}

    row = await Automations.get_by_id(auto.id)
    assert row.name == 'Renamed only'
    assert row.data['prompt'] == 'Original full prompt that must survive'
    assert row.data['rrule'] == RRULE_DAILY_9
    assert row.data['model_id'] == 'model-xyz'
    assert row.data['terminal'] == {'server_id': 'srv-7', 'cwd': '/work'}
    assert row.meta == meta  # extension/internal metadata carried over, not wiped

    # A version-guarded partial update that only changes the prompt keeps the rest.
    current = await call_get(ALICE, automation_id=auto.id)
    guarded = await call_update(
        ALICE,
        automation_id=auto.id,
        prompt='New prompt only',
        expected_version=current['version'],
    )
    assert guarded['status'] == 'success'
    row2 = await Automations.get_by_id(auto.id)
    assert row2.name == 'Renamed only'
    assert row2.data['prompt'] == 'New prompt only'
    assert row2.data['rrule'] == RRULE_DAILY_9
    assert row2.data['terminal'] == {'server_id': 'srv-7', 'cwd': '/work'}
    assert row2.meta == meta


@pytest.mark.asyncio
async def test_blank_and_bad_arguments_are_handled(db):
    blank = await call_get(ALICE, automation_id='   ')
    assert blank['code'] == 'invalid_automation_id'

    # Non-integer chunk arguments fall back to safe defaults instead of raising.
    auto = await make_automation(ALICE_ID, prompt='short')
    weird = await call_get(ALICE, automation_id=auto.id, chunk='abc', chunk_size='xyz')
    assert weird['status'] == 'success'
    assert weird['prompt_chunks']['index'] == 0
    assert weird['prompt_chunks']['chunk_size'] == builtin.AUTOMATION_PROMPT_CHUNK_DEFAULT

    # Oversized chunk_size is capped at the server maximum.
    capped = await call_get(ALICE, automation_id=auto.id, chunk_size=10**9)
    assert capped['prompt_chunks']['chunk_size'] == builtin.AUTOMATION_PROMPT_CHUNK_MAX

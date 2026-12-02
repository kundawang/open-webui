"""Verification for the built-in note page-tree tool ``manage_note_pages``.

The acceptance scenario from the task statement runs against the REAL Open
WebUI model/tool layers and a fresh SQLite database with two users and a
three-level page tree:

* creation returns stable page ids and the updated ordered structure;
* sibling reorder / tree moves apply and persist;
* cross-user writes, cycle moves, stale revisions and unconfirmed deletes
  are rejected;
* a concurrent edit loses with a structured conflict, and a retried /
  duplicate create with the same stable id never writes a duplicate page.

The socket broadcast helpers are stubbed; everything else (permission
checks, revision CAS, cycle guards, persistence) is the production code path.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace

import pytest
import pytest_asyncio
from open_webui.internal.db import Base, async_engine
from open_webui.models.access_grants import AccessGrant
from open_webui.models.notes import Note, NoteForm, NotePageOperation, Notes, NoteUpdateForm, PinnedNote
from open_webui.tools import builtin
from open_webui.utils.tools import get_builtin_tool_spec, get_builtin_tools

REQUEST = SimpleNamespace(state=SimpleNamespace())
ALICE = {'id': 'alice-uid434', 'role': 'user', 'name': 'Alice'}
BOB = {'id': 'bob-uid434', 'role': 'user', 'name': 'Bob'}
ADMIN = {'id': 'admin-uid434', 'role': 'admin'}
ALICE_ID = ALICE['id']
BOB_ID = BOB['id']

# Fixed stable page ids so assertions can follow the tree across calls.
SPEC = '11111111-1111-4111-8111-111111111111'  # Specs      (main -> Specs)
AUTH = '22222222-2222-4222-8222-222222222222'  # Auth design (Specs -> Auth)
API = '33333333-3333-4333-8333-333333333333'  # API design  (Specs -> API)
MEET = '44444444-4444-4444-8444-444444444444'  # Meeting notes (root sibling of main)
DELP = '55555555-5555-4555-8555-555555555555'  # Old section  (delete target)
DELC = '66666666-6666-4666-8666-666666666666'  # Old subsection (promoted)
DUP = '77777777-7777-4777-8777-777777777777'  # idempotent create target
STALE = '99999999-9999-4999-8999-999999999999'  # create after stale conflict
RACE_A = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa'
RACE_B = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb'
SECRET = 'cccccccc-cccc-4ccc-8ccc-cccccccccccc'
DUP_PARENT = 'dddddddd-dddd-4ddd-8ddd-dddddddddddd'
DUP_CHILD = 'eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee'
DUP_ROOT_COPY = 'f0f0f0f0-f0f0-4f0f-8f0f-f0f0f0f0f0f0'

PAGE_TABLES = [Note.__table__, PinnedNote.__table__, AccessGrant.__table__]
ACTION_ENUM = ['create', 'rename', 'duplicate', 'reorder', 'move', 'delete']


@pytest_asyncio.fixture
async def db():
    # Create the whole registered schema: the access-control path for a
    # non-owner resolves group memberships as well as access grants.
    async with async_engine.begin() as conn:
        await conn.run_sync(lambda sync_conn: Base.metadata.create_all(sync_conn, checkfirst=True))
    yield
    # Close pooled connections bound to this test's event loop.
    await async_engine.dispose()


@pytest.fixture
def quiet_broadcast(monkeypatch):
    async def _noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(builtin, '_emit_note_updated', _noop)
    monkeypatch.setattr(builtin, 'close_changed_note_documents', _noop)


async def call_tool(user: dict, **kwargs) -> dict:
    """Invoke the built-in tool exactly as the tool runtime does (context injected)."""
    raw = await builtin.manage_note_pages(__request__=REQUEST, __user__=user, **kwargs)
    return json.loads(raw)


async def make_note(owner_id: str, title: str = 'Project handbook'):
    form = NoteForm(title=title, data={'content': {'md': 'Intro'}}, access_grants=[])
    return await Notes.insert_new_note(owner_id, form)


def page_ids(note) -> list[str]:
    return [page['id'] for page in note.data['pages']]


def test_tool_spec_restricts_parameters_to_the_page_operation():
    spec = get_builtin_tool_spec(builtin.manage_note_pages)
    props = spec['parameters']['properties']

    assert spec['name'] == 'manage_note_pages'
    assert set(props) == {
        'note_id',
        'action',
        'revision',
        'page_id',
        'new_id',
        'parent_id',
        'before_id',
        'title',
        'order',
        'confirm',
    }
    assert spec['parameters']['required'] == ['note_id', 'action', 'revision']
    assert props['action']['enum'] == ACTION_ENUM
    assert props['confirm']['type'] == 'boolean'
    assert props['order']['items']['type'] == 'string'
    # Runtime context parameters must never be exposed to the model.
    assert '__request__' not in props and '__user__' not in props
    # The endpoint-mirroring alias is the same implementation.
    assert builtin.update_note_pages is builtin.manage_note_pages


@pytest.mark.asyncio
async def test_manage_note_pages_is_registered_as_a_builtin_tool(db, quiet_broadcast, monkeypatch):
    async def fake_get_many(*keys):
        return {key: True for key in keys}

    async def fake_subagent_models(*_args, **_kwargs):
        return []

    monkeypatch.setattr('open_webui.utils.tools.Config.get_many', staticmethod(fake_get_many))
    # The spec loop builds a UserModel for the delegate_task branch; keep the
    # minimal context dict used by this test out of pydantic validation.
    monkeypatch.setattr('open_webui.utils.tools.UserModel', lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr('open_webui.utils.subagents.get_subagent_models', fake_subagent_models)

    tools = await get_builtin_tools(
        SimpleNamespace(state=SimpleNamespace()),
        {'__user__': ADMIN},
        features={},
        model={},
        is_note_chat=True,
    )

    assert 'manage_note_pages' in tools
    tool = tools['manage_note_pages']
    assert tool['type'] == 'builtin'
    assert tool['tool_id'] == 'builtin:manage_note_pages'
    assert tool['spec']['parameters']['properties']['action']['enum'] == ACTION_ENUM

    # The wrapped callable has the request/user context pre-bound and executes the
    # real chain through the same adapter the chat runtime uses.
    note = await make_note(ADMIN['id'])
    result = json.loads(
        await tool['callable'](
            note_id=note.id,
            action='create',
            revision=0,
            new_id=SPEC,
            title='Registered page',
            parent_id='main',
        )
    )
    assert result['status'] == 'success'
    assert result['page_id'] == SPEC
    assert result['revision'] == 1
    assert [page['id'] for page in result['pages']] == ['main', SPEC]


@pytest.mark.asyncio
async def test_two_users_three_level_tree_create_reorder_reject_and_no_duplicate(db, quiet_broadcast):
    note = await make_note(ALICE_ID)
    nid = note.id
    assert note.data['pages_revision'] == 0
    assert page_ids(note) == ['main']

    # ---- Create the three-level tree: main -> Specs -> Auth/API -------------
    r = await call_tool(ALICE, note_id=nid, action='create', revision=0, new_id=SPEC, title='Specs', parent_id='main')
    assert r['status'] == 'success' and r['code'] == 'ok'
    assert r['page_id'] == SPEC and r['revision'] == 1
    assert [p['id'] for p in r['pages']] == ['main', SPEC]
    assert r['pages'][1]['parent_id'] == 'main'

    r = await call_tool(
        ALICE, note_id=nid, action='create', revision=1, new_id=AUTH, title='Auth design', parent_id=SPEC
    )
    assert r['revision'] == 2 and r['page_id'] == AUTH
    assert next(p for p in r['pages'] if p['id'] == AUTH)['parent_id'] == SPEC

    r = await call_tool(ALICE, note_id=nid, action='create', revision=2, new_id=API, title='API design', parent_id=SPEC)
    assert r['revision'] == 3

    r = await call_tool(
        ALICE, note_id=nid, action='create', revision=3, new_id=MEET, title='Meeting notes', parent_id=None
    )
    assert r['revision'] == 4
    # Canonical preorder: the default page stays root-first, each subtree is contiguous.
    assert [p['id'] for p in r['pages']] == ['main', SPEC, AUTH, API, MEET]

    persisted = await Notes.get_note_by_id(nid)
    assert persisted.data['pages_revision'] == 4
    assert page_ids(persisted) == ['main', SPEC, AUTH, API, MEET]
    # Stable IDs survive persistence and are returned unchanged.
    assert {p['id'] for p in persisted.data['pages']} == {'main', SPEC, AUTH, API, MEET}

    # ---- Rename keeps the stable id ----------------------------------------
    r = await call_tool(ALICE, note_id=nid, action='rename', revision=4, page_id=AUTH, title='Auth design v2')
    assert r['status'] == 'success' and r['revision'] == 5
    auth_page = next(p for p in r['pages'] if p['id'] == AUTH)
    assert auth_page['title'] == 'Auth design v2'
    assert next(p for p in r['pages'] if p['id'] == AUTH)['id'] == AUTH

    # ---- Reorder siblings through move + before_id (the editor's mechanism) -
    # Move API before AUTH inside Specs: sibling order flips.
    r = await call_tool(ALICE, note_id=nid, action='move', revision=5, page_id=API, parent_id=SPEC, before_id=AUTH)
    assert r['status'] == 'success' and r['revision'] == 6
    assert [p['id'] for p in r['pages']] == ['main', SPEC, API, AUTH, MEET]
    assert next(p for p in r['pages'] if p['id'] == API)['parent_id'] == SPEC
    assert next(p for p in r['pages'] if p['id'] == AUTH)['parent_id'] == SPEC

    # The explicit reorder action swaps the sibling order back.
    r = await call_tool(
        ALICE,
        note_id=nid,
        action='reorder',
        revision=6,
        order=['main', SPEC, AUTH, API, MEET],
    )
    assert r['status'] == 'success' and r['revision'] == 7
    assert [p['id'] for p in r['pages']] == ['main', SPEC, AUTH, API, MEET]

    # ---- Invalid reorder payloads are rejected without a write -------------
    for bad_order in (
        ['main', SPEC, AUTH, MEET],  # missing a page
        ['main', SPEC, AUTH, API, MEET, '00000000-0000-4000-8000-000000000000'],  # extra page
        [SPEC, 'main', AUTH, API, MEET],  # main not first
        ['main', SPEC, AUTH, AUTH, MEET],  # duplicate id
    ):
        bad = await call_tool(ALICE, note_id=nid, action='reorder', revision=7, order=bad_order)
        assert bad['code'] == 'invalid_order', bad
        assert 'pages' in bad  # current structure returned for recovery

    assert (await Notes.get_note_by_id(nid)).data['pages_revision'] == 7

    # ---- Cycle / protected-page rejections ----------------------------------
    cycle = await call_tool(ALICE, note_id=nid, action='move', revision=7, page_id=SPEC, parent_id=AUTH)
    assert cycle['code'] == 'cycle_detected', cycle
    cycle_self = await call_tool(ALICE, note_id=nid, action='move', revision=7, page_id=SPEC, parent_id=SPEC)
    assert cycle_self['code'] == 'cycle_detected', cycle_self
    main_move = await call_tool(ALICE, note_id=nid, action='move', revision=7, page_id='main', parent_id=MEET)
    assert main_move['code'] == 'default_page_protected', main_move
    rename_main_blocked = await call_tool(ALICE, note_id=nid, action='delete', revision=7, page_id='main', confirm=True)
    assert rename_main_blocked['code'] == 'default_page_protected'

    unchanged = await Notes.get_note_by_id(nid)
    assert unchanged.data['pages_revision'] == 7
    assert page_ids(unchanged) == ['main', SPEC, AUTH, API, MEET]

    # ---- Cross-user permission: Bob is rejected and sees no Alice titles ----
    alice_titles = ['Specs', 'Auth design', 'API design', 'Meeting notes']
    for kwargs in (
        dict(action='create', revision=7, new_id='aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa', title='X', parent_id=None),
        dict(action='move', revision=7, page_id=SPEC, parent_id=None),
        dict(action='delete', revision=7, page_id=SPEC),  # unconfirmed
        dict(action='delete', revision=7, page_id=SPEC, confirm=True),  # even confirmed
        dict(action='rename', revision=7, page_id=SPEC, title='Hijack'),
    ):
        denied = await call_tool(BOB, note_id=nid, **kwargs)
        assert denied['code'] == 'write_access_denied', (kwargs, denied)
        raw = json.dumps(denied, ensure_ascii=False)
        for title in alice_titles:
            assert title not in raw, f'Bob response leaked Alice title {title}: {raw}'
        assert SPEC not in raw and AUTH not in raw

    # Bob can manage his OWN note; Alice is then denied on it and learns nothing.
    bob_note = await make_note(BOB_ID, title='Bob private notes')
    bob_create = await call_tool(
        BOB,
        note_id=bob_note.id,
        action='create',
        revision=0,
        new_id=SECRET,
        title='Bob secret page',
        parent_id='main',
    )
    assert bob_create['status'] == 'success'
    alice_on_bob = await call_tool(
        ALICE, note_id=bob_note.id, action='delete', revision=1, page_id=SECRET, confirm=True
    )
    assert alice_on_bob['code'] == 'write_access_denied'
    assert 'Bob secret page' not in json.dumps(alice_on_bob, ensure_ascii=False)
    assert 'Bob private notes' not in json.dumps(alice_on_bob, ensure_ascii=False)

    # ---- One concurrent edit: the stale writer loses with a conflict -------
    # Another session (Alice) renames Auth through the real update chain at rev 7.
    concurrent_op = NotePageOperation(action='rename', page_id=AUTH, title='Auth design v2', revision=7)
    concurrently_updated = await Notes.update_note_by_id(nid, NoteUpdateForm(page_operation=concurrent_op))
    assert concurrently_updated.data['pages_revision'] == 8
    assert next(p for p in concurrently_updated.data['pages'] if p['id'] == AUTH)['title'] == 'Auth design v2'

    stale = await call_tool(
        ALICE, note_id=nid, action='create', revision=7, new_id=STALE, title='Stale race page', parent_id=None
    )
    assert stale['code'] == 'page_conflict', stale
    assert stale['current_revision'] == 8
    assert any(p['id'] == AUTH and p['title'] == 'Auth design v2' for p in stale['pages'])
    after_stale = await Notes.get_note_by_id(nid)
    assert after_stale.data['pages_revision'] == 8
    assert STALE not in page_ids(after_stale)  # stale write never landed

    # Recovery: re-read (the conflict payload carries the tree/revision) and retry.
    recovered = await call_tool(
        ALICE, note_id=nid, action='create', revision=8, new_id=STALE, title='Recovered page', parent_id=None
    )
    assert recovered['status'] == 'success' and recovered['revision'] == 9
    assert recovered['page_id'] == STALE

    # ---- Delete must pass the human-confirmation handshake ------------------
    r = await call_tool(
        ALICE, note_id=nid, action='create', revision=9, new_id=DELP, title='Old section', parent_id='main'
    )
    assert r['revision'] == 10
    r = await call_tool(
        ALICE, note_id=nid, action='create', revision=10, new_id=DELC, title='Old subsection', parent_id=DELP
    )
    assert r['revision'] == 11

    preview = await call_tool(ALICE, note_id=nid, action='delete', revision=11, page_id=DELP)
    assert preview['status'] == 'confirmation_required'
    assert preview['code'] == 'confirmation_required'
    assert preview['page_id'] == DELP and preview['page_title'] == 'Old section'
    assert preview['promoted_page_ids'] == [DELC]
    assert preview['revision'] == 11
    # The unconfirmed call performed no write.
    after_preview = await Notes.get_note_by_id(nid)
    assert after_preview.data['pages_revision'] == 11
    assert DELP in page_ids(after_preview) and DELC in page_ids(after_preview)

    deleted = await call_tool(ALICE, note_id=nid, action='delete', revision=11, page_id=DELP, confirm=True)
    assert deleted['status'] == 'success' and deleted['revision'] == 12
    assert DELP not in [p['id'] for p in deleted['pages']]
    child = next(p for p in deleted['pages'] if p['id'] == DELC)
    assert child['parent_id'] == 'main'  # direct subpage promoted one level

    # ---- No duplicate writes: same stable new_id retried is idempotent -----
    first_dup = await call_tool(
        ALICE, note_id=nid, action='create', revision=12, new_id=DUP, title='Duplicate page', parent_id=None
    )
    assert first_dup['status'] == 'success' and first_dup['revision'] == 13
    repeat_dup = await call_tool(
        ALICE, note_id=nid, action='create', revision=13, new_id=DUP, title='Duplicate page', parent_id=None
    )
    assert repeat_dup['status'] == 'success'
    assert repeat_dup['revision'] == 13  # idempotent replay does not advance the tree version
    dup_count = sum(1 for p in repeat_dup['pages'] if p['id'] == DUP)
    assert dup_count == 1

    final_note = await Notes.get_note_by_id(nid)
    assert final_note.data['pages_revision'] == 13
    final_ids = page_ids(final_note)
    assert final_ids.count(DUP) == 1
    assert DELP not in final_ids and DELC in final_ids and STALE in final_ids
    # Every tool-returned structure matches what is persisted with the same stable ids.
    assert [p['id'] for p in repeat_dup['pages']] == final_ids


@pytest.mark.asyncio
async def test_concurrent_same_revision_creates_have_one_winner(db, quiet_broadcast):
    note = await make_note(ALICE_ID, title='Race note')
    nid = note.id

    results = await asyncio.gather(
        call_tool(ALICE, note_id=nid, action='create', revision=0, new_id=RACE_A, title='Race A', parent_id=None),
        call_tool(ALICE, note_id=nid, action='create', revision=0, new_id=RACE_B, title='Race B', parent_id=None),
    )
    successes = [r for r in results if r.get('status') == 'success']
    conflicts = [r for r in results if r.get('code') == 'page_conflict']
    assert len(successes) == 1, results
    assert len(conflicts) == 1, results

    winner_id = successes[0]['page_id']
    loser_id = RACE_B if winner_id == RACE_A else RACE_A
    persisted = await Notes.get_note_by_id(nid)
    assert page_ids(persisted) == ['main', winner_id]
    assert persisted.data['pages_revision'] == 1

    # The loser retries with the fresh revision and lands exactly once.
    retry = await call_tool(
        ALICE,
        note_id=nid,
        action='create',
        revision=1,
        new_id=loser_id,
        title='Race loser',
        parent_id=None,
    )
    assert retry['status'] == 'success' and retry['revision'] == 2
    final = await Notes.get_note_by_id(nid)
    assert sorted(page_ids(final)) == sorted(['main', RACE_A, RACE_B])
    assert len(page_ids(final)) == 3
    # UUIDs used in the suite are well-formed (sanity for the restricted id path).
    for raw in (SPEC, AUTH, API, MEET, DELP, DELC, DUP, STALE, RACE_A, RACE_B, SECRET):
        uuid.UUID(raw)


@pytest.mark.asyncio
async def test_duplicate_copies_branch_and_view_exposes_tree_revision(db, quiet_broadcast):
    note = await make_note(ALICE_ID, title='Duplicate suite')
    nid = note.id

    r = await call_tool(
        ALICE,
        note_id=nid,
        action='create',
        revision=0,
        new_id=DUP_PARENT,
        title='Parent section',
        parent_id='main',
    )
    assert r['revision'] == 1
    r = await call_tool(
        ALICE,
        note_id=nid,
        action='create',
        revision=1,
        new_id=DUP_CHILD,
        title='Child section',
        parent_id=DUP_PARENT,
    )
    assert r['revision'] == 2

    # Duplicate the whole branch rooted at DUP_PARENT.
    r = await call_tool(ALICE, note_id=nid, action='duplicate', revision=2, page_id=DUP_PARENT, new_id=DUP_ROOT_COPY)
    assert r['status'] == 'success' and r['revision'] == 3
    assert r['page_id'] == DUP_ROOT_COPY
    by_id = {p['id']: p for p in r['pages']}
    assert DUP_PARENT in by_id and DUP_CHILD in by_id  # originals untouched
    assert DUP_ROOT_COPY in by_id
    assert by_id[DUP_ROOT_COPY]['title'] == 'Parent section (Copy)'
    copied_child_id = str(uuid.uuid5(uuid.UUID(DUP_ROOT_COPY), DUP_CHILD))
    assert copied_child_id in by_id
    assert by_id[copied_child_id]['parent_id'] == DUP_ROOT_COPY  # copied subtree re-rooted

    # view_note gives the model the tree directory AND the revision the next write needs.
    view_raw = await builtin.view_note(nid, __request__=REQUEST, __user__=ALICE)
    view = json.loads(view_raw)
    assert view['id'] == nid
    assert view['pages_revision'] == 3
    assert {p['id'] for p in view['pages']} == set(by_id)
    assert all('title' in p and 'parent_id' in p for p in view['pages'])

    # Missing/nonexistent note through the tool is a stable not_found payload.
    missing = await call_tool(
        ALICE, note_id='00000000-0000-4000-8000-000000000000', action='reorder', revision=0, order=['main']
    )
    assert missing['code'] == 'not_found'

#!/usr/bin/env python3
"""Headline acceptance scenario for branch-aware ``view_chat`` retrieval (uid507).

Reproduces the task's acceptance recipe against the REAL Open WebUI tool and
model layers on a fresh SQLite database:

  * Alice has one chat with TWO branches: after editing an old question a new
    branch was opened (current), while her earlier conclusion lives on the
    sibling branch;
  * Bob has a separate PRIVATE chat with his own markers;
  * the default ``view_chat`` still sees only the current branch; explicit
    branch inventory / keyword / branch-id reads locate the sibling source by
    stable message and branch identity;
  * every cross-user or wrong-chat probe fails closed and never leaks content;
  * regeneration and multi-model siblings plus a real message deletion leave
    the surviving sources locatable;
  * branch lists are bounded.

Usage: python view_chat_branch_acceptance.py [backend_dir]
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
_DEFAULT_BACKEND = _HERE.parents[1]
BACKEND_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else _DEFAULT_BACKEND
if not (BACKEND_DIR / 'open_webui').is_dir():
    BACKEND_DIR = Path('/home/lk/feedback-tblukifqeVmDOfPb/uid507/backend')
sys.path.insert(0, str(BACKEND_DIR))

WORK = Path(tempfile.mkdtemp(prefix='uid507-view-chat-scenario-'))
os.environ.setdefault('WEBUI_SECRET_KEY', 'uid507-scenario-secret')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')
os.environ.setdefault('DATA_DIR', str(WORK / 'data'))
os.environ.setdefault('DATABASE_URL', f'sqlite:///{WORK / "scenario.db"}')
os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
os.environ['no_proxy'] = '127.0.0.1,localhost,::1'
Path(os.environ['DATA_DIR']).mkdir(parents=True, exist_ok=True)

from open_webui.internal.db import Base, async_engine  # noqa: E402
from open_webui.models.chats import ChatForm, Chats  # noqa: E402
from open_webui.models.users import Users  # noqa: E402
from open_webui.tools import builtin  # noqa: E402
from open_webui.utils.chat_branches import build_branch_inventory  # noqa: E402

REQUEST = SimpleNamespace(state=SimpleNamespace())
ALICE = {'id': 'alice-uid507-scenario', 'role': 'user', 'name': 'Alice'}
BOB = {'id': 'bob-uid507-scenario', 'role': 'user', 'name': 'Bob'}
ALICE_ID, BOB_ID = ALICE['id'], BOB['id']

CID = 'scenario-alice-two-branches'
RICH_CID = 'scenario-alice-rich'
BOB_CID = 'scenario-bob-private'

MARK_OLD = 'OLD-SIBLING-CONCLUSION-UID507'
MARK_CURRENT = 'CURRENT-ACTIVE-CONCLUSION-UID507'
MARK_REGEN = 'REGENERATED-VARIANT-UID507'
MARK_MULTI = 'MULTIMODEL-VARIANT-UID507'
MARK_BOB_OLD = 'BOB-PRIVATE-OLD-SECRET-UID507'
MARK_BOB_CURRENT = 'BOB-PRIVATE-CURRENT-SECRET-UID507'

BASE_TS = 1_765_000_000
CHECKS = 0
FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = '') -> None:
    global CHECKS
    CHECKS += 1
    if condition:
        print(f'  PASS  {name}')
    else:
        FAILURES.append(f'{name} {detail}')
        print(f'  FAIL  {name} {detail}')


def history_for(
    owner_id: str, *, rich: bool = False, old_marker: str = MARK_OLD, current_marker: str = MARK_CURRENT
) -> dict:
    messages: dict[str, dict] = {}

    def add(mid, role, content, parent, *, offset, model=None, children=None):
        messages[mid] = {
            'id': mid,
            'role': role,
            'content': content,
            'parentId': parent,
            'childrenIds': list(children or []),
            'timestamp': BASE_TS + offset,
            'user_id': owner_id if role == 'user' else None,
            **({'model': model} if model else {}),
        }

    add('u-root', 'user', '共享背景：排查聊天分支检索。', None, offset=0, children=['a-root'])
    add(
        'a-root',
        'assistant',
        '共享前提：历史是稳定消息 id 构成的树。',
        'u-root',
        offset=10,
        model='model-main',
        children=['u-old', 'u-new'],
    )
    add('u-old', 'user', '旧问题：方案 A 还是 B？', 'a-root', offset=20, children=['a-old'])
    add('a-old', 'assistant', f'兄弟分支上的旧结论：选方案 A。{old_marker}', 'u-old', offset=30, model='model-main')
    add('u-new', 'user', '编辑旧问题后另开的新问题：方案 B 呢？', 'a-root', offset=40, children=['a-new'])
    add('a-new', 'assistant', f'当前分支结论：选方案 B。{current_marker}', 'u-new', offset=50, model='model-main')
    current = 'a-new'
    if rich:
        messages['u-new']['childrenIds'] = ['a-new', 'a-regen', 'a-multi']
        add('a-regen', 'assistant', f'重新生成的结论。{MARK_REGEN}', 'u-new', offset=60, model='model-main')
        add('a-multi', 'assistant', f'多模型分支结论（beta）。{MARK_MULTI}', 'u-new', offset=70, model='model-beta')
        current = 'a-regen'
    return {'currentId': current, 'messages': messages}


async def view(user: dict = ALICE, **kwargs) -> dict:
    return json.loads(await builtin.view_chat(__request__=REQUEST, __user__=user, **kwargs))


async def branches_tool(user: dict = ALICE, **kwargs) -> dict:
    return json.loads(await builtin.list_chat_branches(__request__=REQUEST, __user__=user, **kwargs))


async def seed(cid: str, owner: str, history: dict, title: str) -> None:
    await Chats.insert_new_chat(cid, owner, ChatForm(chat={'title': title, 'history': history}))


async def main() -> int:
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(lambda sync_conn: Base.metadata.create_all(sync_conn, checkfirst=True))
    await Users.insert_new_user(id=ALICE_ID, name='Alice', email='alice-uid507-scenario@example.test', role='user')
    await Users.insert_new_user(id=BOB_ID, name='Bob', email='bob-uid507-scenario@example.test', role='user')

    print('== Setup: two-branch chat for Alice + Bob private chat + rich tree ==')
    await seed(CID, ALICE_ID, history_for(ALICE_ID), 'Alice two branches')
    await seed(
        BOB_CID,
        BOB_ID,
        history_for(BOB_ID, old_marker=MARK_BOB_OLD, current_marker=MARK_BOB_CURRENT),
        "Bob's private chat",
    )
    await seed(RICH_CID, ALICE_ID, history_for(ALICE_ID, rich=True), 'Alice rich branches')

    print('== 1. Default view_chat keeps the current branch only ==')
    default = await view(chat_id=CID)
    default_blob = json.dumps(default, ensure_ascii=False)
    check(
        'default returns 4 current-branch messages',
        [m['role'] for m in default['messages']] == ['user', 'assistant', 'user', 'assistant'],
        str([m['role'] for m in default['messages']]),
    )
    check('default contains current conclusion', MARK_CURRENT in default_blob)
    check('default excludes sibling old conclusion', MARK_OLD not in default_blob)
    check('default projection keeps role/content only', all(set(m) == {'role', 'content'} for m in default['messages']))

    current_via_context = await view(__chat_id__=CID)
    check('omitting chat_id resolves injected current chat', current_via_context.get('id') == CID)
    check('context-default still excludes sibling', MARK_OLD not in json.dumps(current_via_context, ensure_ascii=False))

    print('== 2. Explicit branch inventory with stable identity ==')
    inv = await view(chat_id=CID, include_branches=True)
    check('inventory reports exactly two branches', inv.get('branch_count') == 2, str(inv.get('branch_count')))
    check('current head is a-new', inv.get('current_branch_id') == 'a-new')
    heads = [b['branch_id'] for b in inv['branches']]
    check('branches ordered current-first', heads == ['a-new', 'a-old'], str(heads))
    by_id = {b['branch_id']: b for b in inv['branches']}
    check('old branch identity is its stable head id a-old', by_id['a-old'].get('branch_id') == 'a-old')
    check(
        'both branches share fork point a-root',
        by_id['a-old']['branch_point_id'] == 'a-root' and by_id['a-new']['branch_point_id'] == 'a-root',
    )
    check('old branch flagged non-current', by_id['a-old']['is_current'] is False)
    check('current branch flagged current', by_id['a-new']['is_current'] is True)
    check('old branch preview carries its conclusion marker', MARK_OLD in by_id['a-old']['preview'])
    check(
        'inventory is bounded metadata present',
        inv['branch_limit'] == 10 and inv['returned_branch_count'] == 2 and inv['has_more'] is False,
    )
    listed = await branches_tool(chat_id=CID)
    check(
        'list_chat_branches tool agrees with view_chat inventory',
        {b['branch_id'] for b in listed['branches']} == {'a-new', 'a-old'},
    )

    print('== 3. Keyword retrieval then branch-id read recovers the sibling conclusion ==')
    searched = await view(chat_id=CID, include_branches=True, query=MARK_OLD)
    check(
        'keyword query matches exactly the sibling branch',
        searched.get('matching_branch_count') == 1 and searched['branches'][0]['branch_id'] == 'a-old',
        str(searched.get('matching_branch_count')),
    )
    sibling = await view(chat_id=CID, branch_id='a-old')
    sibling_blob = json.dumps(sibling, ensure_ascii=False)
    check(
        'branch read mode and identity',
        sibling.get('mode') == 'branch'
        and sibling['branch']['branch_id'] == 'a-old'
        and sibling['branch']['is_current'] is False,
    )
    check(
        'sibling path is the full root-to-old-head chain',
        [m['id'] for m in sibling['messages']] == ['u-root', 'a-root', 'u-old', 'a-old'],
    )
    check('sibling conclusion recovered', MARK_OLD in sibling_blob)
    check('current conclusion not mixed into sibling read', MARK_CURRENT not in sibling_blob)
    check(
        'each message carries stable id/parent/branch identity',
        all(m.get('id') and m.get('branch_id') == 'a-old' and 'parent_id' in m for m in sibling['messages']),
    )
    keyword_tool = await branches_tool(chat_id=CID, query='方案 A')
    check(
        'dedicated branch tool supports keyword filter', [b['branch_id'] for b in keyword_tool['branches']] == ['a-old']
    )
    anchored = await view(chat_id=CID, message_id='a-old')
    check(
        'message_id anchor locates the stable conclusion message',
        anchored['messages'][-1]['id'] == 'a-old' and MARK_OLD in json.dumps(anchored, ensure_ascii=False),
    )
    unknown = await view(chat_id=CID, branch_id='missing-uid507')
    check('unknown branch returns structured branch_not_found', unknown.get('code') == 'branch_not_found')

    print('== 4. Another user private chat: strict isolation ==')
    safe = {'error': 'Chat not found or access denied'}
    probes = [
        await view(user=ALICE, chat_id=BOB_CID),
        await view(user=ALICE, chat_id=BOB_CID, include_branches=True),
        await view(user=ALICE, chat_id=BOB_CID, branch_id='a-old'),
        await view(user=ALICE, chat_id=BOB_CID, message_id='a-old'),
        await branches_tool(user=ALICE, chat_id=BOB_CID),
        await view(user=ALICE, chat_id='random-id-uid507'),
    ]
    check(
        'all Alice probes into Bob chat/random id return identical safe error',
        all(p == safe for p in probes),
        json.dumps(probes, ensure_ascii=False)[:300],
    )
    leaked = json.dumps(probes, ensure_ascii=False)
    check('no Bob secret marker leaks', MARK_BOB_OLD not in leaked and MARK_BOB_CURRENT not in leaked)
    check('no Bob user id or chat title leaks', BOB_ID not in leaked and "Bob's private chat" not in leaked)
    bob_cross = await view(user=BOB, chat_id=CID, include_branches=True)
    check('Bob cannot read Alice chat either', bob_cross == safe)
    bob_own_search = await branches_tool(user=BOB, chat_id=BOB_CID, query=MARK_BOB_OLD)
    check(
        'Bob can search his own private sibling branch',
        bob_own_search.get('matching_branch_count') == 1 and bob_own_search['branches'][0]['branch_id'] == 'a-old',
    )
    bob_own_read = await view(user=BOB, chat_id=BOB_CID, branch_id='a-old')
    check('Bob can read his own private conclusion', MARK_BOB_OLD in json.dumps(bob_own_read, ensure_ascii=False))

    print('== 5. Regeneration + multi-model branches remain locatable ==')
    rich_inv = await view(chat_id=RICH_CID, include_branches=True, count=50)
    check(
        'rich tree enumerates four branch heads', rich_inv.get('branch_count') == 4, str(rich_inv.get('branch_count'))
    )
    rich_heads = {b['branch_id']: b for b in rich_inv['branches']}
    check(
        'all variant heads present (edit/regen/multi-model)',
        {'a-old', 'a-new', 'a-regen', 'a-multi'} <= set(rich_heads),
    )
    check('multi-model branch carries its model identity', rich_heads['a-multi'].get('model') == 'model-beta')
    for marker, head in (
        (MARK_OLD, 'a-old'),
        (MARK_CURRENT, 'a-new'),
        (MARK_REGEN, 'a-regen'),
        (MARK_MULTI, 'a-multi'),
    ):
        found = await view(chat_id=RICH_CID, include_branches=True, query=marker)
        check(f'marker {marker[:24]}… resolves to {head}', [b['branch_id'] for b in found['branches']] == [head])

    print('== 6. After real deletion, surviving sources still resolve ==')
    deleted = await Chats.delete_message_from_chat_by_id_and_message_id(RICH_CID, 'a-new')
    check('server deletion rewrites the graph', deleted is not None)
    after = await view(chat_id=RICH_CID, include_branches=True, count=50)
    surviving = {b['branch_id'] for b in after['branches']}
    check('deleted head disappears from inventory', 'a-new' not in surviving)
    check('old/regen/multi branches survive', {'a-old', 'a-regen', 'a-multi'} <= surviving, str(surviving))
    old_after = await view(chat_id=RICH_CID, include_branches=True, query=MARK_OLD)
    check(
        'old sibling conclusion still locatable after unrelated deletion',
        [b['branch_id'] for b in old_after['branches']] == ['a-old'],
    )
    old_read_after = await view(chat_id=RICH_CID, branch_id='a-old')
    check('old sibling conclusion still readable', MARK_OLD in json.dumps(old_read_after, ensure_ascii=False))
    current_after = await view(chat_id=RICH_CID)
    current_blob_after = json.dumps(current_after, ensure_ascii=False)
    check(
        'default current branch repaired to a surviving head',
        MARK_MULTI in current_blob_after or MARK_REGEN in current_blob_after,
    )
    check('deleted v1 content no longer served', MARK_CURRENT not in current_blob_after)

    print('== 7. Bounds and malformed-graph resilience ==')
    sibling_msgs = {'r': {'id': 'r', 'role': 'user', 'content': 'p', 'parentId': None, 'childrenIds': []}}
    for i in range(12):
        sibling_msgs[f'v{i}'] = {
            'id': f'v{i}',
            'role': 'assistant',
            'content': f'v{i}',
            'parentId': 'r',
            'childrenIds': [],
        }
        sibling_msgs['r']['childrenIds'].append(f'v{i}')
    bounded = build_branch_inventory({'currentId': 'v11', 'messages': sibling_msgs})
    check(
        'inventory defaults to 10 of 12 with has_more',
        bounded['returned_branch_count'] == 10 and bounded['has_more'] is True and bounded['branch_count'] == 12,
    )
    clamped = build_branch_inventory({'currentId': 'v11', 'messages': sibling_msgs}, count=99999)
    check('count hard-clamped to 50', clamped['branch_limit'] == 50)
    damaged = {
        'currentId': 'b',
        'messages': {
            'a': {'id': 'a', 'role': 'user', 'content': 'q', 'parentId': 'ghost', 'childrenIds': ['b', 'gone']},
            'b': {'id': 'b', 'role': 'assistant', 'content': MARK_OLD, 'parentId': 'a', 'childrenIds': []},
            'c': {'id': 'c', 'role': 'assistant', 'content': 'orphan', 'parentId': 'missing'},
            'junk': 'not-a-node',
        },
    }
    damaged_inv = build_branch_inventory(damaged)
    check(
        'dangling/stale/garbage history enumerated safely',
        {b['branch_id'] for b in damaged_inv['branches']} == {'b', 'c'},
    )

    await async_engine.dispose()

    print()
    if FAILURES:
        print(f'SCENARIO FAILED: {CHECKS - len(FAILURES)}/{CHECKS} checks passed')
        for failure in FAILURES:
            print(f'  - {failure}')
        return 1
    print(f'SCENARIO OK: {CHECKS}/{CHECKS} checks passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))

"""Verification for branch-aware retrieval in the built-in ``view_chat`` tool.

The task scenario runs against the REAL Open WebUI tool + model layers on a
fresh SQLite database with two users:

* Alice owns one chat whose message tree has TWO branches -- the current
  branch (after editing an old question) and a sibling branch holding her
  earlier conclusion;
* Bob owns a separate private chat with a secret marker;

and the suite additionally covers regeneration / multi-model siblings and
post-deletion graph repair, plus bounded inventory counts and tool
registration/spec shape.

Acceptance invariants:

* the default ``view_chat`` call still returns ONLY the current branch with
  the historical ``{role, content}`` message shape;
* explicit branch retrieval returns stable message ids and branch identities
  and can locate the sibling conclusion by branch id or keyword;
* Bob (and any random id) gets the identical safe "not found/access denied"
  response for Alice's chat, and Alice cannot read Bob's private chat;
* deleted / regenerated / multi-model branches stay enumerable and locatable
  through the surviving parent graph.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import pytest_asyncio
from open_webui.internal.db import Base, async_engine
from open_webui.models.chats import ChatForm, Chats
from open_webui.models.users import Users
from open_webui.tools import builtin
from open_webui.utils.chat_branches import (
    BRANCH_PATH_MAX_MESSAGES,
    bound_branch_messages,
    build_branch_inventory,
)
from open_webui.utils.tools import get_builtin_tool_spec, get_builtin_tools

REQUEST = SimpleNamespace(state=SimpleNamespace())
ALICE = {'id': 'alice-uid507', 'role': 'user', 'name': 'Alice'}
BOB = {'id': 'bob-uid507', 'role': 'user', 'name': 'Bob'}
ALICE_ID = ALICE['id']
BOB_ID = BOB['id']

CID = 'chat-alice-two-branches-uid507'
RICH_CID = 'chat-alice-rich-branches-uid507'
BOB_CID = 'chat-bob-private-uid507'

MARK_OLD = 'OLD-SIBLING-CONCLUSION-UID507'
MARK_CURRENT = 'CURRENT-ACTIVE-CONCLUSION-UID507'
MARK_REGEN = 'REGENERATED-VARIANT-UID507'
MARK_MULTI = 'MULTIMODEL-VARIANT-UID507'
MARK_BOB_OLD = 'BOB-PRIVATE-OLD-SECRET-UID507'
MARK_BOB_CURRENT = 'BOB-PRIVATE-CURRENT-SECRET-UID507'

BASE_TS = 1_765_000_000


def build_branch_history(
    owner_id: str = ALICE_ID,
    *,
    rich_variants: bool = False,
    old_marker: str = MARK_OLD,
    current_marker: str = MARK_CURRENT,
) -> dict:
    """Construct the exact two-branch tree produced by edit-old-question.

    Shared trunk u-root -> a-root; editing u-old creates the sibling user node
    u-new under the same parent a-root; each side has its assistant conclusion.
    ``rich_variants`` adds a regenerated answer and a second-model answer under
    u-new (regenerate / multi-model branches).
    """
    messages: dict[str, dict] = {}

    def add(
        message_id: str,
        role: str,
        content: str,
        parent_id: str | None,
        *,
        offset: int,
        model: str | None = None,
        children: list[str] | None = None,
    ) -> dict:
        message = {
            'id': message_id,
            'role': role,
            'content': content,
            'parentId': parent_id,
            'childrenIds': list(children or []),
            'timestamp': BASE_TS + offset,
            'user_id': owner_id if role == 'user' else None,
        }
        if model:
            message['model'] = model
        messages[message_id] = message
        return message

    add('u-root', 'user', '共享的背景问题：我们在排查聊天分支检索。', None, offset=0, children=['a-root'])
    add(
        'a-root',
        'assistant',
        '共享前提：历史是一棵以稳定消息 id 为节点的树。',
        'u-root',
        offset=10,
        model='model-main',
        children=['u-old', 'u-new'],
    )
    add('u-old', 'user', '旧问题：方案 A 和方案 B 应该怎么选？', 'a-root', offset=20, children=['a-old'])
    add('a-old', 'assistant', f'旧分支上讨论出的结论：优先方案 A。{old_marker}', 'u-old', offset=30, model='model-main')
    add('u-new', 'user', '编辑旧问题后重提：那方案 B 的代价呢？', 'a-root', offset=40, children=['a-new'])
    add('a-new', 'assistant', f'当前分支的结论：选择方案 B。{current_marker}', 'u-new', offset=50, model='model-main')

    current_id = 'a-new'
    if rich_variants:
        messages['u-new']['childrenIds'] = ['a-new', 'a-regen', 'a-multi']
        add(
            'a-regen',
            'assistant',
            f'重新生成的回答：方案 B 更稳妥。{MARK_REGEN}',
            'u-new',
            offset=60,
            model='model-main',
        )
        add(
            'a-multi',
            'assistant',
            f'多模型（beta）分支回答：beta 模型也推荐 B。{MARK_MULTI}',
            'u-new',
            offset=70,
            model='model-beta',
        )
        current_id = 'a-regen'

    return {'currentId': current_id, 'messages': messages}


@pytest_asyncio.fixture
async def db():
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(lambda sync_conn: Base.metadata.create_all(sync_conn, checkfirst=True))
    await Users.insert_new_user(id=ALICE_ID, name='Alice', email='alice-uid507@example.test', role='user')
    await Users.insert_new_user(id=BOB_ID, name='Bob', email='bob-uid507@example.test', role='user')
    yield
    await async_engine.dispose()


async def seed_chat(chat_id: str, owner_id: str, history: dict, title: str = 'Branch acceptance chat'):
    return await Chats.insert_new_chat(
        chat_id,
        owner_id,
        ChatForm(chat={'title': title, 'history': history}),
    )


async def call_view(user: dict = ALICE, **kwargs) -> dict:
    raw = await builtin.view_chat(__request__=REQUEST, __user__=user, **kwargs)
    return json.loads(raw)


async def call_branches(user: dict = ALICE, **kwargs) -> dict:
    raw = await builtin.list_chat_branches(__request__=REQUEST, __user__=user, **kwargs)
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Tool contract / registration
# ---------------------------------------------------------------------------


def test_view_chat_spec_adds_explicit_branch_parameters_and_hides_context():
    spec = get_builtin_tool_spec(builtin.view_chat)
    assert spec['name'] == 'view_chat'
    properties = spec['parameters']['properties']
    for name in ('chat_id', 'branch_id', 'message_id', 'include_branches', 'query', 'count', 'limit'):
        assert name in properties, f'view_chat spec missing {name}'
    # Context injection parameters never reach the model-facing schema.
    for hidden in ('__request__', '__user__', '__chat_id__'):
        assert hidden not in properties
    # chat_id is now optional so the tool can inspect the injected current chat.
    assert 'chat_id' not in spec['parameters'].get('required', [])

    branch_spec = get_builtin_tool_spec(builtin.list_chat_branches)
    assert branch_spec['name'] == 'list_chat_branches'
    branch_props = branch_spec['parameters']['properties']
    assert {'chat_id', 'query', 'count'} <= set(branch_props)
    assert '__user__' not in branch_props and '__chat_id__' not in branch_props


@pytest.mark.asyncio
async def test_both_branch_tools_registered_and_wrapped_callable_works(db, monkeypatch):
    async def fake_get_many(*_keys):
        return {}

    async def fake_subagent_models(*_args, **_kwargs):
        return []

    monkeypatch.setattr('open_webui.utils.tools.Config.get_many', staticmethod(fake_get_many))
    monkeypatch.setattr('open_webui.utils.tools.UserModel', lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr('open_webui.utils.subagents.get_subagent_models', fake_subagent_models)

    await seed_chat(CID, ALICE_ID, build_branch_history())

    tools = await get_builtin_tools(
        SimpleNamespace(state=SimpleNamespace()),
        {'__user__': ALICE, '__chat_id__': CID},
        features={},
        model={},
    )
    assert 'view_chat' in tools and 'list_chat_branches' in tools
    assert tools['list_chat_branches']['tool_id'] == 'builtin:list_chat_branches'
    assert tools['view_chat']['tool_id'] == 'builtin:view_chat'

    # The registered wrapper has the runtime context frozen and still accepts
    # model arguments; omitting chat_id resolves to the injected current chat.
    inventory = json.loads(await tools['list_chat_branches']['callable']())
    assert inventory['id'] == CID
    assert inventory['branch_count'] == 2

    current_only = json.loads(await tools['view_chat']['callable']())
    assert MARK_CURRENT in json.dumps(current_only, ensure_ascii=False)
    assert MARK_OLD not in json.dumps(current_only, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Default behavior: current branch only, legacy shape untouched
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_default_view_chat_returns_only_current_branch_with_legacy_shape(db):
    await seed_chat(CID, ALICE_ID, build_branch_history())

    result = await call_view(chat_id=CID)

    assert result['id'] == CID
    assert [message['role'] for message in result['messages']] == ['user', 'assistant', 'user', 'assistant']
    # The default projection keeps exactly the historical two keys.
    assert all(set(message.keys()) == {'role', 'content'} for message in result['messages'])

    serialized = json.dumps(result, ensure_ascii=False)
    assert MARK_CURRENT in serialized
    assert MARK_OLD not in serialized


@pytest.mark.asyncio
async def test_view_chat_without_chat_id_uses_injected_current_chat(db):
    await seed_chat(CID, ALICE_ID, build_branch_history())

    result = await call_view(chat_id=None, __chat_id__=CID)
    assert result['id'] == CID
    assert MARK_CURRENT in json.dumps(result, ensure_ascii=False)
    assert MARK_OLD not in json.dumps(result, ensure_ascii=False)

    inventory = await call_branches(chat_id=None, __chat_id__=CID)
    assert inventory['id'] == CID
    assert inventory['branch_count'] == 2


# ---------------------------------------------------------------------------
# Explicit branch retrieval: inventory, stable identity, keyword, path read
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_branch_inventory_returns_stable_identity_bounded_ordered(db):
    await seed_chat(CID, ALICE_ID, build_branch_history())

    inventory = await call_view(chat_id=CID, include_branches=True, count=10)

    assert inventory['id'] == CID
    assert inventory['branch_count'] == 2
    assert inventory['returned_branch_count'] == 2
    assert inventory['branch_limit'] == 10
    assert inventory['has_more'] is False
    assert inventory['current_branch_id'] == 'a-new'
    assert inventory['current_id'] == 'a-new'

    branches = inventory['branches']
    assert [branch['branch_id'] for branch in branches] == ['a-new', 'a-old']  # current first
    by_id = {branch['branch_id']: branch for branch in branches}

    current = by_id['a-new']
    old = by_id['a-old']
    assert current['is_current'] is True and old['is_current'] is False
    assert current['branch_point_id'] == 'a-root'
    assert old['branch_point_id'] == 'a-root'
    assert old['head_message_id'] == 'a-old'
    assert old['root_message_id'] == 'u-root'
    assert old['last_message_id'] == 'a-old'
    assert old['model'] == 'model-main'
    assert old['message_count'] == 4
    assert MARK_OLD in old['preview']
    assert MARK_CURRENT in current['preview']

    # The standalone list tool returns the same contract.
    listed = await call_branches(chat_id=CID)
    assert listed['branch_count'] == 2
    assert {b['branch_id'] for b in listed['branches']} == {'a-new', 'a-old'}


@pytest.mark.asyncio
async def test_query_locates_sibling_branch_and_branch_id_reads_its_conclusion(db):
    await seed_chat(CID, ALICE_ID, build_branch_history())

    searched = await call_view(chat_id=CID, include_branches=True, query=MARK_OLD)
    assert searched['matching_branch_count'] == 1
    assert searched['returned_branch_count'] == 1
    assert searched['branches'][0]['branch_id'] == 'a-old'
    assert searched['query'] == MARK_OLD

    # The model follows the stable branch id back to the full sibling path.
    branch = await call_view(chat_id=CID, branch_id='a-old')
    assert branch['mode'] == 'branch'
    assert branch['branch']['branch_id'] == 'a-old'
    assert branch['branch']['head_message_id'] == 'a-old'
    assert branch['branch']['branch_point_id'] == 'a-root'
    assert branch['branch']['selector_kind'] == 'branch_id'
    assert branch['branch']['is_current'] is False

    message_ids = [message['id'] for message in branch['messages']]
    assert message_ids == ['u-root', 'a-root', 'u-old', 'a-old']

    serialized = json.dumps(branch, ensure_ascii=False)
    assert MARK_OLD in serialized
    assert MARK_CURRENT not in serialized

    # Every projected message carries stable message + branch identity.
    for message in branch['messages']:
        assert message['id'] in {'u-root', 'a-root', 'u-old', 'a-old'}
        assert message['branch_id'] == 'a-old'
        assert message['parent_id'] is not None or message['id'] == 'u-root'
        assert message['role'] in {'user', 'assistant'}

    # A keyword search through the dedicated list tool works too.
    listed = await call_branches(chat_id=CID, query='方案 A')
    assert [b['branch_id'] for b in listed['branches']] == ['a-old']


@pytest.mark.asyncio
async def test_message_id_anchors_exact_ancestor_path(db):
    await seed_chat(CID, ALICE_ID, build_branch_history())

    conclusion = await call_view(chat_id=CID, message_id='a-old')
    assert [m['id'] for m in conclusion['messages']][-1] == 'a-old'
    assert MARK_OLD in json.dumps(conclusion, ensure_ascii=False)
    assert conclusion['branch']['selector_kind'] == 'message_id'

    # Anchoring at the old user question returns the path up to that message,
    # not the descendant answer (use branch_id for the full branch).
    question = await call_view(chat_id=CID, message_id='u-old')
    assert [m['id'] for m in question['messages']] == ['u-root', 'a-root', 'u-old']
    assert MARK_OLD not in json.dumps(question, ensure_ascii=False)

    missing = await call_view(chat_id=CID, branch_id='no-such-message-uid507')
    assert missing['code'] == 'branch_not_found'
    assert 'not found' in missing['error']


# ---------------------------------------------------------------------------
# Multi-user isolation: two branches + another user's private chat
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_other_users_private_chat_is_never_readable(db):
    await seed_chat(
        BOB_CID,
        BOB_ID,
        build_branch_history(owner_id=BOB_ID, old_marker=MARK_BOB_OLD, current_marker=MARK_BOB_CURRENT),
        title="Bob's private chat",
    )
    await seed_chat(CID, ALICE_ID, build_branch_history())

    probes = [
        await call_view(user=ALICE, chat_id=BOB_CID),
        await call_view(user=ALICE, chat_id=BOB_CID, include_branches=True),
        await call_view(user=ALICE, chat_id=BOB_CID, branch_id='a-old'),
        await call_view(user=ALICE, chat_id=BOB_CID, message_id='a-old'),
        await call_branches(user=ALICE, chat_id=BOB_CID),
        await call_view(user=ALICE, chat_id='random-nonexistent-uid507'),
    ]

    # Authorization happens before any graph traversal, so every branch-aware
    # probe fails closed with the identical missing/forbidden response.
    safe_error = {'error': 'Chat not found or access denied'}
    for probe in probes:
        assert probe == safe_error

    leaked = json.dumps(probes, ensure_ascii=False)
    assert MARK_BOB_OLD not in leaked
    assert MARK_BOB_CURRENT not in leaked
    assert BOB_ID not in leaked
    assert "Bob's private chat" not in leaked
    assert 'u-root' not in leaked  # no message identity from Bob's tree

    # Symmetric: Bob cannot read Alice's branched chat.
    bob_probe = await call_view(user=BOB, chat_id=CID, include_branches=True)
    assert bob_probe == safe_error
    assert MARK_OLD not in json.dumps(bob_probe, ensure_ascii=False)

    # The owner (Bob) can still locate and read his own private branches.
    bob_own = await call_branches(user=BOB, chat_id=BOB_CID, query=MARK_BOB_OLD)
    assert bob_own['matching_branch_count'] == 1
    assert bob_own['branches'][0]['branch_id'] == 'a-old'
    bob_branch = await call_view(user=BOB, chat_id=BOB_CID, branch_id='a-old')
    assert MARK_BOB_OLD in json.dumps(bob_branch, ensure_ascii=False)
    assert MARK_BOB_CURRENT not in json.dumps(bob_branch, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Deletion / regeneration / multi-model robustness
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_regeneration_and_multimodel_branches_all_remain_locatable(db):
    history = build_branch_history(rich_variants=True)
    await seed_chat(RICH_CID, ALICE_ID, history, title='Rich branches uid507')

    inventory = await call_view(chat_id=RICH_CID, include_branches=True, count=50)
    assert inventory['branch_count'] == 4
    heads = {b['branch_id']: b for b in inventory['branches']}
    assert {'a-old', 'a-new', 'a-regen', 'a-multi'} <= set(heads)
    assert inventory['current_branch_id'] == 'a-regen'
    assert heads['a-multi']['model'] == 'model-beta'

    for marker, head in (
        (MARK_OLD, 'a-old'),
        (MARK_CURRENT, 'a-new'),
        (MARK_REGEN, 'a-regen'),
        (MARK_MULTI, 'a-multi'),
    ):
        searched = await call_view(chat_id=RICH_CID, include_branches=True, query=marker)
        assert [b['branch_id'] for b in searched['branches']] == [head], marker
        read = await call_view(chat_id=RICH_CID, branch_id=head)
        assert marker in json.dumps(read, ensure_ascii=False), marker


@pytest.mark.asyncio
async def test_after_message_deletion_surviving_branches_still_resolve(db):
    history = build_branch_history(rich_variants=True)
    await seed_chat(RICH_CID, ALICE_ID, history, title='Rich branches uid507')

    # Delete one regenerated-variant head through the REAL server graph rewrite
    # and normalized chat_message rows (same path as the UI delete endpoint).
    deleted_chat = await Chats.delete_message_from_chat_by_id_and_message_id(RICH_CID, 'a-new')
    assert deleted_chat is not None

    inventory = await call_view(chat_id=RICH_CID, include_branches=True, count=50)
    surviving_heads = {b['branch_id'] for b in inventory['branches']}
    assert 'a-new' not in surviving_heads
    assert {'a-old', 'a-regen', 'a-multi'} <= surviving_heads

    serialized_inv = json.dumps(inventory, ensure_ascii=False)
    assert MARK_CURRENT not in serialized_inv  # deleted content is gone with its node
    # The old sibling conclusion and the other variants are still locatable.
    old_search = await call_view(chat_id=RICH_CID, include_branches=True, query=MARK_OLD)
    assert [b['branch_id'] for b in old_search['branches']] == ['a-old']
    old_read = await call_view(chat_id=RICH_CID, branch_id='a-old')
    assert MARK_OLD in json.dumps(old_read, ensure_ascii=False)

    # currentId was repaired to the newest surviving child branch.
    current = await call_view(chat_id=RICH_CID)
    assert MARK_MULTI in json.dumps(current, ensure_ascii=False) or MARK_REGEN in json.dumps(
        current, ensure_ascii=False
    )
    assert MARK_CURRENT not in json.dumps(current, ensure_ascii=False)


def test_graph_traversal_survives_dangling_stale_and_cyclic_history():
    # Cycle must terminate and not raise; a cycle-only graph has no root paths.
    cyclic = {
        'currentId': 'x1',
        'messages': {
            'x1': {'id': 'x1', 'role': 'user', 'content': 'c1', 'parentId': 'x2', 'childrenIds': ['x2']},
            'x2': {'id': 'x2', 'role': 'assistant', 'content': 'c2', 'parentId': 'x1', 'childrenIds': ['x1']},
        },
    }
    cyclic_inventory = build_branch_inventory(cyclic)
    assert cyclic_inventory['branch_count'] == 0

    # Dangling parent links and stale childrenIds referencing deleted nodes.
    damaged = {
        'currentId': 'b',
        'messages': {
            'a': {
                'id': 'a',
                'role': 'user',
                'content': 'root question',
                'parentId': 'ghost-parent',
                'childrenIds': ['b', 'deleted-child'],
            },
            'b': {
                'id': 'b',
                'role': 'assistant',
                'content': f'surviving conclusion {MARK_OLD}',
                'parentId': 'a',
                'childrenIds': [],
            },
            'c': {'id': 'c', 'role': 'assistant', 'content': 'orphan branch', 'parentId': 'deleted-node'},
            'not-a-dict': 'garbage',
        },
    }
    inventory = build_branch_inventory(damaged)
    heads = {b['branch_id']: b for b in inventory['branches']}
    assert set(heads) == {'b', 'c'}
    assert MARK_OLD in heads['b']['preview']


def test_branch_count_is_bounded_and_coerced():
    messages = {}
    root = {'id': 'r', 'role': 'user', 'content': 'prompt', 'parentId': None, 'childrenIds': []}
    messages['r'] = root
    for index in range(12):
        leaf_id = f'v{index}'
        messages[leaf_id] = {
            'id': leaf_id,
            'role': 'assistant',
            'content': f'variant {index}',
            'parentId': 'r',
            'childrenIds': [],
            'model': f'm{index}',
        }
        root['childrenIds'].append(leaf_id)
    history = {'currentId': 'v11', 'messages': messages}

    default = build_branch_inventory(history)
    assert default['branch_count'] == 12
    assert default['returned_branch_count'] == 10
    assert default['has_more'] is True
    assert len(default['branches']) == 10

    small = build_branch_inventory(history, count='3')
    assert small['branch_limit'] == 3 and small['returned_branch_count'] == 3

    clamped = build_branch_inventory(history, count=999_999)
    assert clamped['branch_limit'] == 50 and clamped['returned_branch_count'] == 12 and clamped['has_more'] is False

    zero = build_branch_inventory(history, count=0)
    assert zero['branch_limit'] == 10


def test_branch_path_messages_are_message_capped():
    messages = [
        {'id': f'm{i}', 'role': 'assistant' if i % 2 else 'user', 'content': f'message {i}'}
        for i in range(BRANCH_PATH_MAX_MESSAGES + 50)
    ]
    bounded, descriptor = bound_branch_messages(messages)
    assert len(bounded) == BRANCH_PATH_MAX_MESSAGES
    assert descriptor['truncated'] is True
    assert descriptor['total_messages'] == BRANCH_PATH_MAX_MESSAGES + 50
    assert descriptor['returned_messages'] == BRANCH_PATH_MAX_MESSAGES
    # Newest messages are retained (the head conclusion).
    assert bounded[-1]['id'] == f'm{BRANCH_PATH_MAX_MESSAGES + 49}'

    chars_bounded, char_descriptor = bound_branch_messages(
        [{'id': 'a', 'role': 'assistant', 'content': 'x' * 10_000}], max_chars=100, max_messages=100
    )
    assert len(chars_bounded[0]['content']) == 100
    assert char_descriptor['truncated'] is True

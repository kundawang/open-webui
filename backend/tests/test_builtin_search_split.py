"""Tests for the split between the user-mention search tool and the
chat-history search tools.

Covers:
- get_builtin_tools exposes search_users and search_chats/view_chat under
  independent builtinTools categories ('users' vs 'chats').
- Legacy model configs that only set 'chats' do not silently gain (or lose)
  user search after the split.
- search_users returns only the minimal fields needed to mention someone.
- search_chats/view_chat stay scoped to the requesting user's own chats.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from open_webui.models.config import Config
from open_webui.tools import builtin
from open_webui.utils import tools as tools_utils

ADMIN_USER = {'id': 'admin-1', 'role': 'admin', 'name': 'Admin', 'email': 'admin@example.com'}
REGULAR_USER = {'id': 'user-1', 'role': 'user', 'name': 'Alice', 'email': 'alice@example.com'}
OTHER_USER = {'id': 'user-2', 'role': 'user', 'name': 'Bob', 'email': 'bob@example.com'}


def make_request():
    return SimpleNamespace(state=SimpleNamespace(internal=False, subagent=False))


def make_model(builtin_tools):
    return {
        'id': 'test-model',
        'info': {'meta': {'builtinTools': builtin_tools, 'capabilities': {}}},
    }


@pytest.fixture(autouse=True)
def mock_config(monkeypatch):
    """Keep global config empty so unrelated builtin categories stay off."""

    async def fake_get_many(*keys):
        return {key: None for key in keys}

    async def fake_get(key, default=None):
        return default

    monkeypatch.setattr(Config, 'get_many', fake_get_many)
    monkeypatch.setattr(Config, 'get', fake_get)


async def get_tools(builtin_tools, user):
    return await tools_utils.get_builtin_tools(
        make_request(),
        {'__user__': user, '__metadata__': {}},
        features={},
        model=make_model(builtin_tools),
    )


# Tool list / permission combinations


@pytest.mark.asyncio
async def test_users_enabled_chats_disabled():
    tools = await get_tools({'users': True, 'chats': False}, ADMIN_USER)
    assert 'search_users' in tools
    assert 'search_chats' not in tools
    assert 'view_chat' not in tools


@pytest.mark.asyncio
async def test_chats_enabled_users_disabled():
    tools = await get_tools({'users': False, 'chats': True}, ADMIN_USER)
    assert 'search_chats' in tools
    assert 'view_chat' in tools
    assert 'search_users' not in tools


@pytest.mark.asyncio
async def test_legacy_chats_disabled_does_not_enable_user_search():
    # Old configs only had 'chats', which covered both. Disabling it must not
    # silently widen authorization by enabling user search.
    tools = await get_tools({'chats': False}, ADMIN_USER)
    assert 'search_chats' not in tools
    assert 'view_chat' not in tools
    assert 'search_users' not in tools


@pytest.mark.asyncio
async def test_legacy_chats_enabled_keeps_user_search():
    # Old configs with 'chats' enabled had user search too; keep that.
    tools = await get_tools({'chats': True}, ADMIN_USER)
    assert 'search_chats' in tools
    assert 'search_users' in tools


@pytest.mark.asyncio
async def test_default_config_enables_both():
    tools = await get_tools({}, ADMIN_USER)
    assert 'search_users' in tools
    assert 'search_chats' in tools
    assert 'view_chat' in tools


@pytest.mark.asyncio
async def test_specs_describe_distinct_scopes():
    tools = await get_tools({}, ADMIN_USER)
    users_desc = tools['search_users']['spec']['description'].lower()
    chats_desc = tools['search_chats']['spec']['description'].lower()
    assert 'mention' in users_desc
    assert 'chat' in chats_desc
    assert 'mention' not in chats_desc


# search_users: minimal mention fields, mentionable users only


@pytest.mark.asyncio
async def test_search_users_returns_minimal_mention_fields(monkeypatch):
    fixed_users = [
        SimpleNamespace(id='u-alice', name='Alice', email='alice@example.com'),
        SimpleNamespace(id='u-bob', name='Bob', email='bob@example.com'),
    ]
    captured = {}

    async def fake_get_users(filter=None, sort=None, skip=None, limit=None, db=None):
        captured['filter'] = filter
        return {'users': fixed_users, 'total': len(fixed_users)}

    monkeypatch.setattr(builtin.Users, 'get_users', fake_get_users)

    raw = await builtin.search_users('ali', __user__=REGULAR_USER)
    users = json.loads(raw)

    assert users == [
        {'id': 'u-alice', 'name': 'Alice', 'mention': '<@U:u-alice>'},
        {'id': 'u-bob', 'name': 'Bob', 'mention': '<@U:u-bob>'},
    ]
    for entry in users:
        assert set(entry.keys()) == {'id', 'name', 'mention'}
        assert 'email' not in entry

    # Only active, mentionable roles are queried (no pending/external users).
    assert captured['filter']['roles'] == ['user', 'admin']


@pytest.mark.asyncio
async def test_search_users_requires_verified_user():
    raw = await builtin.search_users('ali', __user__={'id': 'u-pending', 'role': 'pending'})
    assert 'error' in json.loads(raw)

    raw = await builtin.search_users('ali', __user__=None)
    assert 'error' in json.loads(raw)


# search_chats / view_chat: scoped to the requesting user's own chats


@pytest.mark.asyncio
async def test_search_chats_scoped_to_requesting_user(monkeypatch):
    fixed_chats = [
        SimpleNamespace(id='chat-1', title='Project Alpha', updated_at=1000),
        SimpleNamespace(id='chat-current', title='Current chat', updated_at=1001),
        SimpleNamespace(id='chat-2', title='Alpha follow-up', updated_at=999),
    ]
    captured = {}

    async def fake_search(user_id, search_text, include_archived, skip, limit):
        captured['user_id'] = user_id
        return fixed_chats

    async def fake_snippets(chat_ids, user_id, query):
        return {'chat-1': '...alpha plans...', 'chat-2': '...more alpha...'}

    monkeypatch.setattr(builtin.Chats, 'get_chats_by_user_id_and_search_text', fake_search)
    monkeypatch.setattr(builtin.Chats, 'get_chat_search_snippets', fake_snippets)

    raw = await builtin.search_chats(
        'alpha',
        __request__=make_request(),
        __user__=REGULAR_USER,
        __chat_id__='chat-current',
    )
    results = json.loads(raw)

    # The history query is scoped to the requesting user, never other users.
    assert captured['user_id'] == REGULAR_USER['id']

    ids = [r['id'] for r in results]
    assert ids == ['chat-1', 'chat-2']
    assert 'chat-current' not in ids
    for entry in results:
        assert set(entry.keys()) == {'id', 'title', 'snippet', 'updated_at'}


@pytest.mark.asyncio
async def test_view_chat_returns_own_chat(monkeypatch):
    fixed_chat = SimpleNamespace(
        id='chat-1',
        title='Project Alpha',
        updated_at=1000,
        created_at=900,
        chat={
            'history': {
                'currentId': 'm2',
                'messages': {
                    'm1': {'role': 'user', 'content': 'hello', 'parentId': None},
                    'm2': {'role': 'assistant', 'content': 'hi there', 'parentId': 'm1'},
                },
            }
        },
    )
    get_chat = AsyncMock(return_value=fixed_chat)
    monkeypatch.setattr(builtin.Chats, 'get_chat_by_id_and_user_id', get_chat)

    raw = await builtin.view_chat('chat-1', __request__=make_request(), __user__=REGULAR_USER)
    result = json.loads(raw)

    get_chat.assert_awaited_once_with('chat-1', REGULAR_USER['id'])
    assert result['id'] == 'chat-1'
    assert result['messages'] == [
        {'role': 'user', 'content': 'hello'},
        {'role': 'assistant', 'content': 'hi there'},
    ]


@pytest.mark.asyncio
async def test_view_chat_denies_other_users_private_chat(monkeypatch):
    # The DB lookup is scoped by user id, so another user's private chat
    # resolves to None and must not be returned.
    get_chat = AsyncMock(return_value=None)
    monkeypatch.setattr(builtin.Chats, 'get_chat_by_id_and_user_id', get_chat)

    raw = await builtin.view_chat('chat-private', __request__=make_request(), __user__=OTHER_USER)
    result = json.loads(raw)

    get_chat.assert_awaited_once_with('chat-private', OTHER_USER['id'])
    assert 'error' in result
    assert 'messages' not in result

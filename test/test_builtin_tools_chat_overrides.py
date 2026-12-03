"""Per-chat builtin tool toggles (features.builtin_tools) — server-side re-check.

Two requests through get_builtin_tools verify the actual injected tool list:

1. A chat that toggles off `chats` and `notes` keeps knowledge tools but loses
   the chat-history and notes tools.
2. A model that disables `knowledge` keeps it disabled even when the client
   forges `features.builtin_tools.knowledge = true` — per-chat toggles can only
   narrow the model-level builtinTools setting, never widen it.
"""

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key')

from open_webui.utils import tools as tools_module  # noqa: E402


class FakeConfig:
    """Config stub: everything the gates consult is enabled, permissions default."""

    VALUES = {
        'memories.enable': True,
        'web.search.enable': True,
        'image_generation.enable': True,
        'images.edit.enable': True,
        'video_generation.enable': True,
        'code_interpreter.enable': True,
        'notes.enable': True,
        'channels.enable': True,
        'automations.enable': True,
        'calendar.enable': True,
        'ui.enable_user_webhooks': True,
        'subagents.enable': True,
        'subagents.background_enabled': True,
        'user.permissions': {},
    }

    @staticmethod
    async def get_many(*keys, db=None):
        return {key: FakeConfig.VALUES.get(key) for key in keys}

    @staticmethod
    async def get(key, default=None, db=None):
        return FakeConfig.VALUES.get(key, default)


CHATS_TOOLS = {'search_chats', 'view_chat', 'search_users'}
NOTES_TOOLS = {'search_notes', 'view_note', 'write_note', 'replace_note_content'}
# Union of the knowledge tool sets across both ENABLE_KB_EXEC branches.
KNOWLEDGE_TOOLS = {
    'kb_exec',
    'list_knowledge',
    'list_knowledge_bases',
    'search_knowledge_bases',
    'query_knowledge_bases',
    'search_knowledge_files',
    'grep_knowledge_files',
    'query_knowledge_files',
    'view_knowledge_file',
}


def make_request():
    return SimpleNamespace(state=SimpleNamespace(internal=False))


def make_extra_params():
    return {
        '__user__': {
            'id': 'test-user',
            'name': 'Test User',
            'email': 'test@example.com',
            'role': 'admin',
            'profile_image_url': '',
            'created_at': 0,
            'updated_at': 0,
            'last_active_at': 0,
        },
        '__metadata__': {},
    }


@pytest.fixture(autouse=True)
def fake_config(monkeypatch):
    monkeypatch.setattr(tools_module, 'Config', FakeConfig)


@pytest.mark.asyncio
async def test_request_1_chat_toggles_disable_chats_and_notes():
    """Request 1: per-chat toggles off for chats/notes; knowledge left at default."""
    tools = await tools_module.get_builtin_tools(
        make_request(),
        make_extra_params(),
        features={'builtin_tools': {'chats': False, 'notes': False}},
        model={'id': 'model-allow-all', 'info': {'meta': {}}},
    )
    names = set(tools)

    assert names.isdisjoint(CHATS_TOOLS), f'chats tools leaked: {names & CHATS_TOOLS}'
    assert names.isdisjoint(NOTES_TOOLS), f'notes tools leaked: {names & NOTES_TOOLS}'
    # Knowledge category untouched by the toggles: browsing tools are injected.
    assert names & KNOWLEDGE_TOOLS, 'knowledge tools missing despite being allowed'


@pytest.mark.asyncio
async def test_request_2_forged_features_cannot_enable_model_disabled_knowledge():
    """Request 2 (sample): model disables knowledge; client forges it back on."""
    tools = await tools_module.get_builtin_tools(
        make_request(),
        make_extra_params(),
        features={'builtin_tools': {'knowledge': True, 'chats': True, 'notes': True}},
        model={'id': 'model-no-knowledge', 'info': {'meta': {'builtinTools': {'knowledge': False}}}},
    )
    names = set(tools)

    assert names.isdisjoint(KNOWLEDGE_TOOLS), f'forged features enabled knowledge: {names & KNOWLEDGE_TOOLS}'
    # The other two categories are allowed by the model, so the forged `true`
    # values are harmless no-ops — the tools appear as by default.
    assert CHATS_TOOLS <= names, f'chats tools missing: {CHATS_TOOLS - names}'
    assert NOTES_TOOLS <= names, f'notes tools missing: {NOTES_TOOLS - names}'

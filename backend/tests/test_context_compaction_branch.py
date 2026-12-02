"""compact_chat_branch (the manual /compact endpoint) respects safe boundaries."""

import pytest
from open_webui.utils import context_compaction as cc

from .context_compaction_factories import plain_turns, tool_turns

CONFIG_VALUES = {
    'chat.context_compaction.enable': True,
    'chat.context_compaction.token_threshold': 10,
    'chat.context_compaction.token_cap': 1_000_000,
    'chat.context_compaction.retention_percentage': 40,
    'chat.context_compaction.prompt_template': '',
}


class FakeChat:
    def __init__(self, messages):
        self.id = 'chat-1'
        self.current_message_id = messages[-1]['id']
        self.chat = {'history': {'messages': {}}}


@pytest.fixture
def fake_config(monkeypatch):
    async def fake_get_many(*keys):
        values = dict(CONFIG_VALUES)
        if 'chat.context_compaction.model' in keys:
            values['chat.context_compaction.model'] = None
        if 'task.model.params' in keys:
            values['task.model.params'] = {}
        return {key: values.get(key) for key in keys}

    monkeypatch.setattr(cc.Config, 'get_many', staticmethod(fake_get_many))


@pytest.fixture
def fake_summary(monkeypatch):
    async def fake_generate_summary(
        request, form_data, user, model_id, models, compacted, messages, summary, template, bypass_system_prompt=False
    ):
        fake_generate_summary.calls.append((compacted, messages))
        return f'MANUAL SUMMARY of {len(compacted)} messages'

    fake_generate_summary.calls = []
    monkeypatch.setattr(cc, '_generate_summary', fake_generate_summary)
    return fake_generate_summary


@pytest.fixture
def fake_chats(monkeypatch):
    persisted = []

    async def fake_get_messages_map(chat_id):
        return fake_chats.messages_map

    async def fake_upsert(chat_id, message_id, fields, touch):
        persisted.append((chat_id, message_id, fields, touch))

    monkeypatch.setattr(cc.Chats, 'get_messages_map_by_chat_id', staticmethod(fake_get_messages_map))
    monkeypatch.setattr(
        cc.Chats,
        'upsert_message_to_chat_by_id_and_message_id',
        staticmethod(fake_upsert),
    )
    fake_chats.persisted = persisted
    return fake_chats


class TestCompactChatBranch:
    async def test_plain_chat_compacts_all_but_newest_turn(self, fake_config, fake_summary, fake_chats):
        messages = plain_turns(4)
        fake_chats.messages_map = {message['id']: message for message in messages}
        for idx, message in enumerate(messages):
            message['parentId'] = messages[idx - 1]['id'] if idx else None

        result = await cc.compact_chat_branch(None, {'id': 'u'}, FakeChat(messages), 'main-model', {})

        assert result['compacted'] is True
        compacted, retained = fake_summary.calls[0]
        assert retained[0]['role'] == 'user'
        assert retained[0]['id'] == 'u3'
        assert len(compacted) + len(retained) == len(messages)
        assert fake_chats.persisted[0][1] == messages[-1]['id']
        assert fake_chats.persisted[0][2]['contextSummary'].startswith('MANUAL SUMMARY')

    async def test_tool_chat_never_splits_a_tool_batch(self, fake_config, fake_summary, fake_chats):
        messages = tool_turns(3)
        fake_chats.messages_map = {message.get('id') or f'm-{idx}': message for idx, message in enumerate(messages)}
        for idx, message in enumerate(messages):
            if 'id' not in message:
                message['id'] = f'm-{idx}'
            message['parentId'] = messages[idx - 1]['id'] if idx else None

        result = await cc.compact_chat_branch(None, {'id': 'u'}, FakeChat(messages), 'main-model', {})

        assert result['compacted'] is True
        _compacted, retained = fake_summary.calls[0]
        requested = {
            call['id']
            for message in retained
            if message.get('role') == 'assistant'
            for call in message.get('tool_calls') or []
        }
        answered = {m['tool_call_id'] for m in retained if m.get('role') == 'tool'}
        assert requested == answered == {'call-2'}

    async def test_single_turn_reports_no_safe_boundary(self, fake_config, fake_summary, fake_chats):
        messages = plain_turns(1)
        fake_chats.messages_map = {message['id']: message for message in messages}
        result = await cc.compact_chat_branch(None, {'id': 'u'}, FakeChat(messages), 'main-model', {})

        assert result['compacted'] is False
        assert result['reason'] == 'too_short'
        assert fake_summary.calls == []


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

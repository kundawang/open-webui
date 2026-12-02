"""compact_messages end to end with a simulated summary model.

The summary "model" records the payload it receives and returns a fixed string,
so the test can verify the retained messages, the persisted checkpoint and the
fallback when the model answers nothing.
"""

import pytest
from open_webui.utils import context_compaction as cc

from .context_compaction_factories import plain_turns, tool_turns, user

CONFIG_VALUES = {
    'chat.context_compaction.enable': True,
    'chat.context_compaction.token_threshold': 10,
    'chat.context_compaction.token_cap': 1_000_000,
    'chat.context_compaction.retention_percentage': 40,
    'chat.context_compaction.prompt_template': '',
}


class FakeAppState:
    MODELS = {'main-model': {'id': 'main-model'}, 'summary-model': {'id': 'summary-model'}}


class FakeRequest:
    class state:
        metadata = {}

    app = type('App', (), {'state': FakeAppState()})()


@pytest.fixture
def fake_config(monkeypatch):
    CONFIG_VALUES['chat.context_compaction.model'] = None

    async def fake_get_many(*keys):
        values = dict(CONFIG_VALUES)
        if 'chat.context_compaction.model' in keys:
            values['chat.context_compaction.model'] = CONFIG_VALUES.get('chat.context_compaction.model')
        if 'task.model.params' in keys:
            values['task.model.params'] = {}
        return {key: values.get(key) for key in keys}

    monkeypatch.setattr(cc.Config, 'get_many', staticmethod(fake_get_many))
    return CONFIG_VALUES


@pytest.fixture
def captured_calls(monkeypatch):
    calls = []

    async def fake_add_tether_model(request, user, model_id, models):
        return models

    async def fake_generate_chat_completion(request, form_data, user, bypass_system_prompt=False):
        calls.append(form_data)
        return {
            'choices': [{'message': {'content': ('SIMULATED SUMMARY: ' + form_data['messages'][-1]['content'][:60])}}]
        }

    import open_webui.utils.chat as chat_module
    import open_webui.utils.models as models_module

    monkeypatch.setattr(models_module, 'add_tether_model', fake_add_tether_model)
    monkeypatch.setattr(chat_module, 'generate_chat_completion', fake_generate_chat_completion)
    return calls


@pytest.fixture
def no_chat_persistence(monkeypatch):
    async def fake_upsert(*args, **kwargs):
        return None

    monkeypatch.setattr(cc.Chats, 'upsert_message_to_chat_by_id_and_message_id', staticmethod(fake_upsert))


@pytest.fixture
def fake_event_emitter(monkeypatch):
    events = []

    async def emitter(payload):
        events.append(payload)

    async def fake_get_event_emitter(metadata):
        return emitter

    import open_webui.socket.main as socket_main

    monkeypatch.setattr(socket_main, 'get_event_emitter', fake_get_event_emitter)
    return events


class TestCompactMessages:
    async def test_without_compacted_messages_is_passthrough(self, fake_config, captured_calls):
        split = cc.MessageSplit([], None, [], plain_turns(2))
        messages, summary, compacted = await cc.compact_messages(
            FakeRequest(), None, {'id': 'user-1'}, split, {}, 'main-model', FakeAppState.MODELS
        )
        assert messages == split.messages
        assert summary is None
        assert compacted == []
        assert captured_calls == []

    async def test_summary_folds_compacted_half_and_retains_rest(
        self, fake_config, captured_calls, no_chat_persistence, fake_event_emitter
    ):
        source = plain_turns(6)
        split = await cc.split_messages(source, {})
        assert split.compacted

        messages, summary, compacted = await cc.compact_messages(
            FakeRequest(),
            None,
            {'id': 'user-1'},
            split,
            {'chat_id': 'temporary:session-1', 'message_id': 'response-1'},
            'main-model',
            FakeAppState.MODELS,
        )

        assert summary.startswith('SIMULATED SUMMARY:')
        assert compacted == split.compacted
        # The model request keeps exactly the retained turns plus system message;
        # compacted turns are not sent to the chat model anymore.
        assert messages == [*split.system_messages, *split.messages]
        assert [message['id'] for message in messages if message.get('role') == 'user'][0] == (split.messages[0]['id'])
        # The newest question survives compaction verbatim.
        assert messages[-2]['content'] == 'turn-user-5'
        # The summary model was shown both halves.
        prompt = captured_calls[-1]['messages'][-1]['content']
        assert 'turn-user-0' in prompt
        assert 'turn-user-5' in prompt

    async def test_checkpoint_summary_is_persisted_on_boundary_user_message(
        self, fake_config, captured_calls, fake_event_emitter, monkeypatch
    ):
        persisted = []

        async def fake_upsert(chat_id, message_id, fields, touch):
            persisted.append((chat_id, message_id, fields, touch))

        import open_webui.models.chats as chats_module

        monkeypatch.setattr(
            chats_module.Chats,
            'upsert_message_to_chat_by_id_and_message_id',
            staticmethod(fake_upsert),
        )

        source = plain_turns(6)
        split = await cc.split_messages(source, {})
        boundary_id = split.messages[0]['id']

        await cc.compact_messages(
            FakeRequest(),
            None,
            {'id': 'user-1'},
            split,
            {'chat_id': 'saved-chat-id', 'message_id': 'response-1'},
            'main-model',
            FakeAppState.MODELS,
        )

        assert len(persisted) == 1
        chat_id, message_id, fields, touch = persisted[0]
        assert chat_id == 'saved-chat-id'
        assert message_id == boundary_id
        assert fields['contextSummary'].startswith('SIMULATED SUMMARY:')
        assert touch is False

    async def test_tool_turns_remain_paired_after_compaction(
        self, fake_config, captured_calls, no_chat_persistence, fake_event_emitter
    ):
        source = tool_turns(4)
        split = await cc.split_messages(source, {})
        messages, summary, compacted = await cc.compact_messages(
            FakeRequest(),
            None,
            {'id': 'user-1'},
            split,
            {'chat_id': 'temporary:session-1'},
            'main-model',
            FakeAppState.MODELS,
        )
        assert summary
        retained = [message for message in messages if message.get('role') != 'system']
        requested = {
            call['id']
            for message in retained
            if message.get('role') == 'assistant'
            for call in message.get('tool_calls') or []
        }
        answered = {m['tool_call_id'] for m in retained if m.get('role') == 'tool'}
        assert requested == answered == {'call-2', 'call-3'}
        # Nothing from the compacted half leaks back into the model messages.
        retained_text = ' '.join(str(message.get('content')) for message in retained)
        assert 'tool-user-0' not in retained_text

    async def test_empty_model_reply_falls_back_to_extractive_summary(
        self, fake_config, monkeypatch, no_chat_persistence, fake_event_emitter
    ):
        async def empty_completion(request, form_data, user, bypass_system_prompt=False):
            return {'choices': [{'message': {'content': ''}}]}

        import open_webui.utils.chat as chat_module
        import open_webui.utils.models as models_module

        async def fake_add_tether_model(request, user, model_id, models):
            return models

        monkeypatch.setattr(models_module, 'add_tether_model', fake_add_tether_model)
        monkeypatch.setattr(chat_module, 'generate_chat_completion', empty_completion)

        source = plain_turns(6)
        split = await cc.split_messages(source, {})
        _messages, summary, _compacted = await cc.compact_messages(
            FakeRequest(),
            None,
            {'id': 'user-1'},
            split,
            {'chat_id': 'temporary:session-1'},
            'main-model',
            FakeAppState.MODELS,
        )
        # Fallback keeps compacted content traceable instead of losing it silently.
        assert 'turn-user-0' in summary
        assert len(summary) <= 4000

    async def test_recovered_chain_replays_checkpoint_and_later_turns(
        self, fake_config, captured_calls, no_chat_persistence, fake_event_emitter
    ):
        # First compaction persists a summary on the boundary message.
        source = plain_turns(6)
        split = await cc.split_messages(source, {})
        _messages, summary, _compacted = await cc.compact_messages(
            FakeRequest(),
            None,
            {'id': 'user-1'},
            split,
            {'chat_id': 'temporary:session-1'},
            'main-model',
            FakeAppState.MODELS,
        )

        # Simulate the next request: the client replays from the checkpoint,
        # with a new user question appended.
        checkpoint_chain = [
            {**split.messages[0], 'contextSummary': summary},
            *split.messages[1:],
            user('u-new', 'follow-up question'),
        ]
        restored, restored_summary = await cc.apply_summary_checkpoint(checkpoint_chain)
        assert restored_summary == summary
        assert restored[0]['contextSummary'] == summary
        assert restored[-1]['content'] == 'follow-up question'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

"""split_messages and summary-checkpoint behavior with a simulated configuration."""

import pytest
from open_webui.utils import context_compaction as cc

from .context_compaction_factories import (
    assistant,
    plain_turns,
    tool_turns,
    user,
)

CONFIG_VALUES = {
    'chat.context_compaction.enable': True,
    'chat.context_compaction.token_threshold': 10,
    'chat.context_compaction.token_cap': 1_000_000,
    'chat.context_compaction.retention_percentage': 40,
    'chat.context_compaction.prompt_template': '',
}


@pytest.fixture
def fake_config(monkeypatch):
    values = dict(CONFIG_VALUES)

    async def fake_get_many(*keys):
        return {key: values.get(key) for key in keys}

    monkeypatch.setattr(cc.Config, 'get_many', staticmethod(fake_get_many))
    return values


def _assert_well_formed(split):
    """Neither half ever contains an orphan tool result or dangling call."""
    for half in (split.compacted, split.messages):
        requested = set()
        answered = set()
        for message in half:
            if message.get('role') == 'assistant':
                requested.update(cc._tool_call_ids(message))
            answered.update(cc._tool_result_ids(message))
        assert not (answered - requested)
        assert not (requested - answered)


class TestSplitMessages:
    async def test_disabled_config_keeps_everything(self, fake_config):
        fake_config['chat.context_compaction.enable'] = False
        messages = plain_turns(4)
        split = await cc.split_messages(messages, {})
        assert split.compacted == []
        assert split.messages == messages

    async def test_under_threshold_keeps_everything(self, fake_config):
        fake_config['chat.context_compaction.token_threshold'] = 10_000_000
        messages = plain_turns(4)
        split = await cc.split_messages(messages, {})
        assert split.compacted == []
        assert split.messages == messages

    async def test_over_threshold_splits_at_complete_user_turn(self, fake_config):
        messages = plain_turns(6)
        split = await cc.split_messages(messages, {})

        assert split.compacted and split.messages
        assert split.messages[0]['role'] == 'user'
        assert [*split.compacted, *split.messages] == messages
        # The newest user question is always retained verbatim.
        assert split.messages[-2]['id'] == 'u5'
        assert split.messages[-2]['content'] == 'turn-user-5'

    async def test_system_message_is_never_compacted(self, fake_config):
        system = {'role': 'system', 'content': 'system prompt'}
        split = await cc.split_messages([system, *plain_turns(6)], {})
        assert split.system_messages == [system]
        assert all(message.get('role') != 'system' for message in split.messages)

    async def test_tool_chat_split_keeps_batches_intact(self, fake_config):
        messages = tool_turns(4)
        split = await cc.split_messages(messages, {})
        _assert_well_formed(split)
        assert split.messages[0]['role'] == 'user'
        # The retained half starts exactly at a tool turn boundary.
        assert split.messages[0]['id'] == 'tu2'

    async def test_per_chat_threshold_override_is_capped(self, fake_config):
        messages = plain_turns(20)
        # Override below the global threshold still compacts.
        split = await cc.split_messages(messages, {'params': {'compact_token_threshold': 5}})
        assert split.compacted
        # The global cap clamps an enormous per-chat threshold down to the cap,
        # so even a huge per-chat override cannot disable compaction past the cap.
        fake_config['chat.context_compaction.token_cap'] = 100
        split_capped = await cc.split_messages(messages, {'params': {'compact_token_threshold': 10_000_000}})
        assert split_capped.compacted

    async def test_latest_question_and_its_citations_are_retained(self, fake_config):
        messages = [
            *plain_turns(4),
            user(
                'u-cite',
                'what does the document say?',
                sources=[{'document': ['doc-1'], 'metadata': {'source': 'doc-1'}}],
            ),
            assistant('a-cite', 'answer based on the source'),
        ]
        split = await cc.split_messages(messages, {})
        latest_user = next(message for message in split.messages if message['id'] == 'u-cite')
        assert latest_user['content'] == 'what does the document say?'
        assert latest_user['sources']

    async def test_repeated_compaction_keeps_shrinking(self, fake_config):
        # First request: compact a long chat.
        first = await cc.split_messages(plain_turns(8), {})
        assert first.compacted

        # The summary is persisted on the boundary user message (checkpoint).
        checkpoint = {**first.messages[0], 'contextSummary': 'summary of turns 0-3'}
        chain = [checkpoint, *first.messages[1:]]

        # Next request resumes from the checkpoint; the old history is gone.
        resumed, summary = cc._apply_latest_summary_checkpoint(chain)
        assert summary == 'summary of turns 0-3'
        assert resumed == chain

        # The chat grows again and crosses the threshold a second time.
        grown = [*resumed, *plain_turns(6, prefix='growth')]
        second = await cc.split_messages(grown, {})
        assert second.compacted
        assert len(second.messages) < len(grown)
        assert second.messages[0]['role'] == 'user'
        _assert_well_formed(second)

    async def test_mid_tool_loop_uses_metadata_summary(self, fake_config):
        # A tool-loop request has no checkpoint message yet; the summary rides in metadata.
        messages = tool_turns(3)
        split = await cc.split_messages(messages, {'context_summary': 'mid-turn summary'})
        assert split.summary == 'mid-turn summary'
        assert split.compacted and split.messages


class TestSummaryCheckpoint:
    async def test_apply_checkpoint_returns_trimmed_chain_and_summary(self, fake_config):
        messages = [
            *plain_turns(2),
            {**user('u2', 'checkpointed question'), 'contextSummary': 'earlier summary'},
            assistant('a2', 'answer after checkpoint'),
        ]
        restored, summary = await cc.apply_summary_checkpoint(messages)
        assert summary == 'earlier summary'
        assert [message['id'] for message in restored] == ['u2', 'a2']

    async def test_apply_checkpoint_disabled_is_a_noop(self, fake_config):
        fake_config['chat.context_compaction.enable'] = False
        messages = plain_turns(3)
        restored, summary = await cc.apply_summary_checkpoint(messages)
        assert restored == messages
        assert summary is None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

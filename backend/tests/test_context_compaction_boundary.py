"""Boundary selection for context compaction.

The boundary must always be the start of a complete user turn and must never
separate a tool call from its result (or a tool result from the image messages
that follow it). A fixed message sequence is used so every case is explicit.
"""

import pytest
from open_webui.utils import context_compaction as cc

from .context_compaction_factories import (
    assistant,
    envelope_tool_turn,
    plain_turns,
    tool_call,
    tool_message,
    tool_turn,
    tool_turns,
    user,
)


class TestBoundarySelection:
    def test_plain_chat_cuts_at_user_turn_never_mid_turn(self):
        messages = plain_turns(6)
        boundary = cc._find_compaction_boundary(messages, retention_percentage=40)

        # keep_count = max(2, 12 * 40 // 100) = 4; target = 8
        assert boundary == 8
        assert messages[boundary]['role'] == 'user'
        assert messages[boundary]['id'] == 'u4'
        # Both halves are well-formed alternating turns.
        assert all(message['role'] == 'user' for message in messages[boundary::2])

    def test_boundary_never_lands_on_an_assistant_message(self):
        # Force a target that points at an assistant message (odd index).
        messages = plain_turns(4)
        boundary = cc._find_compaction_boundary(messages, retention_percentage=10)
        assert boundary > 0
        assert messages[boundary]['role'] == 'user'

    def test_single_user_turn_has_no_safe_boundary(self):
        messages = [*plain_turns(1)]
        assert cc._find_compaction_boundary(messages) == 0

    def test_tool_chat_cuts_at_user_turn_keeping_call_and_result_together(self):
        messages = tool_turns(4)
        # Each turn: user, assistant(call), tool, assistant -> 4 messages.
        boundary = cc._find_compaction_boundary(messages, retention_percentage=40)

        assert messages[boundary]['role'] == 'user'
        retained = messages[boundary:]
        # Every retained result answers a retained call, every call has its result.
        requested = {
            call['id']
            for message in retained
            if message.get('role') == 'assistant'
            for call in message.get('tool_calls') or []
        }
        answered = {m['tool_call_id'] for m in retained if m.get('role') == 'tool'}
        assert requested == answered
        assert requested == {'call-2', 'call-3'}

    def test_tool_image_message_is_not_treated_as_a_user_boundary(self):
        messages = [*tool_turn(0, with_image=True), *tool_turn(1, with_image=True)]
        boundaries = [idx for idx, message in enumerate(messages) if cc._is_user_turn_boundary(message)]
        # Only the two real user turns, not the synthetic image flush messages.
        assert boundaries == [0, 5]

    def test_boundary_never_splits_result_from_following_image(self):
        messages = [*tool_turn(0, with_image=True), *tool_turn(1, with_image=True)]
        boundary = cc._find_compaction_boundary(messages, retention_percentage=40)
        assert boundary == 5
        retained = messages[boundary:]
        # The retained turn keeps its tool result and image flush together.
        assert any(message.get('role') == 'tool' for message in retained)
        assert any(cc._is_tool_result_image_message(message) for message in retained)

    def test_retained_orphan_tool_result_makes_that_boundary_unsafe(self):
        # A tool result whose call was compacted away must never be retained.
        messages = [
            user('u0', 'first question'),
            assistant('a0', tool_calls=[tool_call('call-0', 'search')]),
            tool_message('call-0', 'first result'),
            assistant('a1', 'first answer'),
            user('u1', 'second question'),
            # The call was lost (e.g. sanitized) but the result remains.
            tool_message('call-1', 'orphan result'),
            assistant('a2', 'second answer'),
            user('u2', 'third question'),
            assistant('a3', 'third answer'),
        ]
        assert cc._is_safe_compaction_boundary(messages, 4) is False
        boundary = cc._find_compaction_boundary(messages, retention_percentage=10)
        # Boundary 4 is unsafe; the later complete user turn (u2, index 7) is used.
        assert boundary == 7
        retained = messages[boundary:]
        answered = {m['tool_call_id'] for m in retained if m.get('role') == 'tool'}
        requested = {
            call['id']
            for message in retained
            if message.get('role') == 'assistant'
            for call in message.get('tool_calls') or []
        }
        assert not (answered - requested)
        # The orphan result stays in the compacted half, never sent to the model alone.
        compacted = messages[:boundary]
        assert any(m.get('tool_call_id') == 'call-1' for m in compacted)

    def test_retained_call_without_result_makes_boundary_unsafe(self):
        messages = [
            *tool_turn(0),
            user('u1', 'second question'),
            assistant('a1', tool_calls=[tool_call('call-pending', 'search')]),
            # No tool result follows; a cut before this turn would orphan the call.
            user('u2', 'third question'),
            assistant('a2', 'done'),
        ]
        assert cc._is_safe_compaction_boundary(messages, 5) is False
        # The incomplete turn cannot start the retained slice; the next complete
        # user turn (u2, index 6) is chosen instead.
        boundary = cc._find_compaction_boundary(messages, retention_percentage=10)
        assert boundary == 6
        retained = messages[boundary:]
        assert not any(message.get('role') == 'tool' for message in retained)
        assert [message['id'] for message in retained] == ['u2', 'a2']

    def test_no_safe_boundary_mid_tool_turn_keeps_full_history(self):
        # The sequence ends inside an incomplete tool turn (approval pause):
        # the only later user turn is unsafe, so no compaction happens yet.
        messages = [
            *tool_turn(0),
            user('u1', 'second question'),
            assistant('a1', tool_calls=[tool_call('call-pending', 'search')]),
        ]
        assert cc._find_compaction_boundary(messages, retention_percentage=10) == 0

    def test_threshold_overrun_still_compacts_at_earliest_safe_turn(self):
        # One very long opening user turn (three tool rounds), then a short turn
        # and the new user question. At 40% retention the target lands inside the
        # long opening turn, where no boundary is safe, so the earliest safe user
        # turn is used instead of giving up and keeping the whole history.
        long_turn = [user('long-u', 'long opening question')]
        for round_index in range(3):
            call_id = f'long-call-{round_index}'
            long_turn.append(assistant(f'long-a-{round_index}', tool_calls=[tool_call(call_id, 'search')]))
            long_turn.append(tool_message(call_id, f'result-{round_index}'))
        long_turn.append(assistant('long-f', 'long opening answer'))

        messages = [
            *long_turn,
            user('later-u0', 'later question'),
            assistant('later-a0', 'later answer'),
            user('new-u', 'brand new question'),
        ]
        # len=11; keep=max(2, 11*40//100)=4; target=7, inside the 8-message opening turn.
        boundary = cc._find_compaction_boundary(messages, retention_percentage=40)

        assert boundary == len(long_turn)
        assert messages[boundary]['id'] == 'later-u0'
        # Context actually shrinks even though the target overran the long turn.
        assert len(messages[boundary:]) < len(messages)
        retained = messages[boundary:]
        requested = {
            call['id']
            for message in retained
            if message.get('role') == 'assistant'
            for call in message.get('tool_calls') or []
        }
        answered = {m['tool_call_id'] for m in retained if m.get('role') == 'tool'}
        assert requested == answered

    def test_stored_envelope_turns_are_recognized_as_balanced(self):
        messages = [*envelope_tool_turn(0), *envelope_tool_turn(1), *envelope_tool_turn(2)]
        boundary = cc._find_compaction_boundary(messages, retention_percentage=40)

        assert messages[boundary]['role'] == 'user'
        assert boundary == 4  # start of the third envelope turn
        retained = messages[boundary:]
        requested, answered = set(), set()
        for message in retained:
            if message.get('role') == 'assistant':
                requested.update(cc._tool_call_ids(message))
            answered.update(cc._tool_result_ids(message))
        assert requested == answered == {'env-call-2'}

    def test_envelope_turn_with_image_stays_intact(self):
        messages = [
            *envelope_tool_turn(0, with_image=True),
            *envelope_tool_turn(1, with_image=True),
        ]
        boundary = cc._find_compaction_boundary(messages, retention_percentage=40)
        assert boundary == 2
        retained_envelope = messages[boundary + 1]
        image_parts = [
            part
            for item in retained_envelope.get('output') or []
            if item.get('type') == 'function_call_output'
            for part in item.get('output') or []
            if part.get('type') == 'input_image'
        ]
        assert image_parts  # the image was not split off from its tool result

    def test_boundary_scan_converts_each_envelope_only_once(self, monkeypatch):
        # Stored envelopes are expensive to convert; the boundary scan must stay linear.
        messages = [message for turn in range(25) for message in envelope_tool_turn(turn)]
        original_convert = cc.convert_output_to_messages
        call_count = 0

        def counting_convert(output, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            return original_convert(output, *args, **kwargs)

        monkeypatch.setattr(cc, 'convert_output_to_messages', counting_convert)
        boundary = cc._find_compaction_boundary(messages, retention_percentage=40)

        assert boundary > 0
        assert messages[boundary]['role'] == 'user'
        # One conversion per assistant envelope at most, never once per candidate.
        assistant_count = sum(message.get('role') == 'assistant' for message in messages)
        assert call_count <= assistant_count


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

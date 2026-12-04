"""Recorded-event verification for the per-user queue-aware follow-up skip.

The task: users queue their next question while a reply streams; after the
stream ends the follow-up suggestion small model used to be started anyway.
A new per-user setting ``skipFollowUpsWhenQueuePending`` (default off) skips
that launch when the chat queue still holds a pending message at the actual
stream-end task launch point.  The check must observe live queue state, so a
queued message cancelled mid-reply is seen as empty and follow-ups resume;
the admin global ``task.follow_up.enable`` switch stays highest priority.

These tests replay three recorded event sequences for the *same chat*
(queue present / no queue / queue cancelled mid-reply) through the real
``background_tasks_handler`` with the follow-up launcher counted, plus the
pure policy truth table and the settings contract.
"""

from __future__ import annotations

import json
import types

import pytest
from pydantic import ValidationError

from open_webui.constants import TASKS
from open_webui.models.users import InterfaceSettings, UserSettings
from open_webui.utils import middleware
from open_webui.utils.follow_up_queue import (
    FOLLOW_UP_QUEUE_SKIP_SETTING,
    follow_up_launch_allowed,
    user_skips_follow_ups_for_queue,
)

CHAT_ID = 'chat-recorded-uid455'
USER_ID = 'user-recorded-uid455'
REPLY_ID_1 = 'assistant-reply-1'
REPLY_ID_2 = 'assistant-reply-2'
REPLY_ID_3 = 'assistant-reply-3'

SETTING_KEY = FOLLOW_UP_QUEUE_SKIP_SETTING


# ---------------------------------------------------------------------------
# Recorded event sequences
# ---------------------------------------------------------------------------
#
# Each recording is the ordered event log of one reply in the same chat.
# ``queue_message_added`` inserts a pending user message parented to the
# running reply; ``queue_message_cancelled`` is the user deleting that queued
# message mid-reply (the frontend's removeFromBackendQueue -> DELETE message).
# The stream-end launch point reads the queue state left by the recording.

RECORDING_QUEUED = [
    {'t': 0, 'type': 'reply_stream_start', 'reply_id': REPLY_ID_1},
    {'t': 1, 'type': 'queue_message_added', 'message_id': 'queued-user-1', 'reply_id': REPLY_ID_1},
    {'t': 2, 'type': 'reply_stream_end', 'reply_id': REPLY_ID_1},
]

RECORDING_EMPTY = [
    {'t': 0, 'type': 'reply_stream_start', 'reply_id': REPLY_ID_2},
    {'t': 1, 'type': 'reply_stream_end', 'reply_id': REPLY_ID_2},
]

RECORDING_CANCELLED_MID_REPLY = [
    {'t': 0, 'type': 'reply_stream_start', 'reply_id': REPLY_ID_3},
    {'t': 1, 'type': 'queue_message_added', 'message_id': 'queued-user-3', 'reply_id': REPLY_ID_3},
    {'t': 2, 'type': 'queue_message_cancelled', 'message_id': 'queued-user-3', 'reply_id': REPLY_ID_3},
    {'t': 3, 'type': 'reply_stream_end', 'reply_id': REPLY_ID_3},
]


def pending_at_launch(events: list[dict]) -> bool:
    """Interpret a recording: is a pending queued message left at stream end?"""
    pending = False
    for event in events:
        if event['type'] == 'queue_message_added':
            pending = True
        elif event['type'] in ('queue_message_cancelled', 'queue_drained'):
            pending = False
    return pending


class RecordedQueue:
    """In-memory stand-in for ``ChatMessages.has_queued_message`` over recordings."""

    def __init__(self) -> None:
        # (reply_id, queued_message_id) of currently pending queue rows.
        self.pending: set[tuple[str, str]] = set()
        self.checks: list[tuple[str, str]] = []

    def apply(self, events: list[dict]) -> None:
        for event in events:
            kind = event['type']
            if kind == 'queue_message_added':
                self.pending.add((event['reply_id'], event['message_id']))
            elif kind == 'queue_message_cancelled':
                self.pending.discard((event['reply_id'], event['message_id']))
            elif kind == 'queue_drained':
                self.pending = {pair for pair in self.pending if pair[0] != event['reply_id']}

    async def has_queued_message(self, chat_id: str, message_id: str, db=None) -> bool:
        self.checks.append((chat_id, message_id))
        return any(reply_id == message_id for reply_id, _ in self.pending)

    def drain(self, reply_id: str) -> None:
        """Mirror process_pending_internal_messages consuming the queue."""
        self.pending = {pair for pair in self.pending if pair[0] != reply_id}


# ---------------------------------------------------------------------------
# Pure policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('task_requested', 'global_enabled', 'user_skip', 'queue_pending', 'expected'),
    [
        # Switch on + queue: skip the small-model launch.
        (True, True, True, True, False),
        # Switch on + no queue: launch (normal).
        (True, True, True, False, True),
        # Switch on + queue cancelled mid-reply => live state empty: launch.
        (True, True, True, False, True),
        # Switch off (default): the new skip is inactive even with a queue.
        (True, True, False, True, True),
        (True, True, False, False, True),
        # Old global off has highest priority: never launch, switch cannot override.
        (True, False, True, True, False),
        (True, False, False, False, False),
        # The turn's task flag (existing per-user auto-follow-up) still gates.
        (False, True, True, True, False),
        (False, True, False, False, False),
    ],
)
def test_follow_up_launch_policy_truth_table(task_requested, global_enabled, user_skip, queue_pending, expected):
    assert (
        follow_up_launch_allowed(
            task_requested=task_requested,
            global_enabled=global_enabled,
            user_queue_skip_enabled=user_skip,
            queue_pending=queue_pending,
        )
        is expected
    )


@pytest.mark.parametrize(
    'settings',
    [
        None,
        {},
        {'ui': {}},
        {'ui': {SETTING_KEY: False}},
        {'ui': {'otherSetting': True}},
        UserSettings(ui={}),
        UserSettings(ui={SETTING_KEY: False}),
        InterfaceSettings(skipFollowUpsWhenQueuePending=False),
    ],
)
def test_user_switch_defaults_off(settings):
    assert user_skips_follow_ups_for_queue(settings) is False


def test_user_switch_reads_persisted_true_in_all_shapes():
    assert user_skips_follow_ups_for_queue({'ui': {SETTING_KEY: True}}) is True
    assert user_skips_follow_ups_for_queue(UserSettings(ui={SETTING_KEY: True})) is True
    assert user_skips_follow_ups_for_queue(types.SimpleNamespace(ui={SETTING_KEY: True})) is True


def test_interface_settings_contract_registers_new_switch():
    settings = InterfaceSettings(skipFollowUpsWhenQueuePending=True)
    assert settings.skipFollowUpsWhenQueuePending is True
    # The panel model forbids unknown fields, so a typo cannot be silently saved.
    with pytest.raises(ValidationError):
        InterfaceSettings(skipFollowUpsWhenQueuePendingToo=True)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Real background_tasks_handler replay
# ---------------------------------------------------------------------------


class FollowUpLaunchRecorder:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.emitted: list[dict] = []
        self.upserts: list[tuple] = []
        self.drain_calls: list[str] = []
        self.global_flags: list[bool] = []

    async def generate_follow_ups(self, request, form_data, user):
        self.calls.append(form_data)
        return {
            'choices': [
                {'message': {'content': json.dumps({'follow_ups': ['Recorded suggestion A', 'Recorded suggestion B']})}}
            ]
        }

    async def emit(self, event):
        self.emitted.append(event)

    async def upsert(self, chat_id, message_id, data, touch=False):
        self.upserts.append((chat_id, message_id, data))

    async def drain(self, request, chat_id, user_id, run, reply_id=None):
        self.drain_calls.append(reply_id or '')

    global_enabled = True


async def _run_handler(
    monkeypatch: pytest.MonkeyPatch,
    queue: RecordedQueue,
    recorder: FollowUpLaunchRecorder,
    *,
    reply_id: str,
    setting_enabled: bool,
    global_enabled: bool = True,
):
    recorder.global_enabled = global_enabled

    user_settings = {'ui': {SETTING_KEY: setting_enabled}}
    user = types.SimpleNamespace(id=USER_ID, settings=user_settings)

    messages_map = {
        'user-root': {
            'id': 'user-root',
            'role': 'user',
            'parentId': None,
            'content': 'Please answer the recorded question.',
            'model': 'test-model',
        },
        reply_id: {
            'id': reply_id,
            'role': 'assistant',
            'parentId': 'user-root',
            'content': 'Recorded reply body.',
            'model': 'test-model',
            'done': True,
        },
    }

    async def _get_messages_map(chat_id):
        assert chat_id == CHAT_ID
        return messages_map

    async def _verified_user(user_id):
        return user

    async def _review_memory(**kwargs):
        return None

    def _get_pending_run(metadata, model_id=None):
        return {'model_id': 'test-model'}

    async def _config_get(key, default=None):
        recorder.global_flags.append(global_enabled)
        return global_enabled

    monkeypatch.setattr(middleware.ChatMessages.__class__, 'has_queued_message', queue.has_queued_message)
    monkeypatch.setattr(middleware, 'get_verified_user_by_id', _verified_user)
    monkeypatch.setattr(middleware.Config, 'get', _config_get)
    monkeypatch.setattr(middleware, 'generate_follow_ups', recorder.generate_follow_ups)
    monkeypatch.setattr(middleware.Chats, 'get_messages_map_by_chat_id', _get_messages_map)
    monkeypatch.setattr(
        middleware.Chats,
        'upsert_message_to_chat_by_id_and_message_id',
        recorder.upsert,
    )
    monkeypatch.setattr(middleware, 'review_memory_after_turn', _review_memory)

    import open_webui.utils.subagents as subagents

    monkeypatch.setattr(subagents, 'process_pending_internal_messages', recorder.drain)
    monkeypatch.setattr(subagents, 'get_pending_run', _get_pending_run)

    ctx = {
        'request': object(),
        'form_data': {'model': 'test-model', 'messages': [messages_map['user-root']]},
        'user': user,
        'metadata': {'chat_id': CHAT_ID, 'message_id': reply_id},
        'tasks': {TASKS.FOLLOW_UP_GENERATION: True},
        'event_emitter': recorder.emit,
        'model': {},
        'assistant_message': {'content': 'Recorded reply body.', 'output': []},
    }
    await middleware.background_tasks_handler(ctx)


@pytest.mark.asyncio
async def test_three_recorded_events_same_chat_call_counts(monkeypatch):
    """Headline acceptance: queue / no-queue / cancel-mid-reply on one chat.

    Switch ON (the opt-in the task adds). Expected follow-up small-model
    launches: 0 with a queue at stream end, 1 without a queue, 1 when the
    queued message was cancelled mid-reply.
    """
    queue = RecordedQueue()
    recorder = FollowUpLaunchRecorder()
    cumulative_calls: list[int] = []

    # Event 1: queue present at the stream-end launch point.
    queue.apply(RECORDING_QUEUED)
    await _run_handler(monkeypatch, queue, recorder, reply_id=REPLY_ID_1, setting_enabled=True)
    cumulative_calls.append(len(recorder.calls))
    assert cumulative_calls[0] == 0, 'queued event must skip the follow-up task'
    assert recorder.drain_calls == [REPLY_ID_1], 'the queued message is still answered'
    assert queue.checks[-1] == (CHAT_ID, REPLY_ID_1)

    # The queue drains after turn 1 (the backend answers the held message).
    queue.drain(REPLY_ID_1)

    # Event 2: same chat, no queue -> follow-ups resume (one launch).
    queue.apply(RECORDING_EMPTY)
    await _run_handler(monkeypatch, queue, recorder, reply_id=REPLY_ID_2, setting_enabled=True)
    cumulative_calls.append(len(recorder.calls))
    assert cumulative_calls[1] == 1, 'empty queue must run follow-ups'
    assert recorder.drain_calls == [REPLY_ID_1], 'nothing to drain on the empty turn'
    follow_event = next(e for e in recorder.emitted if e['type'] == 'chat:message:follow_ups')
    assert follow_event['data']['follow_ups'] == [
        'Recorded suggestion A',
        'Recorded suggestion B',
    ]
    assert any(
        upsert[1] == REPLY_ID_2 and upsert[2].get('followUps') == ['Recorded suggestion A', 'Recorded suggestion B']
        for upsert in recorder.upserts
    )

    # Event 3: queue added then cancelled during the reply; at stream end the
    # live queue is empty -> follow-ups run again (one more launch, total 2).
    queue.apply(RECORDING_CANCELLED_MID_REPLY)
    assert pending_at_launch(RECORDING_CANCELLED_MID_REPLY) is False
    await _run_handler(monkeypatch, queue, recorder, reply_id=REPLY_ID_3, setting_enabled=True)
    cumulative_calls.append(len(recorder.calls))
    assert cumulative_calls[2] == 2, 'cancelled queue must restore follow-ups'
    assert recorder.drain_calls == [REPLY_ID_1], 'cancelled queue is not drained'
    assert queue.checks[-1] == (CHAT_ID, REPLY_ID_3)

    # Per-event launch counts the verification recipe asks for:
    #   with queue -> 0, without queue -> 1, cancelled mid-reply -> 1.
    per_event_calls = [
        cumulative_calls[0],
        cumulative_calls[1] - cumulative_calls[0],
        cumulative_calls[2] - cumulative_calls[1],
    ]
    assert per_event_calls == [0, 1, 1]


@pytest.mark.asyncio
async def test_default_off_does_not_add_queue_skip(monkeypatch):
    """With the switch at its default (off), a queued turn keeps the old launch."""
    queue = RecordedQueue()
    recorder = FollowUpLaunchRecorder()
    queue.apply(RECORDING_QUEUED)
    await _run_handler(monkeypatch, queue, recorder, reply_id=REPLY_ID_1, setting_enabled=False)
    assert len(recorder.calls) == 1
    assert recorder.drain_calls == [REPLY_ID_1]


@pytest.mark.asyncio
async def test_global_follow_up_disable_has_top_priority(monkeypatch):
    """The legacy global kill switch suppresses the launch even with switch ON."""
    queue = RecordedQueue()
    recorder = FollowUpLaunchRecorder()
    queue.apply(RECORDING_EMPTY)
    await _run_handler(
        monkeypatch,
        queue,
        recorder,
        reply_id=REPLY_ID_2,
        setting_enabled=True,
        global_enabled=False,
    )
    assert recorder.calls == []
    assert recorder.global_flags == [False]


@pytest.mark.asyncio
async def test_queue_check_uses_live_state_at_launch_not_request_time(monkeypatch):
    """The same reply can see queue=true then false if cancellation lands late."""
    queue = RecordedQueue()
    recorder = FollowUpLaunchRecorder()

    # Simulate the cancellation racing just before the handler's query: the
    # recording's final state wins, proving the decision reads launch-time state.
    queue.apply(RECORDING_QUEUED)
    queue.pending.clear()  # cancellation/deletion committed before launch
    await _run_handler(monkeypatch, queue, recorder, reply_id=REPLY_ID_1, setting_enabled=True)
    assert len(recorder.calls) == 1
    assert recorder.drain_calls == []

"""Verification for validated cancellation reasons (uid496).

Covers the four sequences from the task brief:

1. The Stop click -> POST chat stop with reason ``stop`` -> the Pipe end hook
   sees ``stop`` and cleans up the external task.
2. The Send-now click -> POST chat stop with reason ``send_now`` -> the Pipe
   end hook sees ``send_now`` and checkpoints progress.
3. API cancellation -> the single-task stop endpoint (forged/out-of-vocabulary
   reasons are rejected with 400; an old client without a reason gets the safe
   default ``stop``).
4. Reconnect -> task-id reconciliation after cancellation shows no active
   tasks and a later chat cannot inherit the old reason.

The tests use the real ``open_webui.tasks`` registry/notification machinery and
the real ``generate_function_chat_completion`` Pipe injection path; only the
external long task and the Function module are doubles.
"""

import asyncio
import json
from contextlib import suppress
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from open_webui import functions as functions_mod
from open_webui import tasks
from open_webui.main import (
    stop_task_endpoint,
    stop_tasks_by_chat_id_endpoint,
)
from open_webui.models.chats import Chats as ChatsSingleton
from open_webui.utils import cancel_reason as cr
from open_webui.utils.auth import get_admin_user, get_verified_user
from open_webui.utils.json_codec import JSONCodec

# ---------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------


class ExternalLongTask:
    """A stand-in for the Pipe's external long-running job.

    The Pipe end hook decides the cleanup policy from the validated reason:
    ``stop`` terminates the external job; ``send_now`` checkpoints progress and
    leaves the external work available for the appended question.
    """

    def __init__(self):
        self.gate = asyncio.Event()
        self.terminated = False
        self.progress_saved = False
        self.end_hook_records: list[dict] = []

    async def pipe_end_hook(self, task_id: str, chat_id: str | None = None):
        ctx = cr.PipeCancelContext(task_id=task_id, chat_id=chat_id, message_id='msg-1')
        try:
            await self.gate.wait()
            return 'completed normally'
        except asyncio.CancelledError as exc:
            self.end_hook_records.append(
                {
                    'reason_context': ctx.reason,
                    'reason_helper': cr.get_current_task_cancel_reason(),
                    'reason_exception': exc.args[0] if exc.args else None,
                    'is_stop': ctx.is_stop,
                    'is_send_now': ctx.is_send_now,
                    'cancel_requested': ctx.cancel_requested,
                }
            )
            if ctx.is_send_now:
                self.progress_saved = True
            else:
                self.terminated = True
            raise


class FakeRedis:
    """Minimal Redis surface used by the task stop/cleanup code."""

    def __init__(self):
        self.hashes: dict[str, dict] = {}
        self.published: list[tuple[str, bytes]] = []

    async def hget(self, key: str, field: str):
        return self.hashes.get(key, {}).get(field)

    def pipeline(self, transaction: bool = False):
        return FakePipeline(self)

    async def publish(self, channel: str, payload: bytes):
        self.published.append((channel, payload))
        return 1


class FakePipeline:
    def __init__(self, redis: FakeRedis):
        self.redis = redis

    def _record(self, *args):
        return None

    def set(self, *args, **kwargs):
        return self._record()

    def hset(self, *args, **kwargs):
        return self._record()

    def delete(self, *args, **kwargs):
        return self._record()

    def hdel(self, *args, **kwargs):
        return self._record()

    def sadd(self, *args, **kwargs):
        return self._record()

    def srem(self, *args, **kwargs):
        return self._record()

    def expire(self, *args, **kwargs):
        return self._record()

    async def execute(self):
        return []


async def launch_pipe(chat_id: str, task_id: str, external: ExternalLongTask):
    """Register a real tracked task whose coroutine is the fake Pipe."""
    task_id_out, task = await tasks.create_task(
        None,
        external.pipe_end_hook(task_id, chat_id),
        id=chat_id,
        task_id=task_id,
    )
    await asyncio.sleep(0.05)  # let the Pipe reach its external await
    return task_id_out, task


async def settle_cleanup():
    # The task done-callback schedules cleanup_task as a separate task.
    await asyncio.sleep(0.1)


# ---------------------------------------------------------------------------
# 1. Validation / vocabulary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'raw,expected',
    [
        ('stop', 'stop'),
        ('send_now', 'send_now'),
        ('  stop  ', 'stop'),
        (None, 'stop'),
        ('', 'stop'),
        ('   ', 'stop'),
    ],
)
def test_normalize_accepts_controlled_values_and_safe_default(raw, expected):
    assert cr.normalize_cancel_reason(raw) == expected


@pytest.mark.parametrize(
    'raw', ['STOP', 'Send_Now', 'send-now', 'terminate', 'cancel', 'drop table', 'x' * 64, 123, True, ['stop']]
)
def test_normalize_rejects_forged_or_unknown_values(raw):
    with pytest.raises(cr.InvalidCancelReason):
        cr.normalize_cancel_reason(raw)


def test_registry_is_scoped_to_task_and_cleared():
    cr.set_cancel_reason('task-a', 'send_now')
    assert cr.get_cancel_reason('task-a') == 'send_now'
    assert cr.get_cancel_reason('task-b') == 'stop'  # unknown task -> safe default
    cr.clear_cancel_reason('task-a')
    assert cr.get_cancel_reason('task-a') == 'stop'
    assert cr.PipeCancelContext(task_id='missing').reason == 'stop'


# ---------------------------------------------------------------------------
# 2. The two clicks -> Pipe end hook reason + cleanup policy
# ---------------------------------------------------------------------------


async def test_stop_click_reason_stop_terminates_external_task():
    external = ExternalLongTask()
    tid = 'seq-stop-1'
    _, task = await launch_pipe('chat-stop-1', tid, external)

    result = await tasks.stop_task(None, tid, reason='stop')
    assert result['status'] is True
    assert result['reason'] == 'stop'

    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    await settle_cleanup()

    assert len(external.end_hook_records) == 1
    record = external.end_hook_records[0]
    assert record['reason_context'] == 'stop'
    assert record['reason_helper'] == 'stop'
    assert record['reason_exception'] == 'stop'
    assert record['is_stop'] is True
    assert record['is_send_now'] is False
    assert record['cancel_requested'] is True
    # Stop intent -> the external long task is terminated.
    assert external.terminated is True
    assert external.progress_saved is False
    # Task and its reason are cleaned up (no cross-task reuse).
    assert tid not in tasks.tasks
    assert cr.get_cancel_reason(tid) == 'stop'


async def test_send_now_click_reason_send_now_saves_progress():
    external = ExternalLongTask()
    tid = 'seq-sendnow-1'
    _, task = await launch_pipe('chat-sendnow-1', tid, external)

    result = await tasks.stop_task(None, tid, reason='send_now')
    assert result['reason'] == 'send_now'

    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    await settle_cleanup()

    record = external.end_hook_records[0]
    assert record['reason_context'] == 'send_now'
    assert record['reason_helper'] == 'send_now'
    assert record['reason_exception'] == 'send_now'
    assert record['is_send_now'] is True
    assert record['is_stop'] is False
    # Send-now intent -> progress is checkpointed, external work is not killed
    # by the Pipe's end hook (the new question is appended afterwards).
    assert external.progress_saved is True
    assert external.terminated is False
    assert tid not in tasks.tasks


async def test_old_client_without_reason_keeps_safe_stop_default():
    external = ExternalLongTask()
    tid = 'seq-oldclient-1'
    _, task = await launch_pipe('chat-old-1', tid, external)

    # Old client / internal caller: no reason argument at all.
    result = await tasks.stop_task(None, tid)
    assert result['reason'] == 'stop'

    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    await settle_cleanup()

    assert external.end_hook_records[0]['reason_context'] == 'stop'
    assert external.terminated is True


async def test_forged_reason_is_rejected_and_task_not_cancelled():
    external = ExternalLongTask()
    tid = 'seq-forge-1'
    _, task = await launch_pipe('chat-forge-1', tid, external)

    with pytest.raises(cr.InvalidCancelReason):
        await tasks.stop_task(None, tid, reason='terminate-everything')

    # The forged request must not have cancelled the running Pipe.
    assert not task.done()
    assert external.end_hook_records == []
    assert tid in tasks.tasks

    # Clean up with the controlled default.
    await tasks.stop_task(None, tid, reason='stop')
    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    await settle_cleanup()


async def test_stop_item_tasks_propagates_reason_and_isolates_chats():
    ext_a1 = ExternalLongTask()
    ext_a2 = ExternalLongTask()
    ext_b1 = ExternalLongTask()
    t_a1, task_a1 = await launch_pipe('chat-shared-A', 'item-a1', ext_a1)
    t_a2, task_a2 = await launch_pipe('chat-shared-A', 'item-a2', ext_a2)
    t_b1, task_b1 = await launch_pipe('chat-shared-B', 'item-b1', ext_b1)

    result = await tasks.stop_item_tasks(None, 'chat-shared-A', reason='send_now')
    assert result['reason'] == 'send_now'

    for task in (task_a1, task_a2):
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
    await settle_cleanup()

    assert ext_a1.end_hook_records[0]['reason_context'] == 'send_now'
    assert ext_a2.end_hook_records[0]['reason_context'] == 'send_now'
    assert ext_a1.progress_saved and ext_a2.progress_saved
    # The other chat's task is untouched and cannot inherit chat A's reason.
    assert not task_b1.done()
    assert ext_b1.end_hook_records == []
    assert cr.get_cancel_reason('item-b1') == 'stop'

    await tasks.stop_task(None, t_b1, reason='stop')
    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(task_b1, timeout=5)
    await settle_cleanup()


# ---------------------------------------------------------------------------
# 3. Distributed termination notification (Redis command shape + listener)
# ---------------------------------------------------------------------------


async def test_redis_stop_command_carries_reason_and_listener_applies_it():
    fake_redis = FakeRedis()
    external = ExternalLongTask()
    tid = 'seq-redis-1'
    _, task = await launch_pipe('chat-redis-1', tid, external)

    result = await tasks.stop_task(fake_redis, tid, reason='send_now')
    assert result['reason'] == 'send_now'

    assert len(fake_redis.published) == 1
    channel, payload = fake_redis.published[0]
    assert channel == tasks.REDIS_PUBSUB_CHANNEL
    command = JSONCodec.loads(payload)
    assert command == {'action': 'stop', 'task_id': tid, 'reason': 'send_now'}

    # The owning instance's pubsub listener receives the notification and
    # applies it to the local task.
    tasks.handle_task_command(command)
    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    await settle_cleanup()

    record = external.end_hook_records[0]
    assert record['reason_context'] == 'send_now'
    assert record['reason_exception'] == 'send_now'
    assert external.progress_saved is True


async def test_listener_falls_back_to_default_for_invalid_command_reason():
    external = ExternalLongTask()
    tid = 'seq-redis-bad-1'
    _, task = await launch_pipe('chat-redis-bad-1', tid, external)

    tasks.handle_task_command({'action': 'stop', 'task_id': tid, 'reason': 'forged'})
    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    await settle_cleanup()

    assert external.end_hook_records[0]['reason_context'] == 'stop'
    assert external.terminated is True


def test_handle_task_command_ignores_other_actions_and_unknown_tasks():
    # Must not raise and must not touch the registry.
    tasks.handle_task_command({'action': 'other', 'task_id': 'x', 'reason': 'stop'})
    tasks.handle_task_command({'action': 'stop'})
    tasks.handle_task_command({'action': 'stop', 'task_id': 'never-registered', 'reason': 'send_now'})
    tasks.handle_task_command('not-a-dict')  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Real Pipe injection path (functions.generate_function_chat_completion)
# ---------------------------------------------------------------------------


async def test_real_pipe_receives_live_cancel_context_in_end_hook(monkeypatch):
    tid = 'pipe-inject-tid'
    chat_id = 'pipe-inject-chat'
    external = ExternalLongTask()
    events: list = []

    class FakePipe:
        async def pipe(self, body, __cancel_context__=None):
            events.append(('started', __cancel_context__.task_id if __cancel_context__ else None))
            try:
                await external.gate.wait()
                return 'completed'
            except asyncio.CancelledError:
                events.append(('end', __cancel_context__.reason, __cancel_context__.is_send_now))
                if __cancel_context__.is_send_now:
                    external.progress_saved = True
                else:
                    external.terminated = True
                raise

    async def fake_get_module(request, pipe_id):
        return FakePipe()

    async def fake_get_model(model_id, db=None):
        return None

    async def fake_oauth_token(request, user):
        return None

    monkeypatch.setattr(functions_mod, 'get_function_module_by_id', fake_get_module)
    monkeypatch.setattr(functions_mod.Models, 'get_model_by_id', fake_get_model)
    monkeypatch.setattr(functions_mod, 'get_system_oauth_token', fake_oauth_token)

    request = SimpleNamespace(state=SimpleNamespace(bypass_system_prompt=False))
    user = SimpleNamespace(id='user-1', role='user')
    form_data = {
        'model': 'demo-long-pipe',
        'stream': True,
        'messages': [{'role': 'user', 'content': 'run the long job'}],
        'metadata': {'task_id': tid, 'chat_id': chat_id, 'message_id': 'assistant-1'},
    }

    async def driver():
        response = await functions_mod.generate_function_chat_completion(request, form_data, user, models={})
        async for _chunk in response.body_iterator:
            pass

    _, task = await tasks.create_task(None, driver(), id=chat_id, task_id=tid)
    await asyncio.sleep(0.1)
    assert events[0] == ('started', tid)

    await tasks.stop_task(None, tid, reason='send_now')
    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    await settle_cleanup()

    assert ('end', 'send_now', True) in events
    assert external.progress_saved is True
    assert external.terminated is False


# ---------------------------------------------------------------------------
# 5. HTTP sequences against the real endpoint functions (ASGI, same loop)
# ---------------------------------------------------------------------------


class FakeUser:
    def __init__(self, user_id='user-1', role='user'):
        self.id = user_id
        self.role = role
        self.email = f'{user_id}@example.com'
        self.name = user_id


def make_http_app(monkeypatch, *, chat_accessible: bool = True):
    async def fake_get_accessible(self, id, user, db=None, *, permission='read', chat=None):
        if not chat_accessible:
            return None
        return SimpleNamespace(user_id=user.id, chat={'history': {'messages': {}}})

    async def fake_filter_tasks(self, chat, user_id, task_ids):
        return list(task_ids)

    monkeypatch.setattr(type(ChatsSingleton), 'get_accessible_chat_by_id', fake_get_accessible)
    monkeypatch.setattr(type(ChatsSingleton), 'filter_task_ids_by_user_id', fake_filter_tasks)

    app = FastAPI()
    app.state.redis = None
    app.add_api_route('/api/tasks/stop/{task_id}', stop_task_endpoint, methods=['POST'])
    app.add_api_route(
        '/api/tasks/chat/{chat_id:path}/stop',
        stop_tasks_by_chat_id_endpoint,
        methods=['POST'],
    )
    app.dependency_overrides[get_verified_user] = lambda: FakeUser('user-1')
    app.dependency_overrides[get_admin_user] = lambda: FakeUser('admin-1', role='admin')
    return app


async def post_stop(client, url, payload=None, *, json_body=True):
    if payload is None:
        return await client.post(url)
    if json_body:
        return await client.post(url, json=payload)
    return await client.post(url, content=json.dumps(payload), headers={'Content-Type': 'application/json'})


async def test_http_two_clicks_and_api_cancel_sequences(monkeypatch):
    app = make_http_app(monkeypatch)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
        # --- Sequence A: the Stop button click -> reason stop -------------
        ext_stop = ExternalLongTask()
        await launch_pipe('http-chat-stop', 'http-tid-stop', ext_stop)
        resp = await post_stop(client, '/api/tasks/chat/http-chat-stop/stop', {'reason': 'stop'})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body['reason'] == 'stop'
        await asyncio.sleep(0.15)
        assert ext_stop.end_hook_records[0]['reason_context'] == 'stop'
        assert ext_stop.terminated is True

        # Reconnect reconciliation: the chat now lists no active tasks and the
        # stopped task is gone from the registry.
        assert 'http-tid-stop' not in tasks.tasks

        # --- Sequence B: the Send-now click -> reason send_now -----------
        ext_now = ExternalLongTask()
        await launch_pipe('http-chat-sendnow', 'http-tid-sendnow', ext_now)
        resp = await post_stop(client, '/api/tasks/chat/http-chat-sendnow/stop', {'reason': 'send_now'})
        assert resp.status_code == 200, resp.text
        assert resp.json()['reason'] == 'send_now'
        await asyncio.sleep(0.15)
        assert ext_now.end_hook_records[0]['reason_context'] == 'send_now'
        assert ext_now.progress_saved is True

        # --- Sequence C: direct API cancel on the single-task endpoint ----
        ext_api = ExternalLongTask()
        _, api_task = await launch_pipe('http-chat-api', 'http-tid-api', ext_api)
        resp = await client.post('/api/tasks/stop/http-tid-api', json={'reason': 'stop'})
        assert resp.status_code == 200, resp.text
        assert resp.json()['reason'] == 'stop'
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(api_task, timeout=5)
        await settle_cleanup()
        assert ext_api.end_hook_records[0]['reason_context'] == 'stop'

        # --- Sequence D: reconnect / cross-chat reuse guard --------------
        # A brand-new chat/task after the stops must read only its own default;
        # the send_now reason from chat B never leaks into another chat.
        ext_reconnect = ExternalLongTask()
        _, reconnect_task = await launch_pipe('http-chat-reconnect', 'http-tid-reconnect', ext_reconnect)
        resp = await post_stop(client, '/api/tasks/chat/http-chat-reconnect/stop')  # old client: no body
        assert resp.status_code == 200, resp.text
        assert resp.json()['reason'] == 'stop'
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(reconnect_task, timeout=5)
        await settle_cleanup()
        assert ext_reconnect.end_hook_records[0]['reason_context'] == 'stop'


async def test_http_invalid_reason_is_400_and_does_not_cancel(monkeypatch):
    app = make_http_app(monkeypatch)
    ext = ExternalLongTask()
    _, task = await launch_pipe('http-chat-forge', 'http-tid-forge', ext)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
        resp = await client.post('/api/tasks/chat/http-chat-forge/stop', json={'reason': 'superuser'})
        assert resp.status_code == 400
        assert 'allowed' in resp.json()['detail']
        # Query-string forgery is rejected too.
        resp_q = await client.post('/api/tasks/chat/http-chat-forge/stop?reason=evil')
        assert resp_q.status_code == 400

    assert not task.done()
    assert ext.end_hook_records == []
    await tasks.stop_task(None, 'http-tid-forge', reason='stop')
    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    await settle_cleanup()


async def test_http_query_reason_and_old_client_default(monkeypatch):
    app = make_http_app(monkeypatch)
    ext = ExternalLongTask()
    _, task = await launch_pipe('http-chat-query', 'http-tid-query', ext)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
        resp = await client.post('/api/tasks/chat/http-chat-query/stop?reason=send_now')
        assert resp.status_code == 200, resp.text
        assert resp.json()['reason'] == 'send_now'
    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    await settle_cleanup()
    assert ext.end_hook_records[0]['reason_context'] == 'send_now'


async def test_http_chat_stop_forbidden_for_other_user(monkeypatch):
    app = make_http_app(monkeypatch, chat_accessible=False)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
        resp = await client.post('/api/tasks/chat/someone-elses-chat/stop', json={'reason': 'stop'})
        assert resp.status_code == 404

"""Acceptance tests for channel-webhook @model mentions.

Covers:
1. An enabled webhook mentioning an available model triggers the same reply
   chain (model_response_handler) as a manual mention.
2. Two identical webhook deliveries are deduplicated (stable event identity):
   only one channel message is created, the second delivery returns the same
   message_id with duplicate=True.
3. A model the webhook owner has no access to does not trigger a reply.
4. A webhook with the toggle disabled only posts a plain message (no reply).
5. Model replies / webhook messages cannot loop back into a new reply chain.
"""

import os
import sys
import tempfile

import pytest

_TEST_DATA_DIR = tempfile.mkdtemp(prefix='owui-webhook-test-')
os.environ.setdefault('USE_SLIM_DOCKER', 'true')
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-for-verification-only')
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_TEST_DATA_DIR}/webui.db')
os.environ.setdefault('DATA_DIR', _TEST_DATA_DIR)
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'true')

_BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'backend'))
sys.path.insert(0, _BACKEND_DIR)

import open_webui.routers.channels as channels_router  # noqa: E402
from open_webui.internal.db import get_async_db  # noqa: E402
from open_webui.models.channels import Channels  # noqa: E402
from open_webui.models.messages import Messages  # noqa: E402
from open_webui.models.users import Users  # noqa: E402

OWNER_ID = 'owner-1'
CHANNEL_ID = 'channel-1'
WEBHOOK_ID = 'webhook-1'
ALLOWED_MODEL = 'allowed-model'
FORBIDDEN_MODEL = 'forbidden-model'


class _BackgroundTasks:
    def __init__(self):
        self.tasks = []

    def add_task(self, func, *args, **kwargs):
        self.tasks.append((func, args, kwargs))

    async def run(self):
        for func, args, kwargs in self.tasks:
            await func(*args, **kwargs)


class _FakeAppState:
    def __init__(self):
        class _State:
            pass

        class _App:
            pass

        self.state = _State()
        self.app = _App()
        self.app.state = _State()


def _make_request():
    request = _FakeAppState()
    request.headers = {}
    return request


@pytest.fixture()
async def setup_db(monkeypatch):
    # Channels feature gate.
    async def _fake_config_get(key, default=None, *args, **kwargs):
        if key == 'channels.enable':
            return True
        if key == 'channels.model_response_mode':
            return 'thread'
        return default

    monkeypatch.setattr(channels_router, 'check_channels_access', lambda *a, **k: _await_none())
    monkeypatch.setattr(channels_router.Config, 'get', _fake_config_get)
    # Socket emissions are irrelevant to the reply chain; make them no-ops.
    monkeypatch.setattr(channels_router.sio, 'emit', _async_noop)

    # Reset tables so each test starts from the same fixed IDs.
    async with get_async_db() as db:
        from open_webui.models.channels import Channel, ChannelWebhook, ChannelWebhookEvent
        from open_webui.models.messages import Message
        from open_webui.models.users import User

        for model in (ChannelWebhookEvent, ChannelWebhook, Message, Channel, User):
            await db.execute(model.__table__.delete())
        await db.commit()

    await Users.insert_new_user(
        id=OWNER_ID, name='Owner', email='owner@example.com', role='user', username='owner'
    )

    # Create a group channel (membership-typed, no access-grant machinery needed).
    async with get_async_db() as db:
        from open_webui.models.channels import Channel

        now = 1_700_000_000_000_000_000
        db.add(
            Channel(
                id=CHANNEL_ID,
                user_id=OWNER_ID,
                type='group',
                name='Test Channel',
                is_private=True,
                created_at=now,
                updated_at=now,
            )
        )
        await db.commit()

    yield


async def _await_none():
    return None


async def _async_noop(*args, **kwargs):
    return None


async def _make_webhook(monkeypatch, *, enabled):
    """Insert a webhook row directly and monkeypatch token lookup to return it."""
    async with get_async_db() as db:
        from open_webui.models.channels import ChannelWebhook

        now = 1_700_000_000_000_000_000
        webhook = ChannelWebhook(
            id=WEBHOOK_ID,
            channel_id=CHANNEL_ID,
            user_id=OWNER_ID,
            name='CI Monitor',
            profile_image_url=None,
            token='secret-token',
            last_used_at=None,
            enable_model_mentions=enabled,
            created_at=now,
            updated_at=now,
        )
        db.add(webhook)
        await db.commit()

    async def _fake_get_by_id_and_token(webhook_id, token, db=None):
        return await Channels.get_webhook_by_id(webhook_id, db=db)

    monkeypatch.setattr(Channels, 'get_webhook_by_id_and_token', _fake_get_by_id_and_token)


@pytest.fixture()
def model_mocks(monkeypatch):
    """Record calls into model_response_handler and control model availability."""
    calls = []

    async def _fake_get_all_models(request, user=None):
        return [
            {'id': ALLOWED_MODEL, 'name': 'Allowed Model', 'info': {'id': ALLOWED_MODEL}},
            {'id': FORBIDDEN_MODEL, 'name': 'Forbidden Model', 'info': {'id': FORBIDDEN_MODEL}},
        ]

    async def _fake_get_filtered_models(models, user, db=None):
        # The owner only has access to ALLOWED_MODEL.
        return [m for m in models if m['id'] == ALLOWED_MODEL]

    async def _fake_model_response_handler(request, channel, message, user, db=None, allow_webhook=False):
        calls.append(
            {
                'channel_id': channel.id,
                'message_id': message.id,
                'user_id': user.id,
                'allow_webhook': allow_webhook,
                'mentions': [m for m in channels_router.extract_mentions(message.content) if m['id_type'] == 'M'],
            }
        )
        return True

    monkeypatch.setattr(channels_router, 'get_all_models', _fake_get_all_models)
    monkeypatch.setattr(channels_router, 'get_filtered_models', _fake_get_filtered_models)
    monkeypatch.setattr(channels_router, 'model_response_handler', _fake_model_response_handler)
    return calls


async def _post_webhook(content, form_extra=None):
    form = channels_router.WebhookMessageForm(content=content, **(form_extra or {}))
    background = _BackgroundTasks()
    result = await channels_router.post_webhook_message(
        request=_make_request(),
        webhook_id=WEBHOOK_ID,
        token='secret-token',
        form_data=form,
        background_tasks=background,
    )
    await background.run()
    return result


@pytest.mark.asyncio
async def test_enabled_webhook_mention_triggers_reply_chain(setup_db, monkeypatch, model_mocks):
    await _make_webhook(monkeypatch, enabled=True)

    result = await _post_webhook(f'ping <@M:{ALLOWED_MODEL}|Allowed Model>')

    assert result['success'] is True
    assert 'duplicate' not in result
    assert len(model_mocks) == 1
    assert model_mocks[0]['allow_webhook'] is True
    assert model_mocks[0]['user_id'] == OWNER_ID
    assert model_mocks[0]['mentions'] == [{'id_type': 'M', 'id': ALLOWED_MODEL}]


@pytest.mark.asyncio
async def test_duplicate_delivery_is_idempotent(setup_db, monkeypatch, model_mocks):
    await _make_webhook(monkeypatch, enabled=True)
    content = f'alert <@M:{ALLOWED_MODEL}|Allowed Model>'

    first = await _post_webhook(content)
    second = await _post_webhook(content)

    assert first['message_id'] == second['message_id']
    assert second.get('duplicate') is True

    async with get_async_db() as db:
        stored = await Messages.get_messages_by_channel_id(CHANNEL_ID, db=db)
    assert len(stored) == 1
    # The reply chain ran exactly once despite two deliveries.
    assert len(model_mocks) == 1


@pytest.mark.asyncio
async def test_delivery_with_explicit_event_id_dedupes(setup_db, monkeypatch, model_mocks):
    await _make_webhook(monkeypatch, enabled=True)

    first = await _post_webhook(
        f'first body <@M:{ALLOWED_MODEL}|Allowed Model>', form_extra={'event_id': 'evt-123'}
    )
    # Same event_id, different content — the stable identity still wins.
    second = await _post_webhook('different body', form_extra={'event_id': 'evt-123'})

    assert first['message_id'] == second['message_id']
    assert second.get('duplicate') is True
    assert len(model_mocks) == 1


@pytest.mark.asyncio
async def test_unauthorized_model_does_not_trigger_reply(setup_db, monkeypatch, model_mocks):
    await _make_webhook(monkeypatch, enabled=True)

    result = await _post_webhook(f'hello <@M:{FORBIDDEN_MODEL}|Forbidden Model>')

    assert result['success'] is True
    # Message is posted but no reply chain fires for an unavailable model.
    assert model_mocks == []

    async with get_async_db() as db:
        stored = await Messages.get_messages_by_channel_id(CHANNEL_ID, db=db)
    assert len(stored) == 1
    assert f'<@M:{FORBIDDEN_MODEL}' in stored[0].content


@pytest.mark.asyncio
async def test_disabled_webhook_posts_plain_message_only(setup_db, monkeypatch, model_mocks):
    await _make_webhook(monkeypatch, enabled=False)

    result = await _post_webhook(f'ping <@M:{ALLOWED_MODEL}|Allowed Model>')

    assert result['success'] is True
    assert model_mocks == []

    async with get_async_db() as db:
        stored = await Messages.get_messages_by_channel_id(CHANNEL_ID, db=db)
    assert len(stored) == 1
    assert stored[0].meta == {'webhook': {'id': WEBHOOK_ID}}


@pytest.mark.asyncio
async def test_concurrent_identical_deliveries_dedupe(setup_db, monkeypatch, model_mocks):
    """Two deliveries racing past the existence check are stopped by the PK constraint."""
    import asyncio

    await _make_webhook(monkeypatch, enabled=True)
    content = f'race <@M:{ALLOWED_MODEL}|Allowed Model>'

    results = await asyncio.gather(_post_webhook(content), _post_webhook(content))

    message_ids = {r['message_id'] for r in results}
    assert len(message_ids) == 1
    assert sum(1 for r in results if r.get('duplicate')) == 1

    async with get_async_db() as db:
        stored = await Messages.get_messages_by_channel_id(CHANNEL_ID, db=db)
    assert len(stored) == 1
    assert len(model_mocks) == 1


@pytest.mark.asyncio
async def test_loop_guard_blocks_webhook_and_model_messages(setup_db, monkeypatch):
    """model_response_handler must refuse webhook/model-authored messages."""
    from types import SimpleNamespace

    user = await Users.get_user_by_id(OWNER_ID)
    channel = await Channels.get_channel_by_id(CHANNEL_ID)

    webhook_message = SimpleNamespace(
        id='m-webhook', content='x', meta={'webhook': {'id': WEBHOOK_ID}}
    )
    model_message = SimpleNamespace(id='m-model', content='x', meta={'model_id': ALLOWED_MODEL})

    # Restore the real handler for this test (undo the model_mocks patch).
    monkeypatch.undo()
    monkeypatch.setattr(channels_router, 'check_channels_access', lambda *a, **k: _await_none())

    result_webhook = await channels_router.model_response_handler(
        _make_request(), channel, webhook_message, user
    )
    result_model = await channels_router.model_response_handler(
        _make_request(), channel, model_message, user
    )

    assert result_webhook is None
    assert result_model is None

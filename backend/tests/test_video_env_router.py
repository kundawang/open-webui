"""Router-level checks for env-provisioned video connections: secret boundary, model
selectability and the config update filter.

Run with: uv run pytest backend/tests/test_video_env_router.py
"""

from types import SimpleNamespace

import pytest
from open_webui.models.config import Config
from open_webui.routers.videos import VideosConfig, get_video_config_values, update_config
from open_webui.utils.videos import connections as video_connections
from open_webui.utils.videos.connections import parse_env_video_connections

SECRET = 'sk-env-only-secret'
ADMIN_USER = SimpleNamespace(id='admin-1', role='admin')
NORMAL_USER = SimpleNamespace(id='user-1', role='user')


def _env_entry(**overrides):
    entry = {
        'name': 'Env video backend',
        'type': 'openai',
        'url': 'https://video.env.example.com/v1',
        'key': SECRET,
        'model': 'veo-4',
        'config': {'seconds': 8, 'size': '1280x720'},
    }
    entry.update(overrides)
    return entry


@pytest.fixture
def env_value(monkeypatch):
    def set_value(raw):
        monkeypatch.setattr(video_connections, 'VIDEO_GENERATION_CONNECTIONS', raw)
        try:
            parsed = parse_env_video_connections(raw)
        except (ValueError, TypeError):
            parsed = []
        monkeypatch.setattr(video_connections, 'ENV_VIDEO_CONNECTIONS', parsed)
        return parsed

    return set_value


@pytest.fixture
def no_remote_calls(monkeypatch):
    """The model-listing tests below use explicit model_ids, so no server should ever be contacted."""

    async def fail(*args, **kwargs):
        raise AssertionError('a remote model listing was attempted unexpectedly')

    async def no_groups(*args, **kwargs):
        return []

    monkeypatch.setattr(video_connections, 'get_synced_video_models', fail)
    monkeypatch.setattr(
        'open_webui.models.groups.Groups.get_groups_by_member_id',
        no_groups,
    )


async def test_config_read_redacts_env_keys_but_keeps_persisted_keys(env_value):
    env_value([_env_entry()])
    await Config.upsert(
        {
            'videos.connections': [
                {
                    'id': 'admin-1',
                    'name': 'Admin backend',
                    'type': 'openai',
                    'url': 'https://video.admin.example.com/v1',
                    'key': 'sk-persisted-key',
                    'config': {'enable': True, 'model_ids': ['sora']},
                }
            ]
        }
    )

    values = await get_video_config_values()
    connections = {connection['id']: connection for connection in values['VIDEO_CONNECTIONS']}

    env_id = video_connections.ENV_VIDEO_CONNECTIONS[0]['id']
    assert connections[env_id]['key'] == ''
    assert connections[env_id]['source'] == 'env'
    # The admin-configured connection keeps its key: redaction applies to env entries only.
    assert connections['admin-1']['key'] == 'sk-persisted-key'


async def test_config_update_drops_env_connections_without_persisting_them(env_value):
    parsed = env_value([_env_entry()])
    env_id = parsed[0]['id']

    payload = VideosConfig(
        ENABLE_VIDEO_GENERATION=True,
        VIDEO_GENERATION_DEFAULT_MODEL='',
        VIDEO_CONNECTIONS=[
            # Round-tripped env entry as the GET /config response would send it back (empty key).
            {
                'id': env_id,
                'name': 'Env video backend',
                'type': 'openai',
                'url': 'https://video.env.example.com/v1',
                'key': '',
                'source': 'env',
                'config': {'enable': True, 'model_ids': ['veo-4']},
            },
            {
                'id': 'admin-1',
                'name': 'Admin backend',
                'type': 'openai',
                'url': 'https://video.admin.example.com/v1',
                'key': 'sk-persisted-key',
                'config': {'enable': True, 'model_ids': ['sora']},
            },
        ],
    )

    await update_config(request=None, form_data=payload, user=ADMIN_USER)

    stored = await Config.get('videos.connections')
    assert [connection['id'] for connection in stored] == ['admin-1']
    assert all(connection.get('source') is None for connection in stored)

    # The env connection remains available through the read-side merge, still keyed in memory.
    values = await get_video_config_values()
    ids = {connection['id'] for connection in values['VIDEO_CONNECTIONS']}
    assert ids == {'admin-1', env_id}


async def test_env_connection_models_are_selectable(env_value, no_remote_calls):
    env_value([_env_entry()])

    from open_webui.utils.videos.connections import get_video_models

    models = await get_video_models(request=None, user=NORMAL_USER)
    assert len(models) == 1
    model = models[0]
    # The reference is stable across restarts and resolves to the env connection's model.
    assert model['id'] == f'{video_connections.ENV_VIDEO_CONNECTIONS[0]["id"]}:veo-4'
    assert model['model'] == 'veo-4'
    # The internal connection carries the secret so generation calls can authenticate.
    assert model['connection']['key'] == SECRET
    assert model['connection']['source'] == 'env'


async def test_no_env_configuration_means_no_env_connections_and_persisted_keep_working(
    env_value, no_remote_calls
):
    env_value('')
    await Config.upsert(
        {
            'videos.connections': [
                {
                    'id': 'admin-only',
                    'name': 'Admin backend',
                    'type': 'openai',
                    'url': 'https://video.admin.example.com/v1',
                    'key': 'sk-persisted-key',
                    'config': {
                        'enable': True,
                        'model_ids': ['sora'],
                        'access_grants': [
                            {'principal_type': 'user', 'principal_id': '*', 'permission': 'read'}
                        ],
                    },
                }
            ]
        }
    )

    values = await get_video_config_values()
    assert [connection['id'] for connection in values['VIDEO_CONNECTIONS']] == ['admin-only']

    from open_webui.utils.videos.connections import get_video_models

    models = await get_video_models(request=None, user=NORMAL_USER)
    assert [model['id'] for model in models] == ['admin-only:sora']

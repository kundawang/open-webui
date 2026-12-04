"""Environment-provisioned video connections: parsing, validation, dedupe and secret boundaries.

Run with: uv run pytest backend/tests/test_video_env_connections.py
"""

import logging

import pytest
from open_webui.models.config import Config
from open_webui.utils.videos import connections as video_connections
from open_webui.utils.videos.connections import (
    VIDEO_CONNECTION_ENV_SOURCE,
    bootstrap_env_video_connections,
    get_effective_default_video_model,
    get_effective_video_connections,
    parse_env_video_connections,
    redact_env_video_connection,
)

SECRET = 'sk-super-secret-video-key'


def _entry(**overrides):
    entry = {
        'name': 'Primary video backend',
        'type': 'openai',
        'url': 'https://video.example.com/v1',
        'key': SECRET,
        'model': 'veo-4',
        'config': {'seconds': 8, 'size': '1280x720', 'params': {'quality': 'high'}},
    }
    entry.update(overrides)
    return entry


@pytest.fixture
def env_value(monkeypatch):
    """Point the module-level env snapshot at a test-supplied value."""

    def set_value(raw):
        monkeypatch.setattr(video_connections, 'VIDEO_GENERATION_CONNECTIONS', raw)
        try:
            parsed = parse_env_video_connections(raw)
        except (ValueError, TypeError):
            # The read path treats an invalid value as "no env connections"; the bootstrap tests
            # re-parse the raw value to assert the startup error.
            parsed = []
        monkeypatch.setattr(video_connections, 'ENV_VIDEO_CONNECTIONS', parsed)

    return set_value


def test_parse_builds_a_normalized_connection_with_a_stable_id():
    parsed = parse_env_video_connections([_entry()])
    assert len(parsed) == 1
    connection = parsed[0]

    assert connection['type'] == 'openai'
    assert connection['url'] == 'https://video.example.com/v1'
    assert connection['key'] == SECRET
    assert connection['source'] == VIDEO_CONNECTION_ENV_SOURCE
    assert connection['id'].startswith('env-')
    assert ':' not in connection['id']
    assert connection['config']['model_ids'] == ['veo-4']
    assert connection['config']['seconds'] == 8
    assert connection['config']['size'] == '1280x720'
    assert connection['config']['params'] == {'quality': 'high'}
    # The env bootstrap is deployment-wide: everyone who could use image backends before can use this one.
    assert connection['config']['access_grants'] == [
        {'principal_type': 'user', 'principal_id': '*', 'permission': 'read'}
    ]


def test_connection_id_is_stable_across_parses_and_restarts():
    first = parse_env_video_connections([_entry()])[0]['id']
    second = parse_env_video_connections([_entry()])[0]['id']
    assert first == second


def test_two_different_connections_both_provision():
    parsed = parse_env_video_connections(
        [
            _entry(),
            _entry(
                name='Secondary',
                url='https://video.other.com/v1/',
                key='sk-second',
                model='kling',
                config={'provider': 'openrouter'},
            ),
        ]
    )
    assert [connection['url'] for connection in parsed] == [
        'https://video.example.com/v1',
        'https://video.other.com/v1',
    ]
    assert {connection['id'] for connection in parsed} and len({c['id'] for c in parsed}) == 2


def test_duplicate_type_and_url_is_rejected_even_with_different_keys_or_names():
    with pytest.raises(ValueError, match='duplicates another env connection'):
        parse_env_video_connections(
            [_entry(), _entry(name='Renamed duplicate', key='sk-different')]
        )


def test_invalid_params_are_rejected_at_startup():
    # A non-object params value cannot be normalized.
    with pytest.raises(ValueError, match='additional parameters'):
        parse_env_video_connections([_entry(config={'params': 'not-an-object'})])

    # seconds must be a positive integer.
    with pytest.raises(ValueError, match='Video length'):
        parse_env_video_connections([_entry(config={'seconds': 0})])

    # size must look like WIDTHxHEIGHT.
    with pytest.raises(ValueError, match='Invalid image size'):
        parse_env_video_connections([_entry(config={'size': 'huge'})])

    # Unknown connection types fail validation.
    with pytest.raises(ValueError, match='Unsupported video connection type'):
        parse_env_video_connections([_entry(type='automatic1111')])


def test_malformed_top_level_value_is_rejected_without_leaking_the_key():
    with pytest.raises(ValueError, match='must be a JSON list'):
        parse_env_video_connections({'url': 'https://video.example.com'})

    with pytest.raises(ValueError, match='needs a url'):
        parse_env_video_connections([{'key': SECRET}])


def test_error_messages_never_contain_the_secret(caplog, monkeypatch):
    with pytest.raises(ValueError) as exc_info:
        parse_env_video_connections(
            [_entry(), _entry(name='dup', key=SECRET)]
        )
    assert SECRET not in str(exc_info.value)

    # The import-time fallback logs a key-free warning when the configured value is malformed.
    monkeypatch.setattr(video_connections, 'VIDEO_GENERATION_CONNECTIONS', {'not': 'a list'})
    with caplog.at_level(logging.WARNING):
        result = video_connections.get_env_video_connections()
    assert result == []
    assert all(SECRET not in record.getMessage() for record in caplog.records)


def test_empty_env_value_is_a_noop():
    assert parse_env_video_connections('') == []
    assert parse_env_video_connections(None) == []


def test_effective_connections_merge_env_entries_without_touching_persisted(env_value):
    persisted = [
        {
            'id': 'admin-made',
            'name': 'Admin backend',
            'type': 'openai',
            'url': 'https://video.admin.com/v1',
            'key': 'sk-admin',
            'config': {'enable': True, 'model_ids': ['sora']},
        }
    ]
    env_value([_entry()])

    merged = get_effective_video_connections(persisted)
    assert {connection['id'] for connection in merged} == {
        'admin-made',
        video_connections.ENV_VIDEO_CONNECTIONS[0]['id'],
    }

    # The persisted list itself is never mutated, so env entries cannot reach the config store.
    assert [connection['id'] for connection in persisted] == ['admin-made']


def test_persisted_connection_with_the_same_backend_dedupes_the_env_one(env_value):
    env_value([_entry()])
    persisted = [
        {
            'id': 'admin-made',
            'name': 'Same backend, configured in the UI',
            'type': 'openai',
            'url': 'https://video.example.com/v1/',  # trailing slash is normalized away
            'key': 'sk-admin-override',
            'config': {'enable': True, 'model_ids': ['veo-4']},
        }
    ]

    merged = get_effective_video_connections(persisted)
    assert len(merged) == 1
    assert merged[0]['id'] == 'admin-made'
    assert merged[0]['key'] == 'sk-admin-override'


def test_redaction_strips_only_env_keys():
    env_connection = parse_env_video_connections([_entry()])[0]
    safe = redact_env_video_connection(env_connection)
    assert safe['key'] == ''
    # The original in-memory connection keeps its secret for actual API calls.
    assert env_connection['key'] == SECRET
    # Non-env (persisted/admin) connections are returned untouched.
    persisted = {'id': 'admin-made', 'key': 'sk-admin', 'config': {}}
    assert redact_env_video_connection(persisted) is persisted


def test_default_model_prefers_persisted_then_env(monkeypatch):
    monkeypatch.setattr(video_connections, 'VIDEO_GENERATION_DEFAULT_MODEL', 'env-abc:veo-4')
    assert get_effective_default_video_model('admin-made:sora') == 'admin-made:sora'
    assert get_effective_default_video_model('') == 'env-abc:veo-4'
    assert get_effective_default_video_model(None) == 'env-abc:veo-4'

    monkeypatch.setattr(video_connections, 'VIDEO_GENERATION_DEFAULT_MODEL', '')
    assert get_effective_default_video_model('') == ''


async def test_bootstrap_is_idempotent_across_two_restarts_and_writes_nothing(env_value):
    env_value([_entry(), _entry(url='https://video.other.com/v1', key='sk-second', model='kling')])

    first = await bootstrap_env_video_connections()
    # Simulate a second startup against the same environment.
    second = await bootstrap_env_video_connections()

    assert [connection['id'] for connection in first] == [connection['id'] for connection in second]
    assert len(second) == 2

    # Nothing env-derived is ever persisted: the connections key stays absent and no default is stored.
    assert await Config.get('videos.connections') is None
    assert not await Config.get('video_generation.default_model')

    # And the effective list is still the two env connections on both "boots".
    merged_first = get_effective_video_connections(await Config.get('videos.connections'))
    merged_second = get_effective_video_connections(await Config.get('videos.connections'))
    assert merged_first == merged_second == second


async def test_bootstrap_rejects_invalid_env_configuration(env_value):
    env_value({'not': 'a list'})
    with pytest.raises(ValueError, match='must be a JSON list'):
        await bootstrap_env_video_connections()


async def test_bootstrap_reports_unset_and_unparseable_values_distinctly(env_value):
    env_value('')
    assert await bootstrap_env_video_connections() == []

    # None is what config.py stores when the env value failed to parse as JSON.
    env_value(None)
    with pytest.raises(ValueError, match='not valid JSON'):
        await bootstrap_env_video_connections()


async def test_startup_hook_logs_invalid_config_but_does_not_raise(env_value, caplog):
    env_value([_entry(config={'seconds': -4})])
    with caplog.at_level(logging.ERROR):
        await video_connections.bootstrap_env_video_config()
    assert any('Invalid VIDEO_GENERATION_CONNECTIONS' in record.getMessage() for record in caplog.records)
    assert all(SECRET not in record.getMessage() for record in caplog.records)

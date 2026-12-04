"""Video connections: the configured backends that built-in video generation runs on.

A connection is one OpenAI compatible server with a video API (``/videos``), such as LiteLLM,
OpenAI or OpenRouter, or a ComfyUI server running the admin's video workflow, with the video models it
exposes. Users pick a model by its reference,
``{connection_id}:{model_id}``, and only see models their access grants allow.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from typing import Any

from aiocache import cached
from fastapi import HTTPException, Request
from open_webui.config import VIDEO_GENERATION_CONNECTIONS, VIDEO_GENERATION_DEFAULT_MODEL
from open_webui.constants import ERROR_MESSAGES
from open_webui.env import AIOHTTP_CLIENT_SESSION_SSL, MODELS_CACHE_TTL
from open_webui.models.config import Config
from open_webui.models.groups import Groups
from open_webui.models.users import UserModel
from open_webui.utils.access_control import has_connection_access
from open_webui.utils.headers import get_headers_and_cookies
from open_webui.utils.images.connections import (
    IMAGE_CONNECTION_AUTH_TYPES,
    _json_object,
    _size,
    _workflow,
    _workflow_nodes,
    get_image_model_ref,
    get_openai_connection_models,
    get_requested_model,
)
from open_webui.utils.session_pool import get_session

log = logging.getLogger(__name__)

VIDEO_CONNECTIONS_CONFIG_KEY = 'videos.connections'
VIDEO_GENERATION_DEFAULT_MODEL_CONFIG_KEY = 'video_generation.default_model'

# Marks a connection provisioned from the environment rather than the config store. Its key lives
# only in the process environment, so it must never be written back or shown in a config response.
VIDEO_CONNECTION_ENV_SOURCE = 'env'

VIDEO_CONNECTION_TYPES = ('openai', 'comfyui')
VIDEO_CONNECTION_AUTH_TYPES = IMAGE_CONNECTION_AUTH_TYPES

# Like chat model connections: '' is the OpenAI video API (OpenAI, LiteLLM); OpenRouter has its own.
VIDEO_CONNECTION_PROVIDERS = ('', 'openrouter')


def get_video_connection_provider(connection: dict) -> str:
    """The API a connection speaks: the admin's choice, else OpenRouter when the URL is OpenRouter's."""
    provider = (connection.get('config') or {}).get('provider') or ''
    if not provider and 'openrouter.ai' in (connection.get('url') or ''):
        return 'openrouter'
    return provider


def normalize_video_connection(connection: dict[str, Any]) -> dict[str, Any]:
    """Validate a video connection and fill in defaults. Raises ValueError on invalid input."""
    connection_type = str(connection.get('type') or 'openai')
    if connection_type not in VIDEO_CONNECTION_TYPES:
        raise ValueError(f'Unsupported video connection type: {connection_type}')

    connection_id = str(connection.get('id') or uuid.uuid4())
    if ':' in connection_id:
        raise ValueError('Video connection IDs cannot contain ":"')

    config = connection.get('config') or {}

    model_ids = []
    for model_id in config.get('model_ids') or []:
        model_id = str(model_id).strip()
        if model_id and model_id not in model_ids:
            model_ids.append(model_id)

    auth_type = str(config.get('auth_type') or 'bearer')
    if auth_type not in VIDEO_CONNECTION_AUTH_TYPES:
        raise ValueError(f'Unsupported auth type: {auth_type}')
    if connection_type != 'openai' and auth_type not in ('none', 'bearer'):
        raise ValueError(f'{connection_type} connections support no auth or a key')

    provider = str(config.get('provider') or '') if connection_type == 'openai' else ''
    if provider not in VIDEO_CONNECTION_PROVIDERS:
        raise ValueError(f'Unsupported video provider: {provider}')

    seconds = config.get('seconds')
    if seconds not in (None, ''):
        seconds = int(seconds)
        if seconds <= 0:
            raise ValueError('Video length must be a positive number of seconds (e.g. 8)')
    else:
        seconds = None

    fps = config.get('fps')
    if fps not in (None, ''):
        fps = float(fps)
        if fps <= 0:
            raise ValueError('Frame rate must be a positive number of frames per second (e.g. 24)')
    else:
        fps = None

    return {
        'id': connection_id,
        'name': str(connection.get('name') or '').strip() or connection_type,
        'type': connection_type,
        'url': str(connection.get('url') or '').strip().rstrip('/'),
        'key': str(connection.get('key') or ''),
        'config': {
            'enable': bool(config.get('enable', True)),
            'model_ids': model_ids,
            'access_grants': list(config.get('access_grants') or []),
            'provider': provider,
            'auth_type': auth_type,
            'headers': _json_object(config.get('headers'), 'headers'),
            'size': _size(config.get('size')),
            'seconds': seconds,
            'api_version': str(config.get('api_version') or ''),
            'params': _json_object(config.get('params'), 'additional parameters'),
            'workflow': _workflow(config.get('workflow'), 'ComfyUI workflow'),
            'nodes': _workflow_nodes(config.get('nodes')),
            'fps': fps,
        },
    }


async def get_video_connection_models(request: Request, connection: dict, user: UserModel | None = None) -> list[dict]:
    """The models a connection serves, with video models marked (``video``). OpenRouter lists its video
    models on their own at ``/videos/models``; other servers list everything at ``/models``, and LiteLLM
    marks which ones make video. ComfyUI offers the models its workflow's model node can load."""
    if connection.get('type') == 'comfyui':
        from open_webui.routers.images import get_comfyui_connection_models

        return [{**model, 'video': True} for model in await get_comfyui_connection_models(connection)]

    if get_video_connection_provider(connection) != 'openrouter':
        return await get_openai_connection_models(request, connection, user)

    from open_webui.routers.images import raise_for_provider_status

    headers, cookies = await get_headers_and_cookies(
        request, connection['url'], connection.get('key'), connection.get('config') or {}, user=user
    )
    session = await get_session()
    async with session.get(
        url=f'{connection["url"]}/videos/models', headers=headers, cookies=cookies, ssl=AIOHTTP_CLIENT_SESSION_SSL
    ) as r:
        await raise_for_provider_status(r)
        res = await r.json(content_type=None)

    entries = res.get('data') if isinstance(res, dict) else res
    return [
        {'id': entry['id'], 'name': entry.get('name') or entry['id'], 'video': True}
        for entry in entries or []
        if isinstance(entry, dict) and entry.get('id')
    ]


@cached(
    ttl=MODELS_CACHE_TTL,
    key_builder=lambda _func, request, connection, user=None: (
        f'video_connection_models_{connection["id"]}_{user.id}'
        if user
        else f'video_connection_models_{connection["id"]}'
    ),
)
async def get_synced_video_models(request: Request, connection: dict, user: UserModel | None = None) -> list[dict]:
    """The video models a connection with no model IDs offers, listed live so new ones appear on their own.
    Servers that do not label video models (plain OpenAI) offer their default model."""
    try:
        models = await get_video_connection_models(request, connection, user)
    except Exception as e:
        log.warning('Could not list video models from %s: %s', connection.get('url'), e)
        return []

    if not any('video' in model for model in models):
        return [{'id': ''}]
    return [model for model in models if model['video']]


async def get_video_models(request: Request, user: UserModel, *, bypass_access: bool = False) -> list[dict]:
    """Video models the user may use, across enabled connections. Each carries its connection for internal use.

    A connection without model IDs offers every video model the server labels (LiteLLM), else its default
    model, or for ComfyUI the model its workflow sets.
    """
    connections = get_effective_video_connections(await Config.get(VIDEO_CONNECTIONS_CONFIG_KEY))
    user_group_ids = {group.id for group in await Groups.get_groups_by_member_id(user.id, include_inherited=True)}

    models = []
    for connection in connections:
        config = connection.get('config') or {}
        if not config.get('enable', True):
            continue
        if not bypass_access and not await has_connection_access(user, connection, user_group_ids):
            continue

        if config.get('model_ids'):
            entries = [{'id': model_id} for model_id in config['model_ids']]
        elif connection.get('type') == 'comfyui':
            entries = [{'id': ''}]
        else:
            entries = await get_synced_video_models(request, connection, user)

        for entry in entries:
            model_id = entry['id']
            models.append(
                {
                    'id': get_image_model_ref(connection['id'], model_id),
                    'name': model_id or connection.get('name') or connection['id'],
                    'model': model_id,
                    'connection_id': connection['id'],
                    'connection_name': connection.get('name') or connection['id'],
                    'connection': connection,
                }
            )
    return models


def get_requested_video_model(metadata: dict | None) -> str | None:
    return get_requested_model(metadata, 'video_generation', 'videoModelId')


async def resolve_video_model(
    request: Request,
    user: UserModel,
    model: str | None = None,
    *,
    strict: bool = False,
) -> tuple[dict, str]:
    """Pick the connection and model to run a request on.

    Order: the requested model (a reference or a bare model id), then the admin's default, then the
    first model the user can use. A requested model the user cannot use falls back to the default
    unless ``strict`` is set, as on the direct API route.
    """
    models = await get_video_models(request, user)

    def find(value: str | None) -> dict | None:
        if not value:
            return None
        return next((m for m in models if m['id'] == value), None) or next(
            (m for m in models if m['model'] == value), None
        )

    if model:
        requested = find(model)
        if requested:
            return requested['connection'], requested['model']
        if strict:
            raise HTTPException(status_code=400, detail=f'Video model "{model}" was not found')
        log.debug('Video model %s is not available to %s; using the default', model, user.id)

    default = find(
        get_effective_default_video_model(await Config.get(VIDEO_GENERATION_DEFAULT_MODEL_CONFIG_KEY))
    )
    if default:
        return default['connection'], default['model']

    if models:
        return models[0]['connection'], models[0]['model']

    raise HTTPException(status_code=400, detail=ERROR_MESSAGES.DEFAULT('No video model is available'))


# Environment-provisioned connections


def _env_connection_id(connection_type: str, url: str) -> str:
    """A stable, colon-free id for an env connection, so its model references survive restarts."""
    digest = hashlib.sha256(f'{connection_type}\n{url}'.encode()).hexdigest()[:16]
    return f'env-{digest}'


def _env_default_grants() -> list[dict]:
    from open_webui.utils.images.connections import PUBLIC_ACCESS_GRANTS

    # Env connections serve the whole deployment, as the legacy image migration granted.
    return [dict(grant) for grant in PUBLIC_ACCESS_GRANTS]


def parse_env_video_connections(raw: Any) -> list[dict]:
    """Validate the ``VIDEO_GENERATION_CONNECTIONS`` value into normalized video connections.

    Raises ValueError with a message that never contains a key. The parsed key stays on the
    returned connection only; callers keep it out of the config store and config responses.
    """
    if raw in (None, ''):
        return []
    if not isinstance(raw, list):
        raise ValueError('VIDEO_GENERATION_CONNECTIONS must be a JSON list of connections')

    connections = []
    seen_urls: set[tuple[str, str]] = set()
    for index, entry in enumerate(raw):
        label = f'VIDEO_GENERATION_CONNECTIONS[{index}]'
        if not isinstance(entry, dict):
            raise ValueError(f'{label} must be a connection object')
        url = str(entry.get('url') or '').strip()
        if not url:
            raise ValueError(f'{label} needs a url')
        connection_type = str(entry.get('type') or 'openai')

        # normalize_video_connection raises the detailed, key-free validation errors
        # (bad type, auth type, provider, seconds, fps, size, params, ...).
        connection = normalize_video_connection(
            {
                'id': _env_connection_id(connection_type, url),
                'name': entry.get('name') or '',
                'type': connection_type,
                'url': url,
                'key': entry.get('key') or '',
                'config': {
                    **(entry.get('config') if isinstance(entry.get('config'), dict) else {}),
                    # A model list given flat on the entry (``model``/``model_ids``) is honored too.
                    'model_ids': (entry.get('config') or {}).get('model_ids')
                    or entry.get('model_ids')
                    or ([entry['model']] if entry.get('model') else []),
                    'access_grants': (entry.get('config') or {}).get('access_grants')
                    or _env_default_grants(),
                },
            }
        )
        connection['source'] = VIDEO_CONNECTION_ENV_SOURCE

        dedupe_key = (connection['type'], connection['url'])
        if dedupe_key in seen_urls:
            raise ValueError(f'{label} duplicates another env connection with the same type and url')
        seen_urls.add(dedupe_key)
        connections.append(connection)
    return connections


def get_env_video_connections() -> list[dict]:
    """The env-provisioned connections, validated once at import time.

    A malformed value logs a key-free warning and yields no connections rather than taking the
    deployment down; startup validation re-raises it so the failure is visible in the boot log.
    """
    try:
        return parse_env_video_connections(VIDEO_GENERATION_CONNECTIONS)
    except (ValueError, TypeError) as e:
        log.warning('Ignoring VIDEO_GENERATION_CONNECTIONS: %s', e)
        return []


ENV_VIDEO_CONNECTIONS = get_env_video_connections()


def get_effective_video_connections(persisted: list[dict] | None) -> list[dict]:
    """Persisted connections with the env-provisioned ones merged in, deduped by type and url.

    A persisted connection with the same type and url wins: an admin who set the backend up in
    the UI keeps their entry, and the env one is not duplicated. Env ids are never injected into
    the persisted list, so nothing here reaches the config store.
    """
    persisted = list(persisted or [])
    persisted_backends = {
        (str(connection.get('type') or 'openai'), str(connection.get('url') or '').rstrip('/'))
        for connection in persisted
    }
    merged = list(persisted)
    for connection in ENV_VIDEO_CONNECTIONS:
        if (connection['type'], connection['url']) in persisted_backends:
            continue
        merged.append(connection)
    return merged


def redact_env_video_connection(connection: dict) -> dict:
    """A copy of a connection safe for a config response: env keys are never exposed."""
    if connection.get('source') != VIDEO_CONNECTION_ENV_SOURCE:
        return connection
    safe = dict(connection)
    safe['key'] = ''
    return safe


def get_effective_default_video_model(persisted_default: str | None) -> str:
    """The admin-set default model, else the env one. Whether the reference resolves is left to
    the caller's model lookup, which silently falls back when it does not exist."""
    return str(persisted_default or '').strip() or (VIDEO_GENERATION_DEFAULT_MODEL or '').strip()


async def bootstrap_env_video_connections() -> list[dict]:
    """Validate the env video configuration at startup and report the provisioned connections.

    Idempotent and write-free: env connections are merged on read, so restarting twice yields the
    same effective list without persisting anything or duplicating entries. Raises ValueError on a
    malformed ``VIDEO_GENERATION_CONNECTIONS`` so boot logs show the configuration error.
    """
    if VIDEO_GENERATION_CONNECTIONS is None:
        raise ValueError('VIDEO_GENERATION_CONNECTIONS is not valid JSON (expected a list of connections)')
    if VIDEO_GENERATION_CONNECTIONS == '':
        return []
    connections = parse_env_video_connections(VIDEO_GENERATION_CONNECTIONS)
    if connections:
        log.info(
            'Provisioning %d video connection(s) from the environment: %s',
            len(connections),
            ', '.join(f'{connection["type"]}:{connection["url"]}' for connection in connections),
        )
    return connections


async def bootstrap_env_video_config() -> None:
    """Startup hook: surface an invalid env video configuration without taking the server down.

    Validation errors carry no secrets; the failing value is skipped at read time anyway, so the
    rest of the deployment keeps booting while the operator gets a clear boot-log error.
    """
    try:
        await bootstrap_env_video_connections()
    except (ValueError, TypeError) as e:
        log.error('Invalid VIDEO_GENERATION_CONNECTIONS configuration: %s', e)

"""Provider profiles and protocol adaptation for Bridge Realtime calls.

The OpenAI and Azure paths keep their original wire behaviour exactly. The
ElevenLabs OpenAI-compatible Realtime endpoint (``wss://api.elevenlabs.io/v1/convai/realtime``)
differs in three controlled ways that this module centralises:

* authentication uses the ``xi-api-key`` handshake header instead of
  ``Authorization: Bearer`` / ``api-key``;
* the session model is carried in ``session.update`` and the provider's
  semantic VAD owns turn taking and creates its own responses
  (``auto_answer``), so the Bridge must not re-request the transcript turn
  with a conflicting ``response.create``;
* the handshake and the live stream can carry unrelated lifecycle events and
  the provider can answer a ``conversation.item.delete`` for a segment it no
  longer knows about with a non-fatal deletion error.

Nothing in this module logs credentials or event payloads.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode, urlsplit, urlunsplit

log = logging.getLogger(__name__)

PROVIDER_OPENAI = 'openai'
PROVIDER_AZURE = 'azure'
PROVIDER_ELEVENLABS = 'elevenlabs'

AUTH_API_KEY = 'api_key'
AUTH_ENTRA_ID = 'microsoft_entra_id'

# ElevenLabs' OpenAI-compatible Realtime transport and its documented VAD.
ELEVENLABS_DEFAULT_BASE_URL = 'https://api.elevenlabs.io/v1/convai'
OPENAI_DEFAULT_BASE_URL = 'https://api.openai.com/v1'
ELEVENLABS_DEFAULT_VAD = {'type': 'semantic_vad', 'eagerness': 'medium'}

# OpenAI Bridge sessions deliberately wait for the client to request a response
# after the final transcript is persisted.
OPENAI_BRIDGE_VAD = {
    'type': 'server_vad',
    # The client pauses playback until speech is confirmed.
    'interrupt_response': False,
    # The Bridge emits response.create itself once the user message is saved.
    'create_response': False,
}

# Error codes that mean a requested item deletion targeted something the
# provider has already dropped. The call can continue exactly as if the delete
# had succeeded.
IGNORABLE_DELETE_CODES = frozenset(
    {
        'item_not_found',
        'conversation_item_not_found',
        'conversation_item_delete_failed',
        'item_already_deleted',
        'no_such_item',
        'not_found',
    }
)


@dataclass(frozen=True)
class ProviderProfile:
    """Static, provider-specific wire behaviour."""

    name: str
    label: str
    auth_style: str  # 'bearer' | 'azure_api_key' | 'xi_api_key'
    # The provider drives VAD-triggered responses itself. The Bridge's
    # transcript-triggered response.create must be suppressed for this profile.
    auto_answer: bool = False
    # The model is sent as the ?model= query parameter (OpenAI/Azure).
    model_query: bool = True
    # The model must also (or instead) be carried inside session.update.
    include_model_in_session: bool = False
    default_turn_detection: Mapping[str, Any] | None = None
    # Forward provider events whose types do not match the OpenAI prefixes too.
    forward_all_events: bool = False
    ignore_delete_errors: bool = False


PROFILES: Mapping[str, ProviderProfile] = {
    PROVIDER_OPENAI: ProviderProfile(
        name=PROVIDER_OPENAI,
        label='OpenAI / compatible',
        auth_style='bearer',
        auto_answer=False,
        model_query=True,
        include_model_in_session=False,
        default_turn_detection=OPENAI_BRIDGE_VAD,
        forward_all_events=False,
        ignore_delete_errors=False,
    ),
    PROVIDER_AZURE: ProviderProfile(
        name=PROVIDER_AZURE,
        label='Azure OpenAI',
        auth_style='azure_api_key',
        auto_answer=False,
        model_query=True,
        include_model_in_session=False,
        default_turn_detection=OPENAI_BRIDGE_VAD,
        forward_all_events=False,
        ignore_delete_errors=False,
    ),
    PROVIDER_ELEVENLABS: ProviderProfile(
        name=PROVIDER_ELEVENLABS,
        label='ElevenLabs Realtime',
        auth_style='xi_api_key',
        auto_answer=True,
        model_query=False,
        include_model_in_session=True,
        default_turn_detection=ELEVENLABS_DEFAULT_VAD,
        forward_all_events=True,
        ignore_delete_errors=True,
    ),
}


def get_provider(name: str | None) -> ProviderProfile:
    """Return the profile for a configured provider, or raise ValueError."""
    provider = (name or PROVIDER_OPENAI).strip().lower()
    profile = PROFILES.get(provider)
    if profile is None:
        raise ValueError(
            f"Unsupported Realtime provider '{provider}'. Supported providers: {', '.join(sorted(PROFILES))}."
        )
    return profile


def validate_auth_combo(provider: ProviderProfile, auth_type: str | None) -> None:
    """Validate the provider/authentication combination, preserving old errors."""
    auth = (auth_type or AUTH_API_KEY).strip().lower()
    if auth not in {AUTH_API_KEY, AUTH_ENTRA_ID}:
        raise ValueError('Unsupported Realtime authentication method')
    if auth == AUTH_ENTRA_ID and provider.name != PROVIDER_AZURE:
        raise ValueError('Microsoft Entra ID requires the Azure OpenAI Realtime provider')


def parse_base_url(base_url: str | None) -> Any:
    """Validate the configured API base URL.

    Mirrors the historical checks: http(s) only, a host is required and
    credentials/query/fragment are rejected; a bad port raises ValueError.
    """
    try:
        url = urlsplit(base_url or '')
        valid_url = (
            url.scheme in {'http', 'https'}
            and url.hostname
            and not (url.username or url.password or url.query or url.fragment)
        )
        url.port  # Validate a supplied port before opening the connection.
    except ValueError:
        valid_url = False
    if not valid_url:
        raise ValueError('Invalid Realtime provider URL')
    return url


def resolve_base_url(profile: ProviderProfile, base_url: str | None) -> str:
    """Apply provider defaults when the shared OpenAI-shaped URL is untouched."""
    base = (base_url or '').strip()
    if profile.name == PROVIDER_ELEVENLABS and (
        not base or base.rstrip('/') in {OPENAI_DEFAULT_BASE_URL, 'http://api.openai.com/v1'}
    ):
        return ELEVENLABS_DEFAULT_BASE_URL
    return base


def build_ws_url(profile: ProviderProfile, base_url: str | None, model: str) -> str:
    """Build the upstream WebSocket URL for a provider profile."""
    if not model:
        raise ValueError('Configure the Realtime model')
    url = parse_base_url(resolve_base_url(profile, base_url))
    query = urlencode({'model': model}) if profile.model_query else ''
    return urlunsplit(
        (
            'wss' if url.scheme == 'https' else 'ws',
            url.netloc,
            url.path.rstrip('/') + '/realtime',
            query,
            '',
        )
    )


def build_api_key_headers(profile: ProviderProfile, key: str | None) -> dict[str, str]:
    """Build the handshake authentication headers for an API key."""
    if not key:
        raise ValueError('Configure the Realtime API key')
    if profile.auth_style == 'bearer':
        return {'Authorization': f'Bearer {key}'}
    if profile.auth_style == 'azure_api_key':
        return {'api-key': key}
    if profile.auth_style == 'xi_api_key':
        # ElevenLabs rejects Authorization bearer credentials on its APIs; the
        # workspace key is presented with the dedicated header.
        return {'xi-api-key': key}
    raise ValueError('Unsupported Realtime authentication header')


def build_session_update(
    *,
    profile: ProviderProfile,
    model: str,
    voice: str,
    transcription_model: str,
    instructions: str,
    tools: list[dict[str, Any]],
    input_params: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build the ``session.update`` event for a provider profile.

    The OpenAI/Azure payload is unchanged from the Bridge's original shape,
    including admin ``input_params`` being merged into ``audio.input``.
    ElevenLabs additionally receives the model on the session and the
    provider-native semantic VAD configuration.
    """
    input_config: dict[str, Any] = {
        'format': {'type': 'audio/pcm', 'rate': 24000},
        'transcription': {'model': transcription_model},
    }
    if profile.default_turn_detection is not None:
        input_config['turn_detection'] = dict(profile.default_turn_detection)
    # Admin overrides (e.g. a custom VAD or noise reduction) merge last.
    if input_params:
        input_config.update(dict(input_params))

    session: dict[str, Any] = {
        'type': 'realtime',
        'output_modalities': ['audio'],
        'instructions': instructions,
        'audio': {
            'input': input_config,
            'output': {'format': {'type': 'audio/pcm', 'rate': 24000}, 'voice': voice},
        },
        'tools': tools,
        'tool_choice': 'auto',
    }
    if profile.include_model_in_session:
        # Insert the model first for readability; wire semantics are unaffected.
        session = {'model': model, **session}
    return {'type': 'session.update', 'session': session}


async def receive_until_event(upstream: Any, wanted_type: str) -> dict[str, Any]:
    """Read upstream JSON events until ``wanted_type`` arrives.

    Unrelated events are tolerated and only logged at debug level; recordings of
    compatible providers insert extra lifecycle events (for example a warm-up
    notice or a duplicate state event) before ``session.updated``. An upstream
    ``error`` during the handshake is fatal because no usable session exists.
    """
    while True:
        event = await upstream.receive_json()
        if not isinstance(event, dict):
            raise ValueError('Invalid provider handshake event')
        kind = event.get('type')
        if kind == wanted_type:
            return event
        if kind == 'error':
            raise ValueError('Voice provider rejected the session configuration')
        log.debug('Realtime handshake: tolerating unrelated event type=%s', kind)


def _error_fields(event: Mapping[str, Any]) -> tuple[str, str, Any]:
    error = event.get('error')
    code = ''
    message = ''
    item_id = None
    if isinstance(error, Mapping):
        code = str(error.get('code') or error.get('type') or '')
        message = str(error.get('message') or '')
        item_id = error.get('item_id')
    code = str(event.get('code') or code or '')
    message = str(event.get('message') or message or '')
    if item_id is None:
        item_id = event.get('item_id')
    return code.strip().lower(), message.strip().lower(), item_id


def classify_provider_error(
    profile: ProviderProfile | None,
    event: Mapping[str, Any],
    deleted_item_ids: Collection[str] = (),
) -> str:
    """Decide how the relay should treat an upstream ``error`` event.

    Returns one of ``'cancel_inactive'`` (an explicit cancellation that already
    completed), ``'ignorable_delete'`` (a deletion of an unknown/gone item),
    or ``'fatal'`` (the call must fail with a safe message).
    """
    code, message, item_id = _error_fields(event)
    if code == 'response_cancel_not_active':
        return 'cancel_inactive'
    if profile is not None and profile.ignore_delete_errors:
        if code in IGNORABLE_DELETE_CODES:
            return 'ignorable_delete'
        if item_id and item_id in set(deleted_item_ids):
            return 'ignorable_delete'
        if 'delete' in message and (
            'not found' in message or 'does not exist' in message or 'already deleted' in message
        ):
            return 'ignorable_delete'
    return 'fatal'


def redact_secret(text: str, secrets: Collection[str]) -> str:
    """Replace configured secrets in text before it is logged or forwarded."""
    redacted = text
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, '***redacted***')
    return redacted

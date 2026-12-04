"""Unit and transport tests for the ElevenLabs Realtime provider adaptation.

The mock upstream is a real aiohttp WebSocket server replaying the recorded
handshake, so the test verifies the actual handshake headers on the wire, the
built session.update payload, tolerance of interleaved events, and that the
secret never reaches logs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-uid528-provider-tests')

FIXTURES_DIR = Path(__file__).resolve().parent / 'fixtures'

from open_webui.routers.audio.realtime import _get_realtime_connection  # noqa: E402
from open_webui.routers.audio.realtime_providers import (  # noqa: E402
    PROVIDER_AZURE,
    PROVIDER_ELEVENLABS,
    PROVIDER_OPENAI,
    build_api_key_headers,
    build_session_update,
    build_ws_url,
    classify_provider_error,
    get_provider,
    parse_base_url,
    receive_until_event,
    redact_secret,
    resolve_base_url,
    validate_auth_combo,
)


def load_handshake() -> dict:
    return json.loads((FIXTURES_DIR / 'elevenlabs_handshake.json').read_text(encoding='utf-8'))


# ---------------------------------------------------------------------------
# Profile / URL / header / session construction
# ---------------------------------------------------------------------------


def test_openai_profile_matches_original_wire_contract():
    profile = get_provider(PROVIDER_OPENAI)
    assert profile.auto_answer is False
    assert profile.model_query is True
    assert profile.include_model_in_session is False
    assert build_ws_url(profile, 'https://api.openai.com/v1', 'gpt-realtime') == (
        'wss://api.openai.com/v1/realtime?model=gpt-realtime'
    )
    assert build_api_key_headers(profile, 'sk-secret') == {'Authorization': 'Bearer sk-secret'}
    session = build_session_update(
        profile=profile,
        model='gpt-realtime-2.1-mini',
        voice='marin',
        transcription_model='gpt-transcribe',
        instructions='inst',
        tools=[{'type': 'function'}],
        input_params=None,
    )
    assert session == {
        'type': 'session.update',
        'session': {
            'type': 'realtime',
            'output_modalities': ['audio'],
            'instructions': 'inst',
            'audio': {
                'input': {
                    'format': {'type': 'audio/pcm', 'rate': 24000},
                    'transcription': {'model': 'gpt-transcribe'},
                    'turn_detection': {
                        'type': 'server_vad',
                        'interrupt_response': False,
                        'create_response': False,
                    },
                },
                'output': {'format': {'type': 'audio/pcm', 'rate': 24000}, 'voice': 'marin'},
            },
            'tools': [{'type': 'function'}],
            'tool_choice': 'auto',
        },
    }


def test_azure_profile_uses_api_key_header_and_unchanged_url():
    profile = get_provider(PROVIDER_AZURE)
    assert build_ws_url(profile, 'https://r.openai.azure.com/openai/v1', 'dep') == (
        'wss://r.openai.azure.com/openai/v1/realtime?model=dep'
    )
    assert build_api_key_headers(profile, 'az-key') == {'api-key': 'az-key'}
    validate_auth_combo(profile, 'microsoft_entra_id')  # Azure alone allows Entra


def test_elevenlabs_profile_uses_xi_api_key_semantic_vad_and_session_model():
    profile = get_provider(PROVIDER_ELEVENLABS)
    assert profile.auth_style == 'xi_api_key'
    assert profile.auto_answer is True
    assert profile.model_query is False
    assert profile.include_model_in_session is True
    assert profile.forward_all_events is True
    assert profile.ignore_delete_errors is True
    assert build_ws_url(profile, 'https://api.elevenlabs.io/v1/convai', 'eleven_realtime_v1_mini') == (
        'wss://api.elevenlabs.io/v1/convai/realtime'
    )
    assert build_api_key_headers(profile, 'el-key') == {'xi-api-key': 'el-key'}
    session = build_session_update(
        profile=profile,
        model='eleven_realtime_v1_mini',
        voice='brian',
        transcription_model='eleven-scribe',
        instructions='inst',
        tools=[],
        input_params=None,
    )
    sess = session['session']
    assert sess['model'] == 'eleven_realtime_v1_mini'
    assert sess['audio']['input']['turn_detection'] == {'type': 'semantic_vad', 'eagerness': 'medium'}
    assert sess['audio']['input']['format'] == {'type': 'audio/pcm', 'rate': 24000}
    assert sess['audio']['output']['voice'] == 'brian'
    # Admin input_params still merge last and can override VAD.
    overridden = build_session_update(
        profile=profile,
        model='m',
        voice='b',
        transcription_model='t',
        instructions='i',
        tools=[],
        input_params={'turn_detection': {'type': 'semantic_vad', 'eagerness': 'high'}},
    )
    assert overridden['session']['audio']['input']['turn_detection']['eagerness'] == 'high'


def test_elevenlabs_default_base_url_replaces_untouched_openai_default():
    profile = get_provider(PROVIDER_ELEVENLABS)
    assert resolve_base_url(profile, '') == 'https://api.elevenlabs.io/v1/convai'
    assert resolve_base_url(profile, 'https://api.openai.com/v1/') == 'https://api.elevenlabs.io/v1/convai'
    assert resolve_base_url(profile, 'http://127.0.0.1:9/v1/convai') == 'http://127.0.0.1:9/v1/convai'


@pytest.mark.parametrize(
    'bad_url', ['', 'ftp://host/v1', 'https://user:pass@host/v1', 'https://host/v1?x=1', 'https://host/v1#f']
)
def test_invalid_base_urls_rejected(bad_url):
    with pytest.raises(ValueError, match='Invalid Realtime provider URL'):
        parse_base_url(bad_url)


def test_unknown_provider_and_auth_combo_rejected():
    with pytest.raises(ValueError, match='Unsupported Realtime provider'):
        get_provider('groq')
    el = get_provider(PROVIDER_ELEVENLABS)
    with pytest.raises(ValueError, match='Microsoft Entra ID requires the Azure'):
        validate_auth_combo(el, 'microsoft_entra_id')
    with pytest.raises(ValueError, match='Unsupported Realtime authentication'):
        validate_auth_combo(get_provider(PROVIDER_OPENAI), 'bogus')


def test_classify_provider_error_cases():
    el = get_provider(PROVIDER_ELEVENLABS)
    oa = get_provider(PROVIDER_OPENAI)
    cancel = {'type': 'error', 'error': {'code': 'response_cancel_not_active'}}
    assert classify_provider_error(el, cancel) == 'cancel_inactive'
    assert classify_provider_error(oa, cancel) == 'cancel_inactive'
    by_code = {'type': 'error', 'error': {'code': 'item_not_found', 'message': 'gone'}}
    assert classify_provider_error(el, by_code, {'x'}) == 'ignorable_delete'
    assert classify_provider_error(oa, by_code, {'x'}) == 'fatal'
    by_item = {'type': 'error', 'error': {'message': 'boom', 'item_id': 'u1_noise'}}
    assert classify_provider_error(el, by_item, {'u1_noise'}) == 'ignorable_delete'
    by_message = {'type': 'error', 'error': {'message': 'Failed to delete item: it does not exist.'}}
    assert classify_provider_error(el, by_message) == 'ignorable_delete'
    quota = {'type': 'error', 'error': {'code': 'insufficient_quota', 'message': 'billing'}}
    assert classify_provider_error(el, quota) == 'fatal'
    assert redact_secret('key is el-sk-123 here', ['el-sk-123']) == 'key is ***redacted*** here'


# ---------------------------------------------------------------------------
# Real mock ElevenLabs WebSocket handshake over the network stack
# ---------------------------------------------------------------------------


async def _mock_elevenlabs_handler(request: web.Request, state: dict) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=512 * 1024)
    await ws.prepare(request)
    state['headers'] = {k.lower(): v for k, v in request.headers.items()}
    state['path'] = request.path
    state['query'] = request.query_string
    fx = load_handshake()
    await ws.send_json(fx['serverScript'][0]['send'])  # session.created
    update = await ws.receive_json()
    state['session_update'] = update
    for script in fx['serverScript']:
        if script.get('phase') == 'after_session_update':
            await ws.send_json(script['send'])
    try:
        async for message in ws:
            if message.type == aiohttp.WSMsgType.ERROR:
                break
    except (aiohttp.ClientError, ConnectionResetError, RuntimeError):
        pass
    return ws


def test_mock_elevenlabs_handshake_sends_xi_key_and_tolerates_extra_events(caplog):
    caplog.set_level(logging.DEBUG, logger='open_webui.routers.audio.realtime_providers')

    async def scenario() -> None:
        fx = load_handshake()
        secret = fx['secretSentinel']
        state: dict = {}
        app = web.Application()

        async def handler(request: web.Request) -> web.WebSocketResponse:
            return await _mock_elevenlabs_handler(request, state)

        app.router.add_get('/v1/convai/realtime', handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[attr-defined]

        # Capture every log record during the handshake to prove the key is absent.
        records: list[logging.LogRecord] = []

        class _Capture(logging.Handler):
            def emit(self, record):
                records.append(record)

        handler = _Capture()
        handler.setLevel(logging.DEBUG)
        root = logging.getLogger()
        root.addHandler(handler)
        old_level = root.level
        root.setLevel(logging.DEBUG)
        try:
            config = dict(fx['config'])
            config['audio.realtime.openai.api_base_url'] = f'http://127.0.0.1:{port}/v1/convai'
            ws_url, headers = await _get_realtime_connection(config)
            assert ws_url == f'ws://127.0.0.1:{port}/v1/convai/realtime', ws_url
            assert headers == {'xi-api-key': secret}, headers

            profile = get_provider('elevenlabs')
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(ws_url, headers=headers) as upstream:
                    created = await receive_until_event(upstream, 'session.created')
                    session_update = build_session_update(
                        profile=profile,
                        model=config['audio.realtime.model'],
                        voice=config['audio.realtime.voice'],
                        transcription_model=config['audio.realtime.transcription_model'],
                        instructions='recorded handshake instructions',
                        tools=[],
                        input_params=None,
                    )
                    await upstream.send_json(session_update)
                    updated = await receive_until_event(upstream, 'session.updated')

            assert created['type'] == 'session.created'
            assert updated['type'] == 'session.updated'
            # Wire-level header observed by the mock provider.
            assert state['headers'].get('xi-api-key') == secret
            assert 'authorization' not in state['headers']
            assert 'api-key' not in state['headers']
            assert state['path'] == '/v1/convai/realtime'
            assert state['query'] == ''
            sent_session = state['session_update']['session']
            assert sent_session['model'] == 'eleven_realtime_v1_mini'
            assert sent_session['audio']['input']['turn_detection'] == {
                'type': 'semantic_vad',
                'eagerness': 'medium',
            }
            # Credential never appears in any captured log record.
            logged = '\n'.join(handler.format(r) + '\n' + r.getMessage() for r in records)
            assert secret not in logged
        finally:
            root.removeHandler(handler)
            root.setLevel(old_level)
            await runner.cleanup()

    asyncio.run(scenario())

"""Verification for the native Gemini TTS engine (``audio.tts.engine = 'gemini'``).

The suite drives ``_tts_gemini`` and the ``/audio/speech`` dispatcher against
a real localhost fake Gemini ``generateContent`` server that scripts the three
contracts called out in the task:

* a valid Gemini response carrying base64 L16/PCM (``audio/L16;codec=pcm;
  rate=24000``) -> the backend validates it and wraps it in a WAV container
  that the existing ``<audio>`` player can play;
* an HTTP 200 response with empty candidates / no audio parts -> a safe 502;
* an HTTP 400 Gemini error response naming a bad model -> the provider error
  is mapped to an ``External: ...`` HTTP error with the provider status.

A unique API-key marker is used everywhere and every log record emitted during
the scenarios is captured, proving the key is sent only in the
``x-goog-api-key`` header and never reaches logs or error details. The legacy
TTS engines and their handlers are asserted unchanged.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web
from fastapi import HTTPException
from open_webui.routers import audio as audio_router
from open_webui.routers.audio import (
    _TTS_ENGINES,
    GEMINI_DEFAULT_API_BASE_URL,
    GEMINI_DEFAULT_TTS_MODEL,
    GEMINI_TTS_VOICES,
    GeminiTTSResponseError,
    _tts_azure,
    _tts_elevenlabs,
    _tts_gemini,
    _tts_mistral,
    _tts_openai,
    _tts_openai_realtime,
    _tts_transformers,
    build_gemini_tts_request,
    get_available_models,
    get_available_voices,
    parse_gemini_tts_audio,
    pcm_to_wav_bytes,
)

# Unique markers make the log-leak assertions unambiguous.
API_KEY_MARKER = 'AIzaSyUID453GEMINITTS-SECRET-MARKER-9f3k2q7'
STYLE_MARKER = 'cheerful and friendly (UID453 style marker)'
TEXT_MARKER = 'UID453 Gemini TTS verification sentence with a unique marker ZQX7731.'
MODEL_ID = 'gemini-2.5-flash-preview-tts'
BAD_MODEL_ID = 'gemini-bad-model-uid453-not-real'
VOICE_ID = 'Kore'


# ---------------------------------------------------------------------------
# Fake Gemini server
# ---------------------------------------------------------------------------


class MockGeminiServer:
    """Minimal Gemini generateContent stand-in recording requests.

    Every POST under any path is accepted so the test can point the configured
    base URL at the server root while the client appends
    ``/models/<model>:generateContent``.
    """

    def __init__(self) -> None:
        self.runner: web.AppRunner | None = None
        self.site: web.TCPSite | None = None
        self.base_url = ''
        self.requests: list[dict[str, Any]] = []
        self.status = 200
        self.payload: Any = None
        self.raw_body: bytes | None = None
        self.content_type = 'application/json'

    async def start(self) -> MockGeminiServer:
        app = web.Application()
        app.router.add_post('/{tail:.*}', self._handle)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, '127.0.0.1', 0)
        await self.site.start()
        port = self.site._server.sockets[0].getsockname()[1]  # type: ignore[attr-defined]
        self.base_url = f'http://127.0.0.1:{port}'
        return self

    async def stop(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()
            self.runner = None

    async def _handle(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            body = None
        self.requests.append(
            {
                'method': request.method,
                'path': request.path,
                'query': request.query_string,
                'url': str(request.url),
                'headers': {key.lower(): value for key, value in request.headers.items()},
                'body': body,
            }
        )

        if self.raw_body is not None:
            return web.Response(status=self.status, body=self.raw_body, content_type=self.content_type)
        if self.payload is not None:
            return web.json_response(self.payload, status=self.status)
        return web.json_response({'candidates': []}, status=self.status)


class LogRecorder(logging.Handler):
    """Collects formatted log records (including exception tracebacks)."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.setFormatter(logging.Formatter('%(name)s %(levelname)s %(message)s'))
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append(self.format(record))
        except Exception:
            self.lines.append(f'<unformattable record: {record!r}>')

    @property
    def text(self) -> str:
        return '\n'.join(self.lines)


class FakeConfig:
    """Scripted replacement for ``open_webui.models.config.Config``."""

    values: dict[str, Any] = {}

    @classmethod
    async def get(cls, key: str, default: Any = None, db: Any = None) -> Any:
        return cls.values.get(key, default)

    @classmethod
    async def get_many(cls, *keys: str, db: Any = None) -> dict[str, Any]:
        return {key: cls.values.get(key) for key in keys}


@pytest_asyncio.fixture
async def gemini_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):  # noqa: F821
    server = MockGeminiServer()
    await server.start()

    session = aiohttp.ClientSession()

    async def _fake_get_session() -> aiohttp.ClientSession:
        return session

    monkeypatch.setattr(audio_router, 'get_session', _fake_get_session)

    recorder = LogRecorder()
    root_logger = logging.getLogger()
    previous_level = root_logger.level
    root_logger.addHandler(recorder)
    root_logger.setLevel(logging.DEBUG)

    env = SimpleNamespace(server=server, session=session, logs=recorder, cache_dir=tmp_path)
    try:
        yield env
    finally:
        root_logger.removeHandler(recorder)
        root_logger.setLevel(previous_level)
        await session.close()
        await server.stop()


def install_gemini_config(
    monkeypatch: pytest.MonkeyPatch,
    env: SimpleNamespace,
    *,
    api_key: str = API_KEY_MARKER,
    base_url: str | None = None,
    model: str = MODEL_ID,
    voice: str = VOICE_ID,
    style: str | None = STYLE_MARKER,
) -> None:
    FakeConfig.values = {
        'audio.tts.engine': 'gemini',
        'audio.tts.gemini.api_key': api_key,
        'audio.tts.gemini.api_base_url': base_url or env.server.base_url,
        'audio.tts.gemini.style': style,
        'audio.tts.model': model,
        'audio.tts.voice': voice,
    }
    monkeypatch.setattr(audio_router, 'Config', FakeConfig)


def make_pcm(duration_seconds: float = 0.2, sample_rate: int = 24000, frequency: float = 440.0) -> bytes:
    """Deterministic valid 16-bit signed little-endian mono PCM."""
    sample_count = int(sample_rate * duration_seconds)
    samples = [int(32767 * 0.3 * math.sin(2 * math.pi * frequency * i / sample_rate)) for i in range(sample_count)]
    return struct.pack(f'<{sample_count}h', *samples)


def gemini_pcm_response(pcm: bytes, mime_type: str = 'audio/L16;codec=pcm;rate=24000') -> dict:
    return {
        'candidates': [
            {
                'content': {
                    'parts': [
                        {
                            'inlineData': {
                                'mimeType': mime_type,
                                'data': base64.b64encode(pcm).decode('ascii'),
                            }
                        }
                    ]
                }
            }
        ]
    }


def gemini_error_response(model: str) -> dict:
    return {
        'error': {
            'code': 400,
            'message': (
                f"Model '{model}' is not found for API version v1beta, or is not supported for generateContent."
            ),
            'status': 'INVALID_ARGUMENT',
        }
    }


async def call_gemini_handler(env: SimpleNamespace, payload: dict, stem: str = 'gemini-test'):
    file_path = env.cache_dir / f'{stem}.wav'
    body_path = env.cache_dir / f'{stem}.json'
    response = await _tts_gemini(None, payload, file_path, body_path, None)
    return response, file_path, body_path


def assert_key_absent_from_logs(env: SimpleNamespace) -> None:
    assert API_KEY_MARKER not in env.logs.text, 'API key marker leaked into captured log records'


# ---------------------------------------------------------------------------
# Required scenario 1: valid PCM -> validated, converted WAV, correct request
# ---------------------------------------------------------------------------


async def test_gemini_valid_pcm_produces_playable_wav_and_correct_request(
    gemini_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_gemini_config(monkeypatch, gemini_env)
    pcm = make_pcm()
    gemini_env.server.payload = gemini_pcm_response(pcm)

    # Payload carries only the text; model/voice/style resolve from config.
    response, wav_path, meta_path = await call_gemini_handler(gemini_env, {'input': TEXT_MARKER}, stem='valid')

    # The handler returns a WAV FileResponse and wrote the converted bytes.
    assert response.media_type == 'audio/wav'
    assert Path(response.path) == wav_path
    wav_bytes = wav_path.read_bytes()
    assert wav_bytes[:4] == b'RIFF'
    assert wav_bytes[8:12] == b'WAVE'

    with wave.open(io.BytesIO(wav_bytes), 'rb') as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == 24000
        assert wav_file.readframes(wav_file.getnframes()) == pcm

    # Request mapping: model + voice + optional style + AUDIO modality.
    assert len(gemini_env.server.requests) == 1
    request = gemini_env.server.requests[0]
    assert request['method'] == 'POST'
    assert request['path'] == f'/models/{MODEL_ID}:generateContent'
    assert request['query'] == ''
    assert API_KEY_MARKER not in request['url']
    # Key travels in the header, never in the URL.
    assert request['headers']['x-goog-api-key'] == API_KEY_MARKER
    assert request['headers']['content-type'] == 'application/json'

    body = request['body']
    assert body['contents'] == [
        {'role': 'user', 'parts': [{'text': TEXT_MARKER, 'speech_metadata': {'style': STYLE_MARKER}}]}
    ]
    assert body['generationConfig']['responseModalities'] == ['AUDIO']
    assert body['generationConfig']['speechConfig']['voiceConfig']['prebuiltVoiceConfig']['voiceName'] == VOICE_ID

    # Cache metadata stores the request payload (no secrets) and no key.
    metadata_text = meta_path.read_text(encoding='utf-8')
    metadata = json.loads(metadata_text)
    assert metadata['input'] == TEXT_MARKER
    assert metadata['model'] == MODEL_ID
    assert metadata['voice'] == VOICE_ID
    assert metadata['style'] == STYLE_MARKER
    assert API_KEY_MARKER not in metadata_text

    assert_key_absent_from_logs(gemini_env)


async def test_gemini_wav_inline_payload_is_passed_through_validated(
    gemini_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_gemini_config(monkeypatch, gemini_env, style=None)
    wav_bytes = pcm_to_wav_bytes(make_pcm(duration_seconds=0.1))
    gemini_env.server.payload = gemini_pcm_response(wav_bytes, mime_type='audio/wav')

    response, wav_path, _ = await call_gemini_handler(
        gemini_env, {'input': TEXT_MARKER, 'voice': 'Puck'}, stem='wav-passthrough'
    )

    assert response.media_type == 'audio/wav'
    assert wav_path.read_bytes() == wav_bytes
    request = gemini_env.server.requests[0]
    assert request['body']['contents'][0]['parts'][0] == {'text': TEXT_MARKER}
    assert (
        request['body']['generationConfig']['speechConfig']['voiceConfig']['prebuiltVoiceConfig']['voiceName'] == 'Puck'
    )
    assert_key_absent_from_logs(gemini_env)


# ---------------------------------------------------------------------------
# Required scenario 2: empty candidates / missing audio -> safe error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'empty_payload',
    [
        {'candidates': []},
        {},
        {'candidates': [{'content': {'parts': []}}]},
        {'candidates': [{'content': {'parts': [{'inlineData': {}}]}}]},
        {'candidates': [{'content': {'parts': [{'inlineData': {'mimeType': 'audio/L16;rate=24000', 'data': ''}}]}}]},
    ],
)
async def test_gemini_empty_candidates_raise_safe_502(
    gemini_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    empty_payload: dict,
) -> None:
    install_gemini_config(monkeypatch, gemini_env)
    gemini_env.server.payload = empty_payload

    with pytest.raises(HTTPException) as exc_info:
        await call_gemini_handler(gemini_env, {'input': TEXT_MARKER}, stem='empty')

    assert exc_info.value.status_code == 502
    assert 'Gemini' in exc_info.value.detail
    assert API_KEY_MARKER not in exc_info.value.detail

    assert len(gemini_env.server.requests) == 1
    request = gemini_env.server.requests[0]
    assert request['headers']['x-goog-api-key'] == API_KEY_MARKER
    assert API_KEY_MARKER not in request['url']
    assert_key_absent_from_logs(gemini_env)


# ---------------------------------------------------------------------------
# Required scenario 3: error model response -> mapped HTTP error, no key leak
# ---------------------------------------------------------------------------


async def test_gemini_error_model_response_maps_external_error_without_key_leak(
    gemini_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_gemini_config(monkeypatch, gemini_env, model=BAD_MODEL_ID)
    gemini_env.server.status = 400
    gemini_env.server.payload = gemini_error_response(BAD_MODEL_ID)

    with pytest.raises(HTTPException) as exc_info:
        await call_gemini_handler(gemini_env, {'input': TEXT_MARKER}, stem='bad-model')

    error = exc_info.value
    assert error.status_code == 400
    assert isinstance(error.detail, str)
    assert error.detail.startswith('External:')
    assert BAD_MODEL_ID in error.detail
    assert API_KEY_MARKER not in error.detail

    # The bad model was actually addressed on the wire with header auth.
    assert len(gemini_env.server.requests) == 1
    request = gemini_env.server.requests[0]
    assert request['path'] == f'/models/{BAD_MODEL_ID}:generateContent'
    assert request['headers']['x-goog-api-key'] == API_KEY_MARKER
    assert request['query'] == ''
    assert API_KEY_MARKER not in request['url']

    # The exception path logs the aiohttp error (whose URL carries no key);
    # the marker must not appear in any captured log line.
    assert_key_absent_from_logs(gemini_env)
    assert any('Gemini TTS synthesis failed' in line for line in gemini_env.logs.lines)


async def test_gemini_missing_api_key_rejected_before_any_request(
    gemini_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_gemini_config(monkeypatch, gemini_env, api_key='')

    with pytest.raises(HTTPException) as exc_info:
        await call_gemini_handler(gemini_env, {'input': TEXT_MARKER}, stem='no-key')

    assert exc_info.value.status_code == 400
    assert 'Gemini API key' in exc_info.value.detail
    assert gemini_env.server.requests == []


async def test_gemini_non_json_error_body_still_raises(
    gemini_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_gemini_config(monkeypatch, gemini_env)
    gemini_env.server.status = 502
    gemini_env.server.raw_body = b'upstream gateway failure'
    gemini_env.server.content_type = 'text/plain'

    with pytest.raises(HTTPException) as exc_info:
        await call_gemini_handler(gemini_env, {'input': TEXT_MARKER}, stem='bad-gateway')

    assert exc_info.value.status_code == 502
    assert API_KEY_MARKER not in exc_info.value.detail
    assert_key_absent_from_logs(gemini_env)


# ---------------------------------------------------------------------------
# Dispatcher endpoint: cache key, .wav extension and cache hit behavior
# ---------------------------------------------------------------------------


async def test_speech_endpoint_gemini_roundtrip_and_cache_hit(
    gemini_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_gemini_config(monkeypatch, gemini_env)
    monkeypatch.setattr(audio_router, 'SPEECH_CACHE_DIR', gemini_env.cache_dir)

    async def _no_publish(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(audio_router, 'publish_event', _no_publish)
    gemini_env.server.payload = gemini_pcm_response(make_pcm())

    request_body = json.dumps({'input': TEXT_MARKER, 'voice': VOICE_ID}).encode('utf-8')
    fake_request = SimpleNamespace(body=lambda: _async_bytes(request_body))
    user = SimpleNamespace(id='admin-uid453', role='admin')

    first = await audio_router.speech(fake_request, user=user)
    assert first.media_type == 'audio/wav'
    wav_files = list(gemini_env.cache_dir.glob('*.wav'))
    json_files = list(gemini_env.cache_dir.glob('*.json'))
    assert len(wav_files) == 1
    assert len(json_files) == 1
    assert wav_files[0].read_bytes()[:4] == b'RIFF'
    assert len(gemini_env.server.requests) == 1

    # Second identical request is served from cache without calling Gemini.
    second = await audio_router.speech(fake_request, user=user)
    assert second.media_type == 'audio/wav'
    assert len(gemini_env.server.requests) == 1
    assert len(list(gemini_env.cache_dir.glob('*.wav'))) == 1
    assert len(list(gemini_env.cache_dir.glob('*.json'))) == 1


async def _async_bytes(data: bytes):
    return data


async def test_speech_endpoint_rejects_empty_text_for_gemini(
    gemini_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_gemini_config(monkeypatch, gemini_env)
    monkeypatch.setattr(audio_router, 'SPEECH_CACHE_DIR', gemini_env.cache_dir)
    request_body = json.dumps({'input': '   ', 'voice': VOICE_ID}).encode('utf-8')
    fake_request = SimpleNamespace(body=lambda: _async_bytes(request_body))
    user = SimpleNamespace(id='admin-uid453', role='admin')

    with pytest.raises(HTTPException) as exc_info:
        await audio_router.speech(fake_request, user=user)
    assert exc_info.value.status_code == 400
    assert gemini_env.server.requests == []


# ---------------------------------------------------------------------------
# Pure protocol helpers
# ---------------------------------------------------------------------------


def test_build_gemini_request_defaults_and_header_auth() -> None:
    url, headers, body = build_gemini_tts_request(
        api_key=API_KEY_MARKER,
        api_base_url='',
        model='',
        voice='',
        text='Hello',
    )
    assert url == (f'{GEMINI_DEFAULT_API_BASE_URL}/models/{GEMINI_DEFAULT_TTS_MODEL}:generateContent')
    assert headers['x-goog-api-key'] == API_KEY_MARKER
    assert 'key=' not in url
    part = body['contents'][0]['parts'][0]
    assert part == {'text': 'Hello'}
    assert body['generationConfig']['responseModalities'] == ['AUDIO']
    assert body['generationConfig']['speechConfig']['voiceConfig']['prebuiltVoiceConfig']['voiceName'] == 'Kore'


def test_build_gemini_request_normalizes_base_and_omits_blank_style() -> None:
    url, _, body = build_gemini_tts_request(
        api_key='k',
        api_base_url='https://generativelanguage.googleapis.com/v1beta/',
        model='gemini-2.5-flash-preview-tts',
        voice='Charon',
        text='Read this',
        style='   ',
    )
    assert url == (
        'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-tts:generateContent'
    )
    assert 'speech_metadata' not in body['contents'][0]['parts'][0]

    _, _, styled = build_gemini_tts_request(
        api_key='k',
        api_base_url='http://127.0.0.1:9000',
        model='m',
        voice='v',
        text='t',
        style=STYLE_MARKER,
    )
    assert styled['contents'][0]['parts'][0]['speech_metadata'] == {'style': STYLE_MARKER}


def test_parse_gemini_audio_accepts_l16_pcm_and_parses_rate() -> None:
    pcm = make_pcm(duration_seconds=0.05, sample_rate=16000)
    response = gemini_pcm_response(pcm, mime_type='audio/L16;codec=pcm;rate=16000;channels=1')
    audio, rate, channels, already_wav = parse_gemini_tts_audio(response)
    assert already_wav is False
    assert audio == pcm
    assert rate == 16000
    assert channels == 1


def test_parse_gemini_audio_passes_through_wav() -> None:
    wav_bytes = pcm_to_wav_bytes(make_pcm())
    response = gemini_pcm_response(wav_bytes, mime_type='audio/wav')
    audio, rate, channels, already_wav = parse_gemini_tts_audio(response)
    assert already_wav is True
    assert audio == wav_bytes
    assert rate == 24000
    assert channels == 1


@pytest.mark.parametrize(
    'response',
    [
        {'candidates': []},
        {'candidates': [{'content': {'parts': []}}]},
        {'candidates': [{'content': {'parts': [{'inlineData': {'mimeType': 'audio/L16'}}]}}]},
        {'candidates': [{'content': {'parts': [{'inlineData': {'data': 'not base64!!!'}}]}}]},
    ],
)
def test_parse_gemini_audio_rejects_malformed_responses(response: dict) -> None:
    with pytest.raises(GeminiTTSResponseError):
        parse_gemini_tts_audio(response)


def test_parse_gemini_audio_rejects_misaligned_pcm() -> None:
    response = gemini_pcm_response(b'\x01\x02\x03', mime_type='audio/L16;rate=24000')
    with pytest.raises(GeminiTTSResponseError, match='aligned'):
        parse_gemini_tts_audio(response)


def test_pcm_to_wav_roundtrip() -> None:
    pcm = make_pcm(duration_seconds=0.1)
    wav_bytes = pcm_to_wav_bytes(pcm)
    with wave.open(io.BytesIO(wav_bytes), 'rb') as wav_file:
        assert wav_file.getframerate() == 24000
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.readframes(wav_file.getnframes()) == pcm


# ---------------------------------------------------------------------------
# Catalogs and engine registry (legacy engines unchanged)
# ---------------------------------------------------------------------------


async def test_gemini_catalogs_list_voices_and_models(
    gemini_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_gemini_config(monkeypatch, gemini_env)

    voices = await get_available_voices(None)
    assert voices['Kore'] == GEMINI_TTS_VOICES['Kore'] == 'Firm'
    assert voices['Puck'] == 'Upbeat'
    assert len(voices) == 30

    models = await get_available_models(None)
    assert [m['id'] for m in models] == [m['id'] for m in audio_router.GEMINI_TTS_MODELS]
    assert GEMINI_DEFAULT_TTS_MODEL in {m['id'] for m in models}


def test_legacy_tts_engines_remain_registered_and_unchanged() -> None:
    assert _TTS_ENGINES['openai'] is _tts_openai
    assert _TTS_ENGINES['openai-realtime'] is _tts_openai_realtime
    assert _TTS_ENGINES['elevenlabs'] is _tts_elevenlabs
    assert _TTS_ENGINES['azure'] is _tts_azure
    assert _TTS_ENGINES['transformers'] is _tts_transformers
    assert _TTS_ENGINES['mistral'] is _tts_mistral
    assert _TTS_ENGINES['gemini'] is _tts_gemini
    # The engine set is additive only.
    assert set(_TTS_ENGINES) == {
        'openai',
        'openai-realtime',
        'elevenlabs',
        'azure',
        'transformers',
        'mistral',
        'gemini',
    }

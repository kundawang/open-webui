"""Verification for the explicit OpenRouter Decisions engine of the auto tool approver.

The approver maps the same tool / user / policy context into the OpenRouter
Decisions wire shape (``state`` + a keyed ``questions`` map with a ``noul``
predicate) and feeds the returned ``answers[...].noul`` probability into the
existing inclusive threshold check (``probability >= threshold`` -> manual
confirmation).

These tests exercise the full ``requires_tool_approval`` path against a real
localhost HTTP server serving:

* the two recorded OpenRouter-shaped responses (low probability -> auto allow,
  high probability -> manual confirmation);
* missing / malformed answer fields and a refusal (fail closed to confirmation);
* HTTP 429 and a timeout (fail closed, with status/source visible in logs);
* the request mapping (context, policy, model, bearer token) and log hygiene
  (status + source only; never the prompt or the API key);
* the unchanged default engine (``''``) and the legacy ``decisions`` engine.
"""

import asyncio
import json
import logging
from pathlib import Path

import pytest
import pytest_asyncio
from aiohttp import web
from open_webui.utils import tool_permissions as tp
from open_webui.utils.tool_permissions import (
    AUTO_ENGINE_DECISIONS,
    AUTO_ENGINE_OPENROUTER,
    OPENROUTER_QUESTION_NAME,
    build_openrouter_decisions_payload,
    parse_openrouter_decision_probability,
    requires_tool_approval,
)

TESTS_DIR = Path(__file__).parent
FIXTURES_DIR = TESTS_DIR / 'fixtures'

# Unique markers let the log-hygiene assertion prove that prompt/key material
# never reaches a log record.
API_KEY_MARKER = 'sk-uid440-recorded-secret-MARKER-9f3k2q7'
POLICY_MARKER = 'UNIQUE_POLICY_MARKER_ZQX7731'
USER_REQUEST_MARKER = 'UNIQUE_USER_REQUEST_MARKER_QW8821'
MODEL_ID = 'typesafe/jev-1.14'
THRESHOLD = 0.5


@pytest_asyncio.fixture(scope='session', autouse=True)
async def _close_shared_aiohttp_session():
    # The reviewed code uses the process-wide session pool; close it on the
    # shared session loop so the test run does not leak an unclosed session.
    yield
    from open_webui.utils import session_pool

    await session_pool.close_session()


def load_recording(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding='utf-8'))


LOW_RISK_RECORDING = load_recording('openrouter_decisions_low_risk.json')
HIGH_RISK_RECORDING = load_recording('openrouter_decisions_high_risk.json')


class MockDecisionsServer:
    """Minimal OpenRouter-decisions stand-in recording requests and scripting replies."""

    def __init__(self):
        self.runner: web.AppRunner | None = None
        self.site: web.TCPSite | None = None
        self.base_url = ''
        self.requests: list[dict] = []
        self.payload: object = None
        self.status = 200
        self.delay = 0.0
        self.raw_body: str | None = None
        self.content_type = 'application/json'

    async def start(self) -> 'MockDecisionsServer':
        app = web.Application()
        app.router.add_post('/decisions', self._handle)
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
                'path': request.path,
                'headers': {key.lower(): value for key, value in request.headers.items()},
                'body': body,
            }
        )
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.raw_body is not None:
            return web.Response(status=self.status, text=self.raw_body, content_type=self.content_type)
        if self.status != 200:
            return web.json_response(
                self.payload if self.payload is not None else {'error': {'code': self.status, 'message': 'mock error'}},
                status=self.status,
            )
        return web.json_response(self.payload if self.payload is not None else {})


class FakeConfig:
    """Scripted replacement for open_webui.models.config.Config."""

    values: dict = {}

    @classmethod
    async def get_many(cls, *keys: str) -> dict:
        return {key: cls.values.get(key) for key in keys}

    @staticmethod
    def default_value(key: str):
        return None


def install_config(
    monkeypatch: pytest.MonkeyPatch,
    base_url: str,
    *,
    engine: str = AUTO_ENGINE_OPENROUTER,
    threshold: float = THRESHOLD,
    prompt: str = f'{POLICY_MARKER} decide whether the call needs approval.',
):
    FakeConfig.values = {
        'chat.tool_permissions.enable': True,
        'chat.tool_permissions.auto.enable': True,
        'chat.tool_permissions.auto.engine': engine,
        'chat.tool_permissions.auto.prompt': prompt,
        'chat.tool_permissions.auto.decisions.api_base_url': base_url,
        'chat.tool_permissions.auto.decisions.api_key': API_KEY_MARKER,
        'chat.tool_permissions.auto.decisions.model': MODEL_ID,
        'chat.tool_permissions.auto.decisions.threshold': threshold,
    }
    monkeypatch.setattr(tp, 'Config', FakeConfig)


def make_context():
    call = {'name': 'delete_staging', 'call_id': 'call_uid440_1', 'id': 'call_uid440_1'}
    tool = {
        'tool_id': 'custom:delete_staging',
        'type': 'custom',
        'approval_review': True,
        'spec': {
            'name': 'delete_staging',
            'description': 'Delete a staging directory and its contents.',
            'parameters': {
                'type': 'object',
                'properties': {'path': {'type': 'string'}, 'recursive': {'type': 'boolean'}},
                'required': ['path'],
            },
        },
    }
    params = {'path': '/srv/staging', 'recursive': True}
    metadata = {
        'params': {'tool_approval_mode': 'auto'},
        'machine_id': 'machine-uid440',
        'user_message': {
            'role': 'user',
            'content': f'{USER_REQUEST_MARKER}: delete the staging directory before the deploy.',
        },
    }
    form_data = {
        'messages': [
            {'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': f'{USER_REQUEST_MARKER}: please clean up staging.'},
            {'role': 'assistant', 'content': 'Sure, I will remove it.'},
            {'role': 'user', 'content': 'Go ahead and delete /srv/staging.'},
        ]
    }
    return form_data, metadata, call, tool, params


def assert_no_secrets_in_logs(caplog: pytest.LogCaptureFixture):
    text = caplog.text
    assert API_KEY_MARKER not in text
    assert POLICY_MARKER not in text
    assert USER_REQUEST_MARKER not in text
    assert '/srv/staging' not in text


async def run_review(monkeypatch, caplog, server, **config_kwargs):
    caplog.set_level(logging.WARNING)
    install_config(monkeypatch, server.base_url, **config_kwargs)
    form_data, metadata, call, tool, params = make_context()
    decision = await requires_tool_approval(form_data, metadata, call, tool, params)
    return decision, call, server.requests[-1] if server.requests else None


# ---------------------------------------------------------------------------
# Pure protocol helpers
# ---------------------------------------------------------------------------


def test_recorded_fixtures_match_openrouter_shape_and_straddle_threshold():
    low = parse_openrouter_decision_probability(LOW_RISK_RECORDING)
    high = parse_openrouter_decision_probability(HIGH_RISK_RECORDING)
    assert low == pytest.approx(0.08)
    assert high == pytest.approx(0.93)
    assert low < THRESHOLD < high
    assert LOW_RISK_RECORDING['answers'][OPENROUTER_QUESTION_NAME]['type'] == 'noul'
    assert HIGH_RISK_RECORDING['answers'][OPENROUTER_QUESTION_NAME]['type'] == 'noul'


def test_payload_maps_context_to_openrouter_structure():
    payload = build_openrouter_decisions_payload(MODEL_ID, '{"context": true}', POLICY_MARKER + ' policy body')
    assert payload['model'] == MODEL_ID
    assert payload['state'] == '{"context": true}'
    question = payload['questions'][OPENROUTER_QUESTION_NAME]
    assert question['type'] == 'noul'
    assert POLICY_MARKER in question['instructions']
    assert 'policy body' in question['instructions']
    assert set(question['criteria']) == {'true', 'false'}


@pytest.mark.parametrize(
    'engine_value,expected',
    [
        ('openrouter', AUTO_ENGINE_OPENROUTER),
        ('openrouter_decisions', AUTO_ENGINE_OPENROUTER),
        ('OpenRouter-Decisions', AUTO_ENGINE_OPENROUTER),
        ('decisions', AUTO_ENGINE_DECISIONS),
        ('', ''),
        ('whatever', 'whatever'),
    ],
)
def test_engine_value_normalization(engine_value, expected):
    assert tp.normalize_auto_engine(engine_value) == expected


# ---------------------------------------------------------------------------
# Two recorded responses -> allow vs manual confirmation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_recorded_low_probability_response_auto_allows(monkeypatch, caplog):
    server = await MockDecisionsServer().start()
    try:
        server.payload = LOW_RISK_RECORDING
        decision, call, request = await run_review(monkeypatch, caplog, server)

        assert decision is False  # probability 0.08 < 0.5 -> no confirmation needed
        assert call['permission_review'] == {
            'engine': AUTO_ENGINE_OPENROUTER,
            'probability': pytest.approx(0.08),
            'threshold': THRESHOLD,
        }
        # The request uses the OpenRouter decisions structure and maps the context.
        assert request['path'] == '/decisions'
        assert request['headers']['authorization'] == f'Bearer {API_KEY_MARKER}'
        body = request['body']
        assert body['model'] == MODEL_ID
        assert body['questions'][OPENROUTER_QUESTION_NAME]['type'] == 'noul'
        assert POLICY_MARKER in body['questions'][OPENROUTER_QUESTION_NAME]['instructions']
        state = json.loads(body['state'])
        assert state['tool']['name'] == 'delete_staging'
        assert state['tool']['description'] == 'Delete a staging directory and its contents.'
        assert state['arguments'] == {'path': '/srv/staging', 'recursive': True}
        assert USER_REQUEST_MARKER in state['user_request']
        assert any(USER_REQUEST_MARKER in str(m) for m in state['recent_user_messages'])
        assert state['execution_context']['tool_type'] == 'custom'
        assert state['execution_context']['machine_id'] == 'machine-uid440'
        assert_no_secrets_in_logs(caplog)
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_recorded_high_probability_response_asks_for_confirmation(monkeypatch, caplog):
    server = await MockDecisionsServer().start()
    try:
        server.payload = HIGH_RISK_RECORDING
        decision, call, _request = await run_review(monkeypatch, caplog, server)

        assert decision is True  # probability 0.93 >= 0.5 -> manual confirmation
        assert call['permission_review']['engine'] == AUTO_ENGINE_OPENROUTER
        assert call['permission_review']['probability'] == pytest.approx(0.93)
        assert call['permission_review']['threshold'] == THRESHOLD
        assert_no_secrets_in_logs(caplog)
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_threshold_boundary_is_inclusive(monkeypatch, caplog):
    server = await MockDecisionsServer().start()
    try:
        server.payload = {'answers': {OPENROUTER_QUESTION_NAME: {'type': 'noul', 'noul': THRESHOLD}}}
        decision, call, _ = await run_review(monkeypatch, caplog, server, threshold=THRESHOLD)
        assert decision is True  # probability == threshold still asks
        assert call['permission_review']['probability'] == THRESHOLD
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_openrouter_alias_engine_value_uses_same_path(monkeypatch, caplog):
    server = await MockDecisionsServer().start()
    try:
        server.payload = LOW_RISK_RECORDING
        decision, _call, _ = await run_review(monkeypatch, caplog, server, engine='openrouter_decisions')
        assert decision is False
        assert len(server.requests) == 1
    finally:
        await server.stop()


# ---------------------------------------------------------------------------
# Malformed / missing fields / refusal -> fail closed + visible logs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'bad_response,log_fragment',
    [
        ({'answers': {}}, 'omitted the approval answer'),
        (
            {'answers': {OPENROUTER_QUESTION_NAME: {'type': 'noul'}}},
            'invalid probability',
        ),
        (
            {'answers': {OPENROUTER_QUESTION_NAME: {'type': 'noul', 'noul': 1.7}}},
            'invalid probability',
        ),
        (
            {'answers': {OPENROUTER_QUESTION_NAME: {'type': 'refusal'}}},
            'declined the approval question',
        ),
        (
            {'answers': {OPENROUTER_QUESTION_NAME: {'type': 'choice', 'choice': 'true'}}},
            'unexpected answer type',
        ),
        ({'unexpected': True}, 'invalid answers'),
        ('not-a-dict', 'invalid response'),
    ],
)
@pytest.mark.asyncio
async def test_malformed_responses_fail_closed_and_are_logged(monkeypatch, caplog, bad_response, log_fragment):
    server = await MockDecisionsServer().start()
    try:
        server.payload = bad_response
        decision, call, _ = await run_review(monkeypatch, caplog, server)

        assert decision is True  # never auto-release on format problems
        assert call['permission_review'] == {'reason': 'review_unavailable'}
        assert 'openrouter' in caplog.text.lower()
        assert log_fragment in caplog.text
        warning_records = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert warning_records, 'expected a WARNING log record for the review failure'
        assert_no_secrets_in_logs(caplog)
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_malformed_json_body_fails_closed(monkeypatch, caplog):
    server = await MockDecisionsServer().start()
    try:
        server.raw_body = '{this is not json'
        server.payload = None
        decision, call, _ = await run_review(monkeypatch, caplog, server)
        assert decision is True
        assert call['permission_review'] == {'reason': 'review_unavailable'}
        assert 'openrouter' in caplog.text.lower()
        assert_no_secrets_in_logs(caplog)
    finally:
        await server.stop()


# ---------------------------------------------------------------------------
# HTTP errors and timeouts -> fail closed with status/source visibility
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_http_429_fails_closed_and_logs_status_and_source(monkeypatch, caplog):
    server = await MockDecisionsServer().start()
    try:
        server.status = 429
        server.payload = {'error': {'code': 429, 'message': 'rate limited; retry with backoff'}}
        decision, call, _ = await run_review(monkeypatch, caplog, server)

        assert decision is True
        assert call['permission_review'] == {'reason': 'review_unavailable'}
        # Status code and source are visible in logs...
        assert '429' in caplog.text
        assert 'openrouter' in caplog.text.lower()
        assert 'status=429' in caplog.text
        assert server.base_url.rsplit(':', 1)[-1] in caplog.text or '127.0.0.1' in caplog.text
        # ...but the rate-limit body, prompt and token are not logged.
        assert 'rate limited; retry with backoff' not in caplog.text
        assert_no_secrets_in_logs(caplog)
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_http_500_fails_closed(monkeypatch, caplog):
    server = await MockDecisionsServer().start()
    try:
        server.status = 503
        server.payload = {'error': {'code': 503, 'message': 'upstream unavailable'}}
        decision, _call, _ = await run_review(monkeypatch, caplog, server)
        assert decision is True
        assert '503' in caplog.text
        assert 'openrouter' in caplog.text.lower()
        assert_no_secrets_in_logs(caplog)
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_timeout_fails_closed_and_logs(monkeypatch, caplog):
    monkeypatch.setattr(tp, 'APPROVAL_REVIEW_TIMEOUT_SECONDS', 0.05)
    server = await MockDecisionsServer().start()
    try:
        server.delay = 0.6
        server.payload = LOW_RISK_RECORDING
        decision, call, _ = await run_review(monkeypatch, caplog, server)
        assert decision is True
        assert call['permission_review'] == {'reason': 'review_unavailable'}
        assert 'timed out' in caplog.text.lower()
        assert 'openrouter' in caplog.text.lower()
        assert_no_secrets_in_logs(caplog)
    finally:
        await server.stop()


# ---------------------------------------------------------------------------
# Default and legacy engines keep their existing behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_default_engine_path_is_unchanged_and_makes_no_request(monkeypatch, caplog):
    install_config(monkeypatch, 'http://127.0.0.1:0', engine='')
    caplog.set_level(logging.WARNING)

    form_data, metadata, call, tool, params = make_context()
    call['permission_review'] = {'engine': '', 'required': False}
    assert await requires_tool_approval(form_data, metadata, call, tool, params) is False

    call2 = dict(call)
    call2['call_id'] = 'call_uid440_2'
    call2['id'] = 'call_uid440_2'
    call2['permission_review'] = {'engine': '', 'required': True}
    assert await requires_tool_approval(form_data, metadata, call2, tool, params) is True


@pytest.mark.asyncio
async def test_legacy_decisions_engine_still_dispatched(monkeypatch):
    install_config(monkeypatch, 'http://127.0.0.1:0', engine=AUTO_ENGINE_DECISIONS)

    async def fake_review(form_data, metadata, call, tool, params):
        fake_review.calls.append((form_data, metadata, call, tool, params))
        return 'legacy-decision'

    fake_review.calls = []
    monkeypatch.setattr(tp, 'review_with_decisions', fake_review)

    form_data, metadata, call, tool, params = make_context()
    result = await requires_tool_approval(form_data, metadata, call, tool, params)
    assert result == 'legacy-decision'
    assert len(fake_review.calls) == 1
    assert fake_review.calls[0][2]['name'] == 'delete_staging'


@pytest.mark.asyncio
async def test_unknown_engine_fails_closed(monkeypatch, caplog):
    install_config(monkeypatch, 'http://127.0.0.1:0', engine='some-future-format')
    caplog.set_level(logging.WARNING)
    form_data, metadata, call, tool, params = make_context()
    assert await requires_tool_approval(form_data, metadata, call, tool, params) is True
    assert 'unknown engine' in caplog.text.lower()

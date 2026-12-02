"""End-to-end acceptance for the restored auto web-citation chain (UID-352).

A local stdlib HTTP server serves a real HTML page (with a unique marker) and a
mock failure endpoint (HTTP 500). The tests drive the REAL preprocessing and
retrieval boundary used by chat requests:

  prepare_auto_citation_items -> chat_completion_files_handler
      -> get_sources_from_items -> get_content_from_url (SSRF-guarded fetch)
      -> apply_source_context_to_messages

and then inspect:
  - the sources the model would receive (the injected <source> context);
  - the final citation/sources payload the UI renders;
  - the user-visible failure events for the mock failing endpoint;
  - zero network requests when the mode is off or URLs live in code blocks;
  - no re-fetch for URLs already attached as files;
  - the existing SSRF safety validation still blocks loopback targets when
    local web fetch is disabled.
"""

from __future__ import annotations

import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import pytest
from open_webui.config import DEFAULT_CONFIG as WEB_DEFAULT_CONFIG
from open_webui.utils import middleware as mw
from open_webui.utils.web_citations import prepare_auto_citation_items

# ---------------------------------------------------------------------------
# Local web server (real page + mock failure endpoint + hit accounting)
# ---------------------------------------------------------------------------


class _ServerState:
    def __init__(self, good_marker: str):
        self.good_marker = good_marker
        self.hits: dict[str, int] = {}
        self.paths: list[str] = []
        self.lock = threading.Lock()


def _make_handler(state: _ServerState):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # silence request logging
            pass

        def _record(self):
            path = urlparse(self.path).path
            with state.lock:
                state.hits[path] = state.hits.get(path, 0) + 1
                state.paths.append(self.path)

        def _send(self, status: int, body: bytes, content_type: str):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            self._record()
            path = urlparse(self.path).path
            if path == '/good':
                html = f"""<!doctype html>
<html lang="en">
<head><title>Local Citation Good Page</title></head>
<body>
<h1>Local Citation Page</h1>
<p>This is the unique acceptance marker: {state.good_marker}.</p>
<p>The quick brown fox jumps over the lazy dog. Auto citation evidence body.</p>
</body>
</html>""".encode()
                self._send(200, html, 'text/html; charset=utf-8')
            elif path == '/fail':
                self._send(500, b'MOCK_FAILURE_ENDPOINT_BODY', 'text/plain; charset=utf-8')
            else:
                self._send(404, b'not found', 'text/plain')

    return _Handler


class LocalWebServer:
    def __init__(self, marker: str):
        self.state = _ServerState(marker)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), _make_handler(self.state))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.host, self.port = self.server.server_address[:2]
        self.base_url = f'http://{self.host}:{self.port}'
        self.good_url = f'{self.base_url}/good'
        self.fail_url = f'{self.base_url}/fail'

    def hits_for(self, path: str) -> int:
        with self.state.lock:
            return self.state.hits.get(path, 0)

    def total_hits(self) -> int:
        with self.state.lock:
            return sum(self.state.hits.values())

    def shutdown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture
def local_server():
    server = LocalWebServer(marker=f'GOOD_MARKER_{uuid.uuid4().hex}')
    yield server
    server.shutdown()


# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------


class _RecordingEmitter:
    def __init__(self):
        self.events: list[dict] = []

    async def __call__(self, event: dict):
        self.events.append(event)

    @property
    def actions(self) -> list[str]:
        return [event['data'].get('action') for event in self.events]

    def data_for(self, action: str) -> list[dict]:
        return [event['data'] for event in self.events if event['data'].get('action') == action]


class _FakeState:
    EMBEDDING_FUNCTION = None
    RERANKING_FUNCTION = None


class _FakeApp:
    state = _FakeState()


class _FakeRequest:
    def __init__(self):
        self.app = _FakeApp()


def _admin_user():
    from open_webui.models.users import UserModel

    now = 1_700_000_000
    return UserModel(
        id='user-admin-1',
        name='Acceptance Admin',
        email='admin@example.com',
        username='acceptance-admin',
        role='admin',
        profile_image_url='/static/favicon.png',
        created_at=now,
        updated_at=now,
        last_active_at=now,
    )


def _install_chain_patches(monkeypatch, *, local_fetch: bool = True):
    """Patch config/model-call seams so the real retrieval chain runs locally."""
    import open_webui.retrieval.web.utils as web_utils
    from open_webui.models.config import Config

    async def _fake_get_many(*keys, db=None, **_kwargs):
        result = {}
        for key in keys:
            if key in WEB_DEFAULT_CONFIG:
                result[key] = WEB_DEFAULT_CONFIG[key]
            else:
                result[key] = None
        # Direct-indexed keys must be usable even if defaults change.
        result['web.loader.ssl_verification'] = True
        result['web.loader.concurrent_requests'] = 10
        result['web.search.trust_env'] = False
        result['web.loader.engine'] = ''
        result['web.loader.timeout'] = 30
        result['rag.file.max_size'] = 100
        return result

    monkeypatch.setattr(Config, 'get_many', staticmethod(_fake_get_many))
    monkeypatch.setattr(web_utils, 'ENABLE_LOCAL_WEB_FETCH', local_fetch)

    async def _fake_generate_queries(request, body, user):  # noqa: ARG001
        return {'choices': [{'message': {'content': '{"queries": ["acceptance marker query"]}'}}]}

    monkeypatch.setattr(mw, 'generate_queries', _fake_generate_queries)

    async def _fake_rag_template(template, context, query):  # noqa: ARG001
        return f'===RAG CONTEXT===\n{context}\n===QUESTION===\n{query}'

    monkeypatch.setattr(mw, 'rag_template', _fake_rag_template)


def _message_text(messages: list[dict]) -> str:
    chunks = []
    for message in messages:
        content = message.get('content')
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get('type') == 'text':
                    chunks.append(part.get('text', ''))
    return '\n'.join(chunks)


async def _run_files_handler(files, emitter):
    request = _FakeRequest()
    body = {
        'model': 'test-model',
        'messages': [{'role': 'user', 'content': 'acceptance question'}],
        'metadata': {'files': files},
    }
    extra_params = {'__event_emitter__': emitter}
    return await mw.chat_completion_files_handler(request, body, extra_params, _admin_user())


# ---------------------------------------------------------------------------
# Acceptance scenarios
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_local_page_reaches_model_and_citations_and_failure_is_reported(monkeypatch, local_server):
    _install_chain_patches(monkeypatch)
    emitter = _RecordingEmitter()
    request = _FakeRequest()
    prompt = (
        f'请帮我核对这两个链接的内容：成功页 {local_server.good_url}。'
        f'失败端点 {local_server.fail_url} 也试一下，谢谢。'
    )

    # Step 1: chat preprocessing restores the URL chain and plans url items.
    prep = await prepare_auto_citation_items(
        prompt=prompt,
        files=[],
        features={'auto_web_citation': True},
        user=_admin_user(),
        request=request,
        event_emitter=emitter,
    )
    assert prep.enabled is True
    assert prep.urls == [local_server.good_url, local_server.fail_url]
    assert [item['type'] for item in prep.items] == ['url', 'url']
    assert 'url_citation_fetch' in emitter.actions

    # Step 2: the real files/retrieval chain fetches and builds sources.
    form_data, flags = await _run_files_handler(prep.items, emitter)
    sources = flags['sources']

    # The good local page is the only evidence that survives.
    assert len(sources) == 1, sources
    good_source = sources[0]
    assert local_server.state.good_marker in good_source['document'][0]
    assert good_source['metadata'][0]['url'] == local_server.good_url
    assert good_source['source']['url'] == local_server.good_url
    assert good_source['source']['name'] == local_server.good_url

    # The mock failure endpoint was attempted, reported, and never became a source.
    assert local_server.hits_for('/good') >= 1
    assert local_server.hits_for('/fail') >= 1
    failures = flags['url_citation_failures']
    assert any(f['url'] == local_server.fail_url for f in failures)
    failed_events = emitter.data_for('url_citation_failed')
    assert len(failed_events) >= 1
    failed_event = next(e for e in failed_events if local_server.fail_url in e.get('url', ''))
    assert failed_event['error'] is True
    assert local_server.fail_url in failed_event['description']
    # No source/document may contain the mock failure body.
    for source in sources:
        assert 'MOCK_FAILURE_ENDPOINT_BODY' not in str(source)

    # Step 3: the context injected into the model-bound messages carries the
    # page body inside a numbered <source> citation with the page URL as name.
    source_ids: dict = {}
    messages = [{'role': 'user', 'content': prompt}]
    updated = await mw.apply_source_context_to_messages(
        request, messages, sources, source_ids, prompt
    )
    model_text = _message_text(updated)
    assert local_server.state.good_marker in model_text
    assert '<source id="1"' in model_text
    assert f'name="{local_server.good_url}"' in model_text
    assert 'resource-type="url"' in model_text
    # The original question is still present for the model.
    assert '请帮我核对这两个链接的内容' in model_text

    # Step 4: the final citation payload (what process_chat_payload emits as
    # events['sources'] and the Citations UI renders) exposes the URL citation.
    citations = [
        source
        for source in sources
        if source.get('source', {}).get('name', '') or source.get('source', {}).get('id', '')
    ]
    assert len(citations) == 1
    citation = citations[0]
    assert citation['source']['name'].startswith('http')
    assert citation['metadata'][0]['url'] == local_server.good_url
    assert local_server.state.good_marker in citation['document'][0]
    # Citation numbering was assigned for the model-facing <source> tag.
    assert source_ids


@pytest.mark.asyncio
async def test_mode_off_makes_no_network_request(monkeypatch, local_server):
    _install_chain_patches(monkeypatch)
    emitter = _RecordingEmitter()
    prompt = f'请看这个链接 {local_server.good_url} 但模式应该是关闭的。'

    prep = await prepare_auto_citation_items(
        prompt=prompt,
        files=[],
        features={'auto_web_citation': False},
        user=_admin_user(),
        request=_FakeRequest(),
        event_emitter=emitter,
    )
    assert prep.enabled is False
    assert prep.items == []
    assert emitter.events == []

    # Running the file handler with no items must not touch the server.
    _, flags = await _run_files_handler([], emitter)
    assert flags['sources'] == []
    assert local_server.total_hits() == 0
    assert 'url_citation_failed' not in emitter.actions


@pytest.mark.asyncio
async def test_urls_in_code_blocks_do_not_trigger_network(monkeypatch, local_server):
    _install_chain_patches(monkeypatch)
    emitter = _RecordingEmitter()
    prompt = (
        '代码里的链接不要抓取：\n'
        '```python\n'
        f'url = "{local_server.good_url}"\n'
        '```\n'
        '行内代码 `' + local_server.fail_url + '` 也不要。'
    )

    prep = await prepare_auto_citation_items(
        prompt=prompt,
        files=[],
        features={'auto_web_citation': True},
        user=_admin_user(),
        request=_FakeRequest(),
        event_emitter=emitter,
    )
    assert prep.items == []
    _, flags = await _run_files_handler([], emitter)
    assert flags['sources'] == []
    assert local_server.total_hits() == 0


@pytest.mark.asyncio
async def test_existing_attached_url_is_not_fetched_again(monkeypatch, local_server):
    _install_chain_patches(monkeypatch)
    emitter = _RecordingEmitter()
    embedded_marker = f'EMBEDDED_FILE_MARKER_{uuid.uuid4().hex}'
    # Shape produced by the frontend's explicit "load URL" flow after the
    # /process/url call: a full-context text file carrying the page content.
    existing_file = {
        'type': 'text',
        'name': local_server.good_url,
        'url': local_server.good_url,
        'context': 'full',
        'file': {
            'data': {'content': f'This is already uploaded content: {embedded_marker}'},
            'meta': {'name': local_server.good_url, 'source': local_server.good_url},
        },
    }
    prompt = f'总结这个我已经附加的页面 {local_server.good_url}'

    prep = await prepare_auto_citation_items(
        prompt=prompt,
        files=[existing_file],
        features={'auto_web_citation': True},
        user=_admin_user(),
        request=_FakeRequest(),
        event_emitter=emitter,
    )
    # Dedup against the explicit attachment: no new url item is planned.
    assert prep.items == []

    _, flags = await _run_files_handler([existing_file], emitter)
    sources = flags['sources']
    assert len(sources) == 1
    assert embedded_marker in sources[0]['document'][0]
    # The attached content is used directly; the live page is never re-fetched.
    assert local_server.hits_for('/good') == 0
    assert local_server.state.good_marker not in sources[0]['document'][0]


@pytest.mark.asyncio
async def test_ssrf_safety_validation_still_gates_fetch(monkeypatch, local_server):
    # With local web fetch disabled, loopback addresses are blocked by the
    # current validate_url() safety check before any network attempt.
    _install_chain_patches(monkeypatch, local_fetch=False)
    emitter = _RecordingEmitter()
    internal_url = 'http://127.0.0.1:1/secret-metadata'

    files = [{'type': 'url', 'url': internal_url, 'name': internal_url}]
    _, flags = await _run_files_handler(files, emitter)

    assert flags['sources'] == []
    assert any(f['url'] == internal_url for f in flags['url_citation_failures'])
    failed = emitter.data_for('url_citation_failed')
    assert len(failed) == 1
    assert 'Could not load' in failed[0]['description']
    # The acceptance server is on a different port and must not have been hit.
    assert local_server.total_hits() == 0


@pytest.mark.asyncio
async def test_more_than_cap_urls_are_capped_at_three(monkeypatch, local_server):
    _install_chain_patches(monkeypatch)
    emitter = _RecordingEmitter()
    # Reuse the same server for several distinct paths; unknown paths 404 but
    # the planning cap is what this scenario asserts.
    urls = [f'{local_server.base_url}/page-{i}' for i in range(7)]
    prompt = ' '.join(urls)

    prep = await prepare_auto_citation_items(
        prompt=prompt,
        files=[],
        features={'auto_web_citation': True},
        user=_admin_user(),
        request=_FakeRequest(),
        event_emitter=emitter,
    )
    assert len(prep.urls) == 3
    assert prep.urls == urls[:3]


@pytest.mark.asyncio
async def test_chat_web_upload_permission_boundary(monkeypatch):
    """Non-admin users need the same chat.web_upload permission as explicit URL loads."""
    import open_webui.utils.access_control as access_control
    from open_webui.models.config import Config

    async def _fake_config_get(key, default=None, **_kwargs):
        if key == 'user.permissions':
            return {'chat': {'web_upload': False}}
        return default

    async def _fake_has_permission(user_id, permission_key, default_permissions=None, db=None):  # noqa: ARG001
        if permission_key != 'chat.web_upload':
            return False
        chat_perms = (default_permissions or {}).get('chat', {})
        return bool(chat_perms.get('web_upload'))

    monkeypatch.setattr(Config, 'get', staticmethod(_fake_config_get))
    monkeypatch.setattr(access_control, 'has_permission', _fake_has_permission)

    from open_webui.models.users import UserModel

    now = 1_700_000_000
    denied_user = UserModel(
        id='user-denied-1',
        name='Denied User',
        email='denied@example.com',
        username='denied',
        role='user',
        profile_image_url='/static/favicon.png',
        created_at=now,
        updated_at=now,
        last_active_at=now,
    )

    denied = await prepare_auto_citation_items(
        prompt='see https://example.com/should-not-fetch',
        files=[],
        features={'auto_web_citation': True},
        user=denied_user,
        request=_FakeRequest(),
    )
    assert denied.enabled is False
    assert denied.items == []

    # Granting chat.web_upload lets the chain plan the URL item (no network in
    # prepare itself; fetching happens in the handler).
    async def _allow_has_permission(user_id, permission_key, default_permissions=None, db=None):
        return permission_key == 'chat.web_upload'

    monkeypatch.setattr(access_control, 'has_permission', _allow_has_permission)
    allowed = await prepare_auto_citation_items(
        prompt='see https://example.com/should-fetch',
        files=[],
        features={'auto_web_citation': True},
        user=denied_user,
        request=_FakeRequest(),
    )
    assert allowed.enabled is True
    assert [item['url'] for item in allowed.items] == ['https://example.com/should-fetch']

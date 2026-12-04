"""Integration tests against a local fake Brave LLM Context service.

A threaded HTTP server stands in for https://api.search.brave.com and records
every request it receives (path, headers and parsed query parameters). The
recorded requests are also dumped to a JSON file so the exact parameters sent
to Brave can be inspected after the run.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import open_webui.retrieval.web.brave_llm_context as brave_module
import pytest
import requests
from open_webui.retrieval.web.brave_llm_context import search_brave_llm_context

REQUEST_LOG_PATH = Path(__file__).parent / 'brave_fake_requests.json'

FAKE_GROUNDING = {
    'grounding': {
        'generic': [
            {
                'url': 'https://example.br/artigo-1',
                'title': 'Artigo em português 1',
                'snippets': ['Trecho um', 'Trecho dois'],
            },
            {
                'url': 'https://example.com/article-2',
                'title': 'English article 2',
                'snippets': ['English snippet'],
            },
        ]
    }
}


class FakeBraveHandler(BaseHTTPRequestHandler):
    # Populated by the fixture; controls status codes for scripted failures.
    scripted_statuses = []
    recorded_requests = []

    def log_message(self, *args):
        # Keep test output quiet.
        pass

    def _send_json(self, status_code, payload):
        body = json.dumps(payload).encode('utf-8')
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        record = {
            'method': 'GET',
            'path': parsed.path,
            'headers': {key: value for key, value in self.headers.items()},
            'params': {key: values[0] for key, values in parse_qs(parsed.query).items()},
        }
        self.recorded_requests.append(record)

        if self.scripted_statuses:
            status = self.scripted_statuses.pop(0)
            if status == 429:
                self._send_json(429, {'error': 'rate limited'})
                return
            if status >= 400:
                self._send_json(status, {'error': f'scripted failure {status}'})
                return

        self._send_json(200, FAKE_GROUNDING)


def dump_request_log():
    """Persist every request the fake Brave service has received so far."""
    REQUEST_LOG_PATH.write_text(
        json.dumps(FakeBraveHandler.recorded_requests, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )


@pytest.fixture(scope='module')
def fake_brave_server(request):
    server = ThreadingHTTPServer(('127.0.0.1', 0), FakeBraveHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f'http://{host}:{port}'

    original_url = brave_module.BRAVE_LLM_CONTEXT_URL
    original_sleep = brave_module.time.sleep
    brave_module.BRAVE_LLM_CONTEXT_URL = base_url + '/res/v1/llm/context'
    # Do not slow the suite down on the scripted 429 retry.
    brave_module.time.sleep = lambda seconds: None

    # Accumulate across all tests in the module; each record names the test
    # that produced it. Invalid-configuration tests intentionally add none.
    FakeBraveHandler.recorded_requests = []
    FakeBraveHandler.scripted_statuses = []

    yield FakeBraveHandler

    dump_request_log()
    brave_module.BRAVE_LLM_CONTEXT_URL = original_url
    brave_module.time.sleep = original_sleep
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def reset_recordings(fake_brave_server, request):
    fake_brave_server.scripted_statuses.clear()
    requests_before = len(fake_brave_server.recorded_requests)
    yield
    for record in fake_brave_server.recorded_requests[requests_before:]:
        record['test'] = request.node.name
    dump_request_log()


def requests_in_current_test(fake_brave_server, requests_before):
    return fake_brave_server.recorded_requests[requests_before:]


def last_request(fake_brave_server):
    assert fake_brave_server.recorded_requests, 'fake Brave service received no requests'
    return fake_brave_server.recorded_requests[-1]


class TestRequestsSentToBrave:
    def test_default_request_keeps_original_shape(self, fake_brave_server):
        results = search_brave_llm_context(
            api_key='test-key',
            query='perguntas em português',
            count=5,
            context_tokens=8192,
        )

        request = last_request(fake_brave_server)
        assert request['path'] == '/res/v1/llm/context'
        assert request['params'] == {
            'q': 'perguntas em português',
            'count': '5',
            'maximum_number_of_tokens': '8192',
        }
        assert request['headers']['X-Subscription-Token'] == 'test-key'

        # Response handling is unchanged: URLs, titles and joined snippets.
        assert [result.link for result in results] == [
            'https://example.br/artigo-1',
            'https://example.com/article-2',
        ]
        assert results[0].snippet == 'Trecho um\n\nTrecho dois'

    def test_configured_country_language_freshness_and_budget_are_sent(self, fake_brave_server):
        search_brave_llm_context(
            api_key='test-key',
            query='legislação brasileira',
            count=10,
            context_tokens=16384,
            country='br',
            search_lang='pt-BR',
            freshness='pm',
            tokens_per_url=2048,
        )

        params = last_request(fake_brave_server)['params']
        assert params == {
            'q': 'legislação brasileira',
            'count': '10',
            'maximum_number_of_tokens': '16384',
            'country': 'BR',
            'search_lang': 'pt-BR',
            'freshness': 'pm',
            'maximum_number_of_tokens_per_url': '2048',
        }

    def test_partial_configuration_only_sends_configured_params(self, fake_brave_server):
        search_brave_llm_context(
            api_key='test-key',
            query='história de portugal',
            count=3,
            context_tokens=4096,
            country='PT',
        )

        params = last_request(fake_brave_server)['params']
        assert params['country'] == 'PT'
        assert 'search_lang' not in params
        assert 'freshness' not in params
        assert 'maximum_number_of_tokens_per_url' not in params

    def test_invalid_configuration_never_reaches_brave(self, fake_brave_server):
        before = len(fake_brave_server.recorded_requests)
        with pytest.raises(ValueError, match='cannot exceed the total context token budget'):
            search_brave_llm_context(
                api_key='test-key',
                query='falha de validação',
                count=5,
                context_tokens=1024,
                tokens_per_url=4096,
            )
        assert requests_in_current_test(fake_brave_server, before) == []

    def test_invalid_country_never_reaches_brave(self, fake_brave_server):
        before = len(fake_brave_server.recorded_requests)
        with pytest.raises(ValueError, match='country'):
            search_brave_llm_context(
                api_key='test-key',
                query='falha de país',
                count=5,
                context_tokens=8192,
                country='Brazil',
            )
        assert requests_in_current_test(fake_brave_server, before) == []

    def test_multiple_distinct_requests_are_all_recorded(self, fake_brave_server):
        before = len(fake_brave_server.recorded_requests)
        search_brave_llm_context('k', 'primeira consulta', 5, context_tokens=8192)
        search_brave_llm_context(
            'k', 'segunda consulta', 5, context_tokens=8192, search_lang='pt'
        )
        search_brave_llm_context(
            'k', 'terceira consulta', 5, context_tokens=8192, freshness='pw'
        )

        current = requests_in_current_test(fake_brave_server, before)
        assert len(current) == 3
        queries = [request['params']['q'] for request in current]
        assert queries == ['primeira consulta', 'segunda consulta', 'terceira consulta']
        assert 'search_lang' not in current[0]['params']
        assert current[1]['params']['search_lang'] == 'pt'
        assert current[2]['params']['freshness'] == 'pw'


class TestFailureHandling:
    def test_rate_limited_request_is_retried_and_succeeds(self, fake_brave_server):
        fake_brave_server.scripted_statuses[:] = [429]
        before = len(fake_brave_server.recorded_requests)

        results = search_brave_llm_context('k', 'consulta com retry', 5, context_tokens=8192)

        current = requests_in_current_test(fake_brave_server, before)
        assert len(results) == 2
        assert len(current) == 2
        # Both attempts carry the same validated parameters.
        for request in current:
            assert request['params']['q'] == 'consulta com retry'
            assert request['params']['maximum_number_of_tokens'] == '8192'

    def test_server_error_is_raised_without_retries(self, fake_brave_server):
        fake_brave_server.scripted_statuses[:] = [500]
        before = len(fake_brave_server.recorded_requests)

        with pytest.raises(requests.HTTPError):
            search_brave_llm_context('k', 'consulta com falha', 5, context_tokens=8192)

        assert len(requests_in_current_test(fake_brave_server, before)) == 1

    def test_domain_filter_still_applies_to_response(self, fake_brave_server):
        results = search_brave_llm_context(
            'k',
            'consulta filtrada',
            5,
            filter_list=['example.com'],
            context_tokens=8192,
        )

        assert [result.link for result in results] == ['https://example.com/article-2']

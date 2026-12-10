"""Tests for the Brave LLM Context search source.

A local stub HTTP server stands in for api.search.brave.com and records every
incoming request, so tests can assert on the exact query string Brave receives.
Run with the backend package importable, e.g.:

    PYTHONPATH=backend:/tmp/brave-deps python3 -m pytest test/test_brave_llm_context.py -v
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from open_webui.retrieval.web import brave_llm_context as brave_mod
from open_webui.retrieval.web.brave_llm_context import search_brave_llm_context

STUB_GROUNDING = {
    'grounding': {
        'generic': [
            {
                'url': 'https://example.com/br/receita',
                'title': 'Receita brasileira',
                'snippets': ['primeiro trecho', 'segundo trecho'],
            },
            {
                'url': 'https://blocked.example/fora',
                'title': 'Bloqueado',
                'snippets': ['nao deve aparecer'],
            },
        ]
    }
}


class _RecordingHandler(BaseHTTPRequestHandler):
    # Populated by the fixture per server instance.
    requests: list[dict] = []
    status_override: dict = {}

    def log_message(self, *args):  # silence test server logging
        pass

    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        record = {
            'path': parsed.path,
            'query': parse_qs(parsed.query, keep_blank_values=True),
            'headers': {
                'X-Subscription-Token': self.headers.get('X-Subscription-Token'),
                'Accept': self.headers.get('Accept'),
            },
        }
        type(self).requests.append(record)

        forced = type(self).status_override.pop(None, None)
        if forced is not None:
            self._send(forced, {'error': 'forced'})
            return

        self._send(200, STUB_GROUNDING)


@pytest.fixture
def stub_brave():
    server = HTTPServer(('127.0.0.1', 0), _RecordingHandler)
    _RecordingHandler.requests = []
    _RecordingHandler.status_override = {}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    original_url = brave_mod.BRAVE_LLM_CONTEXT_URL
    brave_mod.BRAVE_LLM_CONTEXT_URL = f'http://127.0.0.1:{server.server_port}/res/v1/llm/context'
    try:
        yield _RecordingHandler
    finally:
        brave_mod.BRAVE_LLM_CONTEXT_URL = original_url
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _first_query(stub):
    assert len(stub.requests) == 1
    return stub.requests[0]['query']


def test_unconfigured_keeps_original_request_shape(stub_brave):
    """No optional config -> only q, count, maximum_number_of_tokens are sent."""
    results = search_brave_llm_context('test-key', 'pergunta em portugues', 5)

    query = _first_query(stub_brave)
    assert set(query.keys()) == {'q', 'count', 'maximum_number_of_tokens'}
    assert query['q'] == ['pergunta em portugues']
    assert query['count'] == ['5']
    assert query['maximum_number_of_tokens'] == ['8192']
    assert stub_brave.requests[0]['path'] == '/res/v1/llm/context'
    assert stub_brave.requests[0]['headers']['X-Subscription-Token'] == 'test-key'

    # Response handling (URLs, joined snippets, count cap) is unchanged.
    assert len(results) == 2
    assert results[0].link == 'https://example.com/br/receita'
    assert results[0].snippet == 'primeiro trecho\n\nsegundo trecho'


def test_all_options_are_sent_as_brave_named_params(stub_brave):
    search_brave_llm_context(
        'test-key',
        'receita',
        3,
        context_tokens=16384,
        country='br',
        search_language='pt_br',
        freshness='pw',
        snippet_tokens=4096,
    )

    query = _first_query(stub_brave)
    assert query['country'] == ['BR']
    assert query['search_lang'] == ['pt-BR']
    assert query['freshness'] == ['pw']
    assert query['maximum_number_of_snippet_tokens'] == ['4096']
    assert query['maximum_number_of_tokens'] == ['16384']
    assert query['q'] == ['receita']
    assert query['count'] == ['3']


def test_blank_options_are_omitted(stub_brave):
    """Empty strings from the admin UI must not reach Brave as blank params."""
    search_brave_llm_context(
        'test-key',
        'receita',
        3,
        country='  ',
        search_language='',
        freshness='',
        snippet_tokens=0,
    )

    query = _first_query(stub_brave)
    assert 'country' not in query
    assert 'search_lang' not in query
    assert 'freshness' not in query
    assert 'maximum_number_of_snippet_tokens' not in query
    assert set(query.keys()) == {'q', 'count', 'maximum_number_of_tokens'}


def test_freshness_accepts_presets_and_day_counts(stub_brave):
    for freshness, expected in [
        ('PD', 'pd'),
        ('py', 'py'),
        ('7d', '7d'),
        ('30D', '30d'),
    ]:
        stub_brave.requests.clear()
        search_brave_llm_context('k', 'q', 3, freshness=freshness)
        assert _first_query(stub_brave)['freshness'] == [expected]


def test_retry_once_on_429(stub_brave):
    stub_brave.status_override[None] = 429
    results = search_brave_llm_context('test-key', 'receita', 3)

    assert len(stub_brave.requests) == 2  # original + one retry
    assert results[0].link == 'https://example.com/br/receita'


def test_filter_list_still_applied_to_response(stub_brave):
    results = search_brave_llm_context(
        'test-key',
        'receita',
        5,
        filter_list=[],  # empty list is treated as no filter
    )
    assert len(results) == 2

    results = search_brave_llm_context(
        'test-key',
        'receita',
        5,
        filter_list=['example.com'],
    )
    assert [r.link for r in results] == ['https://example.com/br/receita']


@pytest.mark.parametrize(
    'kwargs',
    [
        {'country': 'BRA'},
        {'country': '12'},
        {'country': 'b!'},
        {'search_language': 'por'},
        {'search_language': 'p'},
        {'freshness': 'px'},
        {'freshness': '0d'},
        {'freshness': 'week'},
        {'snippet_tokens': 512},  # below minimum
        {'snippet_tokens': 9000},  # exceeds default 8192 total budget
        {'context_tokens': 512},  # below Brave minimum
        {'context_tokens': 40000},  # above Brave maximum
    ],
)
def test_invalid_configuration_raises_before_request(stub_brave, kwargs):
    with pytest.raises(ValueError):
        search_brave_llm_context('test-key', 'receita', 3, **kwargs)
    assert stub_brave.requests == []  # nothing was sent to Brave


def test_snippet_budget_must_not_exceed_configured_total(stub_brave):
    with pytest.raises(ValueError, match='cannot exceed'):
        search_brave_llm_context(
            'test-key',
            'receita',
            3,
            context_tokens=2048,
            snippet_tokens=4096,
        )
    assert stub_brave.requests == []

    # Boundary: equal to the total budget is allowed.
    search_brave_llm_context(
        'test-key', 'receita', 3, context_tokens=4096, snippet_tokens=4096
    )
    assert _first_query(stub_brave)['maximum_number_of_snippet_tokens'] == ['4096']


def test_boolean_rejected_as_token_budget(stub_brave):
    with pytest.raises(ValueError):
        search_brave_llm_context('test-key', 'q', 3, snippet_tokens=True)
    with pytest.raises(ValueError):
        search_brave_llm_context('test-key', 'q', 3, context_tokens=True)
    assert stub_brave.requests == []


def test_http_error_still_raised(stub_brave):
    import requests

    stub_brave.status_override[None] = 500
    with pytest.raises(requests.HTTPError):
        search_brave_llm_context('test-key', 'q', 3)


def test_router_style_config_shape_is_supported(stub_brave):
    """The router passes stored config through ``value or None``.

    Blank strings and 0 from the DB/admin UI must behave like "unset", while
    populated values flow through unchanged.
    """

    def invoke(router_config):
        return search_brave_llm_context(
            'test-key',
            'pergunta',
            3,
            context_tokens=router_config['context_tokens'],
            country=router_config['country'] or None,
            search_language=router_config['language'] or None,
            freshness=router_config['freshness'] or None,
            snippet_tokens=router_config['snippet_tokens'] or None,
        )

    # Everything blank/unset -> original three-param shape.
    invoke({'context_tokens': 8192, 'country': '', 'language': '', 'freshness': '', 'snippet_tokens': 0})
    query = _first_query(stub_brave)
    assert set(query.keys()) == {'q', 'count', 'maximum_number_of_tokens'}

    # Populated admin-style values -> Brave params, normalised.
    stub_brave.requests.clear()
    invoke(
        {
            'context_tokens': 8192,
            'country': 'br',
            'language': 'pt-BR',
            'freshness': 'PM',
            'snippet_tokens': 2048,
        }
    )
    query = _first_query(stub_brave)
    assert query['country'] == ['BR']
    assert query['search_lang'] == ['pt-BR']
    assert query['freshness'] == ['pm']
    assert query['maximum_number_of_snippet_tokens'] == ['2048']

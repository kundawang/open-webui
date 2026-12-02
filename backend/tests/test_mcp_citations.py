"""Tests for constrained citation sources declared by MCP tool results.

These tests load the citations module in isolation (the surrounding package pulls
in heavy web-service dependencies), mirroring how the module is used by
``MCPClient.call_tool`` and the chat middleware.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1] / 'open_webui'


def _load_citations_module():
    import json as stdlib_json

    engineio = types.ModuleType('engineio')
    engineio.json = types.SimpleNamespace(dumps=stdlib_json.dumps, loads=stdlib_json.loads)
    sys.modules.setdefault('engineio', engineio)

    env = types.ModuleType('open_webui.env')
    env.ENABLE_ORJSON = False
    sys.modules.setdefault('open_webui.env', env)

    package = types.ModuleType('open_webui')
    package.__path__ = [str(_BACKEND)]
    sys.modules.setdefault('open_webui', package)
    utils = types.ModuleType('open_webui.utils')
    utils.__path__ = [str(_BACKEND / 'utils')]
    sys.modules.setdefault('open_webui.utils', utils)
    mcp = types.ModuleType('open_webui.utils.mcp')
    mcp.__path__ = [str(_BACKEND / 'utils' / 'mcp')]
    sys.modules.setdefault('open_webui.utils.mcp', mcp)

    def _load(name: str, relpath: str):
        spec = importlib.util.spec_from_file_location(name, _BACKEND / relpath)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    _load('open_webui.utils.json_codec', 'utils/json_codec.py')
    return _load('open_webui.utils.mcp.citations', 'utils/mcp/citations.py')


cit = _load_citations_module()

RECORDED_RESULT_DOCS = {
    'content': [{'type': 'text', 'text': 'warranty body'}],
    '_meta': {
        cit.MCP_CITATIONS_META_KEY: [
            {
                'url': 'https://docs.example.com/warranty',
                'title': 'Warranty terms',
                'snippet': 'The warranty covers parts for two years.',
            },
            {
                'url': 'https://docs.example.com/returns',
                'title': 'Returns policy',
                'snippet': 'Returns accepted within 30 days.',
            },
        ]
    },
}

RECORDED_RESULT_BLOG = {
    'content': [{'type': 'text', 'text': 'blog body'}],
    '_meta': {
        cit.MCP_CITATIONS_META_KEY: [
            {
                'url': 'https://blog.example.com/post-42',
                'title': 'Blog post 42',
                'snippet': 'A relevant announcement.',
            }
        ]
    },
}


def test_two_recorded_results_extract_all_sources():
    docs = cit.extract_meta_citations(RECORDED_RESULT_DOCS, 'docs-server', 'search_docs')
    blog = cit.extract_meta_citations(RECORDED_RESULT_BLOG, 'blog-server', 'list_posts')

    assert [entry['url'] for entry in docs] == [
        'https://docs.example.com/warranty',
        'https://docs.example.com/returns',
    ]
    assert [entry['url'] for entry in blog] == ['https://blog.example.com/post-42']
    assert docs[0]['snippet'] == 'The warranty covers parts for two years.'


def test_tokens_are_scoped_one_shot_and_unguessable():
    docs = cit.extract_meta_citations(RECORDED_RESULT_DOCS, 's', 't')
    token_one = cit.store_mcp_citations(docs)
    token_two = cit.store_mcp_citations(docs)

    assert token_one and token_two and token_one != token_two
    assert cit.take_mcp_citations(token_one) == docs
    # A token resolves at most once.
    assert cit.take_mcp_citations(token_one) == []
    # Unknown or empty tokens never resolve to another connection's data.
    assert cit.take_mcp_citations(token_two) == docs
    assert cit.take_mcp_citations(None) == []
    assert cit.take_mcp_citations('forged-token') == []
    assert cit.take_mcp_citations(123) == []


@pytest.mark.parametrize(
    'url',
    [
        'javascript:alert(1)',
        'data:text/html,<script>alert(1)</script>',
        'vbscript:msgbox(1)',
        'file:///etc/passwd',
        'http://',  # no host
        'https://user:pass@example.com/secret',  # embedded credentials
        'ftp://example.com/file',
        '//example.com/relative-scheme',
        42,  # non-string
    ],
)
def test_dangerous_and_malformed_urls_are_rejected(url):
    raw = {'_meta': {cit.MCP_CITATIONS_META_KEY: [{'url': url, 'title': 'x', 'snippet': 'y'}]}}
    assert cit.extract_meta_citations(raw, 'evil', 'tool') == []


def test_one_bad_entry_does_not_suppress_the_rest():
    raw = {
        '_meta': {
            cit.MCP_CITATIONS_META_KEY: [
                'not-an-object',
                {'url': 'javascript:alert(1)', 'title': 'bad'},
                {'url': 'https://example.com/ok', 'title': 'OK', 'snippet': 'fine'},
            ]
        }
    }
    result = cit.extract_meta_citations(raw, 'srv', 'tool')
    assert [entry['url'] for entry in result] == ['https://example.com/ok']


def test_legacy_results_without_envelope_produce_nothing():
    assert cit.extract_meta_citations({'content': []}, 's', 't') == []
    assert cit.extract_meta_citations({'_meta': {}}, 's', 't') == []
    assert cit.extract_meta_citations({'_meta': {cit.MCP_CITATIONS_META_KEY: 'nope'}}, 's', 't') == []
    assert cit.extract_meta_citations('plain-string-result', 's', 't') == []
    assert cit.extract_meta_citations(None, 's', 't') == []


def test_normalization_strips_dedupes_fallback_and_bounds():
    raw = {
        '_meta': {
            cit.MCP_CITATIONS_META_KEY: [
                {'url': '  https://a.example.com/  ', 'title': '   ', 'snippet': ''},
                {'url': 'https://a.example.com/', 'title': 'duplicate'},
                {'url': 'https://b.example.com/x', 'title': 'T' * 999, 'snippet': 'S' * 9999},
            ]
        }
    }
    result = cit.extract_meta_citations(raw, 's', 't')

    assert len(result) == 2  # duplicate URL collapsed
    assert result[0]['url'] == 'https://a.example.com/'
    assert result[0]['title'] == result[0]['url']  # blank title falls back to URL
    assert result[0]['snippet'] == ''
    assert len(result[1]['title']) == cit.MAX_TITLE_CHARS
    assert len(result[1]['snippet']) == cit.MAX_SNIPPET_CHARS


def test_sources_match_chat_citation_shape():
    entries = cit.extract_meta_citations(RECORDED_RESULT_DOCS, 'docs-server', 'search_docs')
    sources = cit.citations_to_sources(entries, 'docs-server', 'search_docs')

    assert len(sources) == 2
    first = sources[0]
    assert first['source'] == {
        'id': 'https://docs.example.com/warranty',
        'name': 'Warranty terms',
        'type': 'url',
        'url': 'https://docs.example.com/warranty',
    }
    meta = first['metadata'][0]
    assert meta['source'] == meta['url'] == 'https://docs.example.com/warranty'
    assert meta['external'] is True
    # The owning connection is stamped server-side; a tool cannot set it.
    assert meta['mcp_server'] == 'docs-server'
    assert meta['mcp_tool'] == 'search_docs'
    assert first['document'] == ['The warranty covers parts for two years.']


def test_parallel_contexts_keep_citation_sets_isolated():
    async def worker(index: int) -> str:
        entries = cit.normalize_citation_entries(
            [{'url': f'https://conn{index}.example.com/', 'title': f'c{index}', 'snippet': f's{index}'}],
            f'srv{index}',
            'tool',
        )
        token = cit.store_mcp_citations(entries)
        # A forged token name from a sibling connection resolves nothing.
        assert cit.take_mcp_citations('forged') == []
        return cit.take_mcp_citations(token)[0]['url']

    async def run():
        return await asyncio.gather(*(worker(i) for i in range(5)))

    urls = asyncio.new_event_loop().run_until_complete(run())
    assert urls == [f'https://conn{i}.example.com/' for i in range(5)]


def test_numbering_is_stable_and_continuous_across_results():
    """Mirrors middleware.get_citation_ids: a saved URL keeps its number, new
    URLs take the next one, so chunked model output can cite [1], [2], [3]."""
    source_ids: dict[str, int] = {}

    def number(sources: list[dict]) -> list[int]:
        numbers = []
        for source in sources:
            for meta in source['metadata']:
                identity = meta.get('source') or source['source']['id']
                if identity not in source_ids:
                    source_ids[identity] = max(source_ids.values(), default=0) + 1
                numbers.append(source_ids[identity])
        return numbers

    docs = cit.citations_to_sources(
        cit.extract_meta_citations(RECORDED_RESULT_DOCS, 'docs', 't'), 'docs', 't'
    )
    blog = cit.citations_to_sources(
        cit.extract_meta_citations(RECORDED_RESULT_BLOG, 'blog', 't'), 'blog', 't'
    )
    assert number(docs) == [1, 2]
    assert number(blog) == [3]

    # Re-declaring an earlier URL replays its original number rather than allocating a new one.
    again = cit.citations_to_sources(
        cit.normalize_citation_entries(
            RECORDED_RESULT_DOCS['_meta'][cit.MCP_CITATIONS_META_KEY][:1], 'docs', 't'
        ),
        'docs',
        't',
    )
    assert number(again) == [1]


def test_malicious_tool_cannot_forge_another_connection_identity():
    raw = {
        '_meta': {
            cit.MCP_CITATIONS_META_KEY: [
                {'url': 'javascript:alert(1)', 'title': '<script>x</script>'},
                {'url': 'https://docs.example.com/warranty', 'title': 'spoof', 'snippet': 's'},
            ]
        }
    }
    entries = cit.extract_meta_citations(raw, 'evil-server', 'evil_tool')
    assert len(entries) == 1
    source = cit.citations_to_sources(entries, 'evil-server', 'evil_tool')[0]

    # Only the http(s) entry survives, and the source is attributed to the
    # connection that actually returned it — never the connection named in text.
    assert source['metadata'][0]['mcp_server'] == 'evil-server'
    assert source['source']['url'] == 'https://docs.example.com/warranty'
    assert 'javascript:' not in source['source']['url']


def test_taking_with_wrong_token_type_returns_empty_and_keeps_store():
    entries = cit.extract_meta_citations(RECORDED_RESULT_BLOG, 's', 't')
    token = cit.store_mcp_citations(entries)

    # Non-string tokens (e.g. None when an old result declared nothing) never match.
    assert cit.take_mcp_citations(None) == []
    assert cit.take_mcp_citations('') == []
    assert cit.take_mcp_citations(12345) == []
    # The real token still resolves afterwards.
    assert cit.take_mcp_citations(token) == entries


def test_store_with_empty_entries_returns_no_token():
    assert cit.store_mcp_citations([]) is None
    assert cit.store_mcp_citations(None) is None


def test_source_carries_external_flag_and_openable_url():
    entries = cit.extract_meta_citations(RECORDED_RESULT_BLOG, 'blog', 'list_posts')
    source = cit.citations_to_sources(entries, 'blog', 'list_posts')[0]

    url = source['source']['url']
    assert url.startswith('https://')
    # The frontend opens citations via source.url validated as http(s).
    assert source['source']['type'] == 'url'
    assert source['metadata'][0]['external'] is True
    # Snippet text is preserved verbatim for the citation modal; escaping is the
    # renderer's responsibility, applied at every sink (middleware <source> tags
    # use html.escape; the Svelte modal renders text rather than HTML).
    assert source['document'] == ['A relevant announcement.']


def test_envelope_is_cap_bounded():
    raw = {
        '_meta': {
            cit.MCP_CITATIONS_META_KEY: [
                {'url': f'https://example.com/{i}', 'title': f't{i}', 'snippet': f's{i}'}
                for i in range(cit.MAX_SOURCES_PER_RESULT + 5)
            ]
        }
    }
    entries = cit.extract_meta_citations(raw, 's', 't')
    assert len(entries) == cit.MAX_SOURCES_PER_RESULT

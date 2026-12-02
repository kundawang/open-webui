"""Unit tests for the auto web-citation URL parsing/planning rules.

These tests exercise only ``open_webui.utils.web_citations`` (stdlib-only at
import time) and the hardened ``open_webui.utils.misc.extract_urls`` wrapper,
so they run without any network or database.
"""

from __future__ import annotations

import pytest
from open_webui.utils.misc import extract_urls
from open_webui.utils.web_citations import (
    MAX_AUTO_WEB_CITATION_URLS,
    build_url_citation_items,
    canonicalize_url,
    explicit_feature_enabled,
    extract_citation_urls,
    iter_existing_citation_urls,
    mask_code_regions,
    mode_is_enabled,
    plan_citation_urls,
)


class TestExtraction:
    def test_only_real_http_https_schemes(self):
        text = (
            'see https://example.com/ok and http://example.org/ok2 '
            'ftp://files.example.com/x magnet:?xt=urn:btih:abc '
            'not a url www.example.com and HTTPS://UPPER.example/Path'
        )
        urls = extract_citation_urls(text, limit=None)
        assert 'https://example.com/ok' in urls
        assert 'http://example.org/ok2' in urls
        assert 'https://upper.example/Path' in urls  # scheme+host lowercased
        assert all(not u.startswith('ftp') for u in urls)
        assert all('magnet' not in u for u in urls)
        # Bare domains without a scheme are not treated as URLs.
        assert not any('www.example.com' == u for u in urls)

    @pytest.mark.parametrize(
        'raw,expected',
        [
            ('https://example.com/a.', 'https://example.com/a'),
            ('https://example.com/a,', 'https://example.com/a'),
            ('https://example.com/a;', 'https://example.com/a'),
            ('https://example.com/a:', 'https://example.com/a'),
            ('https://example.com/a!?', 'https://example.com/a'),
            ('https://example.com/a。', 'https://example.com/a'),
            ('https://example.com/a，', 'https://example.com/a'),
            ('https://example.com/a！', 'https://example.com/a'),
            ('https://example.com/a？', 'https://example.com/a'),
            ('https://example.com/a；', 'https://example.com/a'),
            ('https://example.com/a：', 'https://example.com/a'),
            ('https://example.com/a、', 'https://example.com/a'),
            ('https://example.com/a…', 'https://example.com/a'),
        ],
    )
    def test_trailing_sentence_punctuation_stripped(self, raw, expected):
        assert canonicalize_url(raw) == expected

    def test_markdown_and_prose_wrappers_stripped(self):
        # A leading wrapper character means the token was not a bare scheme URL;
        # extraction always starts at the scheme, so only trailing wrappers matter.
        assert canonicalize_url('(https://example.com/page)') is None
        assert canonicalize_url('https://example.com/page)') == 'https://example.com/page'
        assert canonicalize_url('https://example.com/page）') == 'https://example.com/page'
        assert canonicalize_url('https://example.com/page”.') == 'https://example.com/page'
        assert canonicalize_url('https://example.com/page》') == 'https://example.com/page'

    def test_balanced_parentheses_are_part_of_url(self):
        wiki = 'https://en.wikipedia.org/wiki/Foo_(bar)'
        assert canonicalize_url(wiki) == wiki
        text = 'read https://en.wikipedia.org/wiki/Foo_(bar) now.'
        assert extract_citation_urls(text, limit=None) == [wiki]

    def test_cjk_prose_glued_after_url_is_cut_at_punctuation(self):
        # No whitespace between the link, the Chinese sentence mark and the
        # following clause — the URL must end at the CJK punctuation.
        text = '请看 https://example.com/good。失败端点 https://example.com/fail 谢谢！'
        assert extract_citation_urls(text, limit=None) == [
            'https://example.com/good',
            'https://example.com/fail',
        ]

    def test_normalization_dedup(self):
        text = ' '.join(
            [
                'https://Example.com:443/a#frag',
                'https://example.com/a/',
                'HTTPS://EXAMPLE.COM/a',
                'http://example.com:80/a',
            ]
        )
        # Case/default-port/trailing-slash/fragment normalize away within the
        # same scheme; http vs https remain distinct origins.
        assert extract_citation_urls(text, limit=None) == [
            'https://example.com/a',
            'http://example.com/a',
        ]

    def test_query_strings_are_not_collapsed(self):
        urls = extract_citation_urls('https://example.com/p?x=1 https://example.com/p?y=2', limit=None)
        assert urls == ['https://example.com/p?x=1', 'https://example.com/p?y=2']

    def test_first_seen_order_preserved(self):
        text = 'https://a.example.com https://b.example.com https://a.example.com https://c.example.com'
        assert extract_citation_urls(text, limit=None) == [
            'https://a.example.com/',
            'https://b.example.com/',
            'https://c.example.com/',
        ]

    def test_fixed_cap_applies_after_dedup(self):
        text = ' '.join(f'https://s{i}.example.com/p' for i in range(10))
        assert extract_citation_urls(text) == [
            f'https://s{i}.example.com/p' for i in range(MAX_AUTO_WEB_CITATION_URLS)
        ]
        assert MAX_AUTO_WEB_CITATION_URLS == 3

    def test_cap_can_be_disabled(self):
        text = ' '.join(f'https://s{i}.example.com' for i in range(6))
        assert len(extract_citation_urls(text, limit=None)) == 6

    def test_empty_and_garbage_input(self):
        assert extract_citation_urls('') == []
        assert extract_citation_urls(None) == []
        assert extract_citation_urls('no links here') == []
        assert canonicalize_url('not a url') is None
        assert canonicalize_url('ftp://example.com') is None
        assert canonicalize_url('https://') is None


class TestCodeRegions:
    def test_fenced_backtick_block_excluded(self):
        text = (
            'Here is code:\n'
            '```python\n'
            'print("https://inside-fence.example.com")\n'
            '```\n'
            'And the real link https://outside.example.com.'
        )
        urls = extract_citation_urls(text, limit=None)
        assert urls == ['https://outside.example.com/']
        assert not any('inside-fence' in u for u in urls)

    def test_fenced_tilde_block_excluded(self):
        text = '~~~\nhttps://tilde-code.example.com\n~~~\nsee https://real.example.com'
        urls = extract_citation_urls(text, limit=None)
        assert urls == ['https://real.example.com/']

    def test_unterminated_fence_masks_to_end(self):
        text = '```\nhttps://incomplete.example.com\nmore code'
        assert extract_citation_urls(text, limit=None) == []

    def test_inline_code_span_excluded(self):
        text = 'Use `https://inline-code.example.com` but open https://real.example.com instead.'
        urls = extract_citation_urls(text, limit=None)
        assert urls == ['https://real.example.com/']

    def test_code_masking_keeps_newlines(self):
        masked = mask_code_regions('a\n```\nhttps://x.example\n```\nb')
        assert masked.count('\n') == 4
        assert 'https://x.example' not in masked


class TestExistingFilesDedup:
    def test_iter_urls_from_various_file_shapes(self):
        files = [
            {'type': 'url', 'url': 'https://explicit-url-item.example.com/'},
            {'type': 'text', 'name': 'https://named.example.com'},
            {
                'type': 'text',
                'name': 'Loaded page',
                'file': {'meta': {'name': 'Loaded page', 'source': 'https://meta-source.example.com'}},
            },
            {
                'type': 'file',
                'id': 'f-1',
                'file': {'data': {'metadata': {'source': 'https://data-meta.example.com'}}},
            },
            {'type': 'file', 'id': 'f-2', 'url': 'f-2'},  # file id, not a URL
        ]
        found = set(iter_existing_citation_urls(files))
        assert 'https://explicit-url-item.example.com/' in found
        assert 'https://named.example.com/' in found
        assert 'https://meta-source.example.com/' in found
        assert 'https://data-meta.example.com/' in found

    def test_plan_skips_urls_already_attached(self):
        prompt = (
            'compare https://attached.example.com with '
            'https://new-page.example.com and https://attached.example.com/'
        )
        files = [
            {
                'type': 'text',
                'name': 'attached',
                'file': {'meta': {'source': 'https://attached.example.com/'}},
            }
        ]
        assert plan_citation_urls(prompt, files) == ['https://new-page.example.com/']

    def test_plan_keeps_distinct_path_on_same_host(self):
        # The attached file is the root page; a link to /article is a new page.
        prompt = 'read https://same.example.com/article'
        files = [{'type': 'text', 'file': {'meta': {'source': 'https://same.example.com/'}}}]
        assert plan_citation_urls(prompt, files) == ['https://same.example.com/article']

    def test_build_items_shape_and_cap(self):
        prompt = ' '.join(f'https://p{i}.example.com' for i in range(8))
        items = build_url_citation_items(prompt, [])
        assert len(items) == MAX_AUTO_WEB_CITATION_URLS
        assert all(set(item) == {'type', 'url', 'name'} and item['type'] == 'url' for item in items)
        assert items[0]['name'] == items[0]['url']

    def test_extract_urls_misc_wrapper_is_hardened(self):
        assert extract_urls('see https://wrapper.example.com. and `https://code.example.com`') == [
            'https://wrapper.example.com/'
        ]


class TestModeResolution:
    def test_explicit_feature_flag_overrides_everything(self):
        assert explicit_feature_enabled({'auto_web_citation': True}) is True
        assert explicit_feature_enabled({'auto_web_citation': False}) is False
        assert explicit_feature_enabled({}) is None
        assert explicit_feature_enabled(None) is None

    def test_precedence_flag_config_env(self):
        assert mode_is_enabled({'auto_web_citation': False}, config_value=True, env_default=True) is False
        assert mode_is_enabled({'auto_web_citation': True}, config_value=False, env_default=False) is True
        assert mode_is_enabled({}, config_value=False, env_default=True) is False
        assert mode_is_enabled({}, config_value=True, env_default=False) is True
        assert mode_is_enabled({}, config_value=None, env_default=False) is False

    def test_env_default_parsing(self, monkeypatch):
        monkeypatch.delenv('ENABLE_AUTO_WEB_CITATION', raising=False)
        assert mode_is_enabled({}, None) is True  # restored legacy default: on
        monkeypatch.setenv('ENABLE_AUTO_WEB_CITATION', 'false')
        assert mode_is_enabled({}, None) is False
        monkeypatch.setenv('ENABLE_AUTO_WEB_CITATION', '1')
        assert mode_is_enabled({}, None) is True

"""Unit tests for Brave LLM Context parameter building and validation.

These tests cover the option validator and query-param builder directly,
including every documented range and the relationship between the per-source
snippet budget and the overall token budget.
"""

import pytest
from open_webui.retrieval.web.brave_llm_context import (
    CONTEXT_TOKENS_MAX,
    CONTEXT_TOKENS_MIN,
    COUNT_MAX,
    COUNT_MIN,
    TOKENS_PER_URL_MAX,
    TOKENS_PER_URL_MIN,
    build_brave_llm_context_params,
    validate_brave_llm_context_options,
)


class TestDefaultRequestShape:
    """When nothing optional is configured the request must keep its old shape."""

    def test_only_q_count_and_token_budget_are_sent(self):
        params = build_brave_llm_context_params(
            query='recursos em português',
            count=5,
            context_tokens=8192,
        )
        assert params == {
            'q': 'recursos em português',
            'count': 5,
            'maximum_number_of_tokens': 8192,
        }

    def test_none_and_empty_options_are_omitted(self):
        params = build_brave_llm_context_params(
            query='q',
            count=3,
            context_tokens=4096,
            country=None,
            search_lang='',
            freshness='   ',
            tokens_per_url=None,
        )
        assert set(params) == {'q', 'count', 'maximum_number_of_tokens'}

    def test_boundary_count_and_token_values_are_accepted(self):
        validate_brave_llm_context_options(
            count=COUNT_MIN,
            context_tokens=CONTEXT_TOKENS_MIN,
        )
        validate_brave_llm_context_options(
            count=COUNT_MAX,
            context_tokens=CONTEXT_TOKENS_MAX,
        )


class TestConfiguredOptions:
    def test_all_options_are_mapped_to_brave_parameter_names(self):
        params = build_brave_llm_context_params(
            query='imposto de renda 2026',
            count=10,
            context_tokens=16384,
            country='br',
            search_lang='pt-BR',
            freshness='pm',
            tokens_per_url=2048,
        )
        assert params == {
            'q': 'imposto de renda 2026',
            'count': 10,
            'maximum_number_of_tokens': 16384,
            'country': 'BR',
            'search_lang': 'pt-BR',
            'freshness': 'pm',
            'maximum_number_of_tokens_per_url': 2048,
        }

    def test_country_is_uppercased_and_whitespace_is_stripped(self):
        params = build_brave_llm_context_params(
            'q', 5, 8192, country=' all ', search_lang=' pt-br '
        )
        assert params['country'] == 'ALL'
        assert params['search_lang'] == 'pt-br'

    @pytest.mark.parametrize('freshness', ['pd', 'pw', 'pm', 'py'])
    def test_freshness_presets_are_accepted(self, freshness):
        params = build_brave_llm_context_params('q', 5, 8192, freshness=freshness)
        assert params['freshness'] == freshness

    def test_custom_freshness_range_is_accepted(self):
        params = build_brave_llm_context_params(
            'q', 5, 8192, freshness='2026-01-01to2026-06-30'
        )
        assert params['freshness'] == '2026-01-01to2026-06-30'

    @pytest.mark.parametrize(
        'search_lang',
        ['en', 'pt', 'pt-BR', 'zh-hans', 'fr-CA'],
    )
    def test_language_codes_are_accepted(self, search_lang):
        params = build_brave_llm_context_params('q', 5, 8192, search_lang=search_lang)
        assert params['search_lang'] == search_lang


class TestInvalidConfiguration:
    """Each invalid value must raise ValueError naming the offending parameter."""

    @pytest.mark.parametrize('bad_count', [0, COUNT_MAX + 1, -1, 3.5, '5', True, None])
    def test_bad_count_is_rejected(self, bad_count):
        with pytest.raises(ValueError, match='count'):
            validate_brave_llm_context_options(count=bad_count, context_tokens=8192)

    @pytest.mark.parametrize(
        'bad_tokens',
        [CONTEXT_TOKENS_MIN - 1, CONTEXT_TOKENS_MAX + 1, 0, 4096.0, '8192', False],
    )
    def test_bad_context_token_budget_is_rejected(self, bad_tokens):
        with pytest.raises(ValueError, match='context tokens'):
            validate_brave_llm_context_options(count=5, context_tokens=bad_tokens)

    @pytest.mark.parametrize('bad_country', ['USA', 'B', '12', 'BRA', 'us-'])
    def test_bad_country_is_rejected(self, bad_country):
        with pytest.raises(ValueError, match='country'):
            validate_brave_llm_context_options(5, 8192, country=bad_country)

    @pytest.mark.parametrize('bad_lang', ['e', '123', 'english!', 'pt_br'])
    def test_bad_search_language_is_rejected(self, bad_lang):
        with pytest.raises(ValueError, match='language'):
            validate_brave_llm_context_options(5, 8192, search_lang=bad_lang)

    @pytest.mark.parametrize(
        'bad_freshness',
        [
            'px',
            'yesterday',
            '2026-01-01',
            '2026-13-01to2026-02-01',
            '2026-02-30to2026-03-01',
            '2026-06-01to2026-01-01',
        ],
    )
    def test_bad_freshness_is_rejected(self, bad_freshness):
        with pytest.raises(ValueError, match='freshness'):
            validate_brave_llm_context_options(5, 8192, freshness=bad_freshness)

    @pytest.mark.parametrize(
        'bad_per_url',
        [TOKENS_PER_URL_MIN - 1, TOKENS_PER_URL_MAX + 1, 1000.5, '2048'],
    )
    def test_bad_per_source_budget_is_rejected(self, bad_per_url):
        with pytest.raises(ValueError, match='per-source'):
            validate_brave_llm_context_options(
                5, 8192, tokens_per_url=bad_per_url
            )

    def test_per_source_budget_cannot_exceed_total_budget(self):
        # Both values are within their individual ranges; only the cross-budget
        # relationship makes this combination invalid.
        with pytest.raises(ValueError, match='cannot exceed the total context token budget'):
            validate_brave_llm_context_options(
                count=5,
                context_tokens=1024,
                tokens_per_url=2048,
            )

    def test_per_source_budget_equal_to_total_budget_is_allowed(self):
        validate_brave_llm_context_options(
            count=5,
            context_tokens=2048,
            tokens_per_url=2048,
        )

    def test_per_source_budget_below_total_budget_is_allowed(self):
        validate_brave_llm_context_options(
            count=5,
            context_tokens=8192,
            tokens_per_url=TOKENS_PER_URL_MIN,
        )

    def test_build_propagates_validation_errors(self):
        with pytest.raises(ValueError, match='country'):
            build_brave_llm_context_params('q', 5, 8192, country='Brazil')

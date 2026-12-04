"""Tests for the Brave LLM Context validation performed when admin settings are saved.

These tests exercise the same normalisation and validation the
/config/update endpoint runs before persisting web-search settings, without
booting the full FastAPI application or touching a database.
"""

import pytest
from fastapi import HTTPException
from open_webui.retrieval.web.brave_llm_context import validate_brave_llm_context_options
from open_webui.routers.retrieval import RETRIEVAL_CONFIG_KEYS, WebConfig

OPTIONAL_FIELDS = (
    'BRAVE_SEARCH_COUNTRY',
    'BRAVE_SEARCH_LANGUAGE',
    'BRAVE_SEARCH_FRESHNESS',
    'BRAVE_SEARCH_TOKENS_PER_URL',
)

BRAVE_STORAGE_KEYS = (
    'BRAVE_SEARCH_CONTEXT_TOKENS',
    'BRAVE_SEARCH_COUNTRY',
    'BRAVE_SEARCH_LANGUAGE',
    'BRAVE_SEARCH_FRESHNESS',
    'BRAVE_SEARCH_TOKENS_PER_URL',
)


def normalise_and_validate(web_form: WebConfig, stored_config: dict):
    """Mirror the normalisation and validation in update_rag_config."""
    web_values = web_form.model_dump(exclude_unset=True)

    for optional_field in OPTIONAL_FIELDS:
        if optional_field in web_values and web_values[optional_field] == '':
            web_values[optional_field] = None

    validate_brave_llm_context_options(
        count=stored_config['web.search.result_count'],
        context_tokens=(
            web_values['BRAVE_SEARCH_CONTEXT_TOKENS']
            if 'BRAVE_SEARCH_CONTEXT_TOKENS' in web_values
            and web_values['BRAVE_SEARCH_CONTEXT_TOKENS'] is not None
            else stored_config['web.search.brave_search_context_tokens']
        ),
        country=(
            web_values['BRAVE_SEARCH_COUNTRY']
            if 'BRAVE_SEARCH_COUNTRY' in web_values
            else stored_config['web.search.brave_search_country']
        ),
        search_lang=(
            web_values['BRAVE_SEARCH_LANGUAGE']
            if 'BRAVE_SEARCH_LANGUAGE' in web_values
            else stored_config['web.search.brave_search_language']
        ),
        freshness=(
            web_values['BRAVE_SEARCH_FRESHNESS']
            if 'BRAVE_SEARCH_FRESHNESS' in web_values
            else stored_config['web.search.brave_search_freshness']
        ),
        tokens_per_url=(
            web_values['BRAVE_SEARCH_TOKENS_PER_URL']
            if 'BRAVE_SEARCH_TOKENS_PER_URL' in web_values
            else stored_config['web.search.brave_search_tokens_per_url']
        ),
    )
    return web_values


@pytest.fixture
def stored_config():
    return {
        'web.search.result_count': 5,
        'web.search.brave_search_context_tokens': 8192,
        'web.search.brave_search_country': None,
        'web.search.brave_search_language': None,
        'web.search.brave_search_freshness': None,
        'web.search.brave_search_tokens_per_url': None,
    }


class TestSettingsSaveValidation:
    def test_all_new_fields_have_storage_key_mappings(self):
        for field in BRAVE_STORAGE_KEYS:
            assert field in RETRIEVAL_CONFIG_KEYS
            assert RETRIEVAL_CONFIG_KEYS[field].startswith('web.search.brave_')

    def test_valid_full_configuration_passes(self, stored_config):
        form = WebConfig(
            WEB_SEARCH_ENGINE='brave_llm_context',
            BRAVE_SEARCH_CONTEXT_TOKENS=16384,
            BRAVE_SEARCH_COUNTRY='BR',
            BRAVE_SEARCH_LANGUAGE='pt-BR',
            BRAVE_SEARCH_FRESHNESS='pm',
            BRAVE_SEARCH_TOKENS_PER_URL=2048,
        )
        values = normalise_and_validate(form, stored_config)
        assert values['BRAVE_SEARCH_COUNTRY'] == 'BR'
        assert values['BRAVE_SEARCH_TOKENS_PER_URL'] == 2048

    def test_blank_optional_fields_are_normalised_to_none(self, stored_config):
        # Text inputs arrive as empty strings; a cleared number input serialises
        # to null, which the endpoint already leaves untouched.
        form = WebConfig(
            BRAVE_SEARCH_COUNTRY='',
            BRAVE_SEARCH_LANGUAGE='',
            BRAVE_SEARCH_FRESHNESS='',
            BRAVE_SEARCH_TOKENS_PER_URL=None,
        )
        values = normalise_and_validate(form, stored_config)
        for field in OPTIONAL_FIELDS:
            assert values[field] is None

    def test_blank_number_field_rejected_by_request_model(self, stored_config):
        # Pydantic guards the type contract before the endpoint logic runs.
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            WebConfig(BRAVE_SEARCH_TOKENS_PER_URL='')

    def test_invalid_saved_budget_raises_400_style_error(self, stored_config):
        # Per-source budget within its own range but above the total budget.
        form = WebConfig(
            BRAVE_SEARCH_CONTEXT_TOKENS=1024,
            BRAVE_SEARCH_TOKENS_PER_URL=4096,
        )
        with pytest.raises(ValueError, match='cannot exceed the total context token budget'):
            normalise_and_validate(form, stored_config)

    def test_invalid_country_saved_alone_is_rejected(self, stored_config):
        form = WebConfig(BRAVE_SEARCH_COUNTRY='Brazil')
        with pytest.raises(ValueError, match='country'):
            normalise_and_validate(form, stored_config)

    def test_unsubmitted_fields_fall_back_to_stored_values(self, stored_config):
        stored_config['web.search.brave_search_language'] = 'pt'
        # Only the engine is submitted; the stored invalid relationship must
        # still surface rather than being silently ignored.
        stored_config['web.search.brave_search_context_tokens'] = 1024
        stored_config['web.search.brave_search_tokens_per_url'] = 2048
        form = WebConfig(WEB_SEARCH_ENGINE='brave_llm_context')
        with pytest.raises(ValueError, match='cannot exceed the total context token budget'):
            normalise_and_validate(form, stored_config)

    def test_http_exception_carries_validation_message(self, stored_config):
        # The endpoint converts ValueError into HTTP 400 with the same detail.
        form = WebConfig(BRAVE_SEARCH_FRESHNESS='forever')
        with pytest.raises(HTTPException) as exc_info:
            try:
                normalise_and_validate(form, stored_config)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        assert exc_info.value.status_code == 400
        assert 'freshness' in exc_info.value.detail

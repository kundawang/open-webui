import datetime as dt
import logging
import re
import time

import requests
from open_webui.retrieval.web.main import SearchResult, get_filtered_results

log = logging.getLogger(__name__)

# Brave LLM Context API endpoint and parameter bounds.
# Reference: https://api-dashboard.search.brave.com/app/documentation/services/llm-context
BRAVE_LLM_CONTEXT_URL = 'https://api.search.brave.com/res/v1/llm/context'

CONTEXT_TOKENS_MIN = 1024
CONTEXT_TOKENS_MAX = 32768
TOKENS_PER_URL_MIN = 512
TOKENS_PER_URL_MAX = 8192
COUNT_MIN = 1
COUNT_MAX = 50

# Brave accepts ISO 3166-1 alpha-2 country codes (case-insensitive) or "ALL".
_COUNTRY_RE = re.compile(r'^(?:[A-Za-z]{2}|ALL)$')
# Brave language codes are two-or-more letter codes, optionally with a region
# (e.g. "en", "pt", "zh-hans", "pt-BR"). The primary subtag must contain only
# letters so country-style codes such as "es-419" are rejected here.
_SEARCH_LANG_RE = re.compile(r'^[A-Za-z]{2,}(?:-[A-Za-z]{1,8})*$')
_FRESHNESS_PRESETS = frozenset({'pd', 'pw', 'pm', 'py'})
_FRESHNESS_RANGE_RE = re.compile(r'^(\d{4}-\d{2}-\d{2})to(\d{4}-\d{2}-\d{2})$')


def _validate_int_range(value: int, minimum: int, maximum: int, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or not (minimum <= value <= maximum):
        raise ValueError(f'Brave {label} must be an integer between {minimum} and {maximum}.')


def _validate_country(country: str) -> None:
    country = country.strip().upper()
    if country and not _COUNTRY_RE.fullmatch(country):
        raise ValueError('Brave country must be a 2-letter ISO 3166-1 code or "ALL".')


def _validate_search_lang(search_lang: str) -> None:
    search_lang = search_lang.strip()
    if search_lang and not _SEARCH_LANG_RE.fullmatch(search_lang):
        raise ValueError('Brave search language must be a language code such as "en" or "pt-BR".')


def _validate_freshness(freshness: str) -> None:
    freshness = freshness.strip()
    if not freshness or freshness in _FRESHNESS_PRESETS:
        return

    match = _FRESHNESS_RANGE_RE.fullmatch(freshness)
    if match is None:
        raise ValueError(
            'Brave freshness must be one of "pd", "pw", "pm", "py" '
            'or a range formatted "YYYY-MM-DDtoYYYY-MM-DD".'
        )

    # Fullmatch only checks shape; verify the dates are real and ordered.
    try:
        start = dt.date.fromisoformat(match.group(1))
        end = dt.date.fromisoformat(match.group(2))
    except ValueError:
        raise ValueError('Brave freshness range contains an invalid date.')
    if start > end:
        raise ValueError('Brave freshness range start date must not be after the end date.')


def validate_brave_llm_context_options(
    count: int,
    context_tokens: int,
    country: str | None = None,
    search_lang: str | None = None,
    freshness: str | None = None,
    tokens_per_url: int | None = None,
) -> None:
    """Validate Brave LLM Context options against the API's documented ranges.

    Every configured value is checked individually, including the relationship
    between the per-source snippet budget and the overall token budget. Raises
    ValueError with a message naming the offending parameter.
    """
    _validate_int_range(count, COUNT_MIN, COUNT_MAX, 'count')
    _validate_int_range(context_tokens, CONTEXT_TOKENS_MIN, CONTEXT_TOKENS_MAX, 'context tokens')

    if country is not None:
        _validate_country(country)
    if search_lang is not None:
        _validate_search_lang(search_lang)
    if freshness is not None:
        _validate_freshness(freshness)

    if tokens_per_url is not None:
        _validate_int_range(
            tokens_per_url,
            TOKENS_PER_URL_MIN,
            TOKENS_PER_URL_MAX,
            'per-source token budget',
        )
        # The per-source cap is part of the overall context budget: a single
        # source cannot be allowed to consume more tokens than the total budget.
        if tokens_per_url > context_tokens:
            raise ValueError(
                'Brave per-source token budget cannot exceed the total context token budget '
                f'({tokens_per_url} > {context_tokens}).'
            )


def build_brave_llm_context_params(
    query: str,
    count: int,
    context_tokens: int,
    country: str | None = None,
    search_lang: str | None = None,
    freshness: str | None = None,
    tokens_per_url: int | None = None,
) -> dict:
    """Build the query params for a Brave LLM Context request.

    Only q, count and maximum_number_of_tokens are sent when the optional
    settings are unset, preserving the original request shape.
    """
    validate_brave_llm_context_options(
        count,
        context_tokens,
        country=country,
        search_lang=search_lang,
        freshness=freshness,
        tokens_per_url=tokens_per_url,
    )

    params = {
        'q': query,
        'count': count,
        'maximum_number_of_tokens': context_tokens,
    }
    if country is not None and country.strip():
        params['country'] = country.strip().upper()
    if search_lang is not None and search_lang.strip():
        params['search_lang'] = search_lang.strip()
    if freshness is not None and freshness.strip():
        params['freshness'] = freshness.strip()
    if tokens_per_url is not None:
        params['maximum_number_of_tokens_per_url'] = tokens_per_url

    return params


def search_brave_llm_context(
    api_key: str,
    query: str,
    count: int,
    filter_list: list[str] | None = None,
    context_tokens: int = 8192,
    country: str | None = None,
    search_lang: str | None = None,
    freshness: str | None = None,
    tokens_per_url: int | None = None,
) -> list[SearchResult]:
    """Search using Brave's LLM Context API and return pre-extracted, relevance-scored
    page content ready for LLM consumption.

    Uses /res/v1/llm/context instead of /res/v1/web/search. Same API key, same pricing.
    Returns full extracted passages per URL rather than short snippets, eliminating
    the need for post-search scraping.

    Args:
        api_key (str): A Brave Search API key (same key as web search)
        query (str): The query to search for
        count (int): Maximum number of results to return (1-50)
        filter_list (list[str], optional): Domain filter list
        context_tokens (int): Maximum total tokens to retrieve (1024–32768, default 8192)
        country (str, optional): Two-letter country code or "ALL" for result geography
        search_lang (str, optional): Language code (e.g. "en", "pt-BR") for results
        freshness (str, optional): "pd", "pw", "pm", "py" or "YYYY-MM-DDtoYYYY-MM-DD"
        tokens_per_url (int, optional): Per-source snippet token budget (512–8192);
            must not exceed context_tokens
    """
    headers = {
        'Accept': 'application/json',
        'Accept-Encoding': 'gzip',
        'X-Subscription-Token': api_key,
    }
    params = build_brave_llm_context_params(
        query,
        count,
        context_tokens,
        country=country,
        search_lang=search_lang,
        freshness=freshness,
        tokens_per_url=tokens_per_url,
    )

    response = requests.get(BRAVE_LLM_CONTEXT_URL, headers=headers, params=params)

    # Handle 429 rate limiting - same rate limits as web search
    if response.status_code == 429:
        log.info('Brave LLM Context API rate limited (429), retrying after 1 second...')
        time.sleep(1)
        response = requests.get(BRAVE_LLM_CONTEXT_URL, headers=headers, params=params)

    response.raise_for_status()

    json_response = response.json()
    results = json_response.get('grounding', {}).get('generic', [])
    if filter_list:
        results = get_filtered_results(results, filter_list)

    return [
        SearchResult(
            link=result['url'],
            title=result.get('title'),
            snippet='\n\n'.join(result.get('snippets', [])),
        )
        for result in results[:count]
    ]

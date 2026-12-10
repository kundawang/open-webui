import logging
import re
import time
from typing import Optional

import requests
from open_webui.retrieval.web.main import SearchResult, get_filtered_results

log = logging.getLogger(__name__)

# Endpoint is a module attribute so tests can point it at a local stub service.
BRAVE_LLM_CONTEXT_URL = 'https://api.search.brave.com/res/v1/llm/context'

# Brave LLM Context API bounds for maximum_number_of_tokens.
CONTEXT_TOKENS_MIN = 1024
CONTEXT_TOKENS_MAX = 32768

# Brave Web Search freshness values ("pd", "pw", "pm", "py") or an explicit
# number of days ("<int>d").
FRESHNESS_PRESETS = frozenset({'pd', 'pw', 'pm', 'py'})

# ISO 3166-1 alpha-2 (e.g. "BR", "US") and BCP 47-ish language tags
# (e.g. "pt-BR", "en") share the same shape: 2 letters, optionally followed
# by a separator and a 2-letter region/script suffix.
_ALPHA2 = r'[A-Za-z]{2}'
_LANGUAGE_RE = rf'^{_ALPHA2}(?:[-_][A-Za-z]{{2}})?$'
_COUNTRY_RE = rf'^{_ALPHA2}$'


def _validate_country(country: Optional[str]) -> Optional[str]:
    if country is None:
        return None
    country = country.strip()
    if not country:
        return None
    if not re.fullmatch(_COUNTRY_RE, country):
        raise ValueError(
            f'Invalid Brave country code {country!r}: expected a 2-letter ISO 3166-1 alpha-2 code (e.g. "BR").'
        )
    return country.upper()


def _validate_search_language(search_language: Optional[str]) -> Optional[str]:
    if search_language is None:
        return None
    search_language = search_language.strip()
    if not search_language:
        return None
    if not re.fullmatch(_LANGUAGE_RE, search_language):
        raise ValueError(
            f'Invalid Brave search language {search_language!r}: expected a 2-letter language code, '
            'optionally with a region suffix (e.g. "pt", "pt-BR").'
        )
    # Normalise to a BCP 47-ish tag: lowercase language, uppercase region.
    parts = re.split(r'[-_]', search_language)
    if len(parts) == 2:
        language, region = parts
        return f'{language.lower()}-{region.upper()}'
    return parts[0].lower()


def _validate_freshness(freshness: Optional[str]) -> Optional[str]:
    if freshness is None:
        return None
    freshness = freshness.strip().lower()
    if not freshness:
        return None
    if freshness in FRESHNESS_PRESETS:
        return freshness
    if freshness.endswith('d') and freshness[:-1].isdigit() and int(freshness[:-1]) > 0:
        return freshness
    raise ValueError(
        f'Invalid Brave freshness {freshness!r}: expected one of {sorted(FRESHNESS_PRESETS)} '
        'or a number of days like "7d".'
    )


def _validate_snippet_tokens(snippet_tokens: Optional[int], context_tokens: int) -> Optional[int]:
    if snippet_tokens is None or snippet_tokens == 0:
        return None
    if not isinstance(snippet_tokens, int) or isinstance(snippet_tokens, bool):
        raise ValueError(f'Invalid Brave snippet token budget {snippet_tokens!r}: expected an integer.')
    if snippet_tokens < CONTEXT_TOKENS_MIN:
        raise ValueError(
            f'Brave snippet token budget {snippet_tokens} is below the minimum of {CONTEXT_TOKENS_MIN}.'
        )
    if snippet_tokens > context_tokens:
        raise ValueError(
            f'Brave snippet token budget {snippet_tokens} cannot exceed the total context token '
            f'budget {context_tokens}.'
        )
    return snippet_tokens


def _validate_context_tokens(context_tokens: int) -> int:
    if not isinstance(context_tokens, int) or isinstance(context_tokens, bool):
        raise ValueError(f'Invalid Brave context token budget {context_tokens!r}: expected an integer.')
    if not CONTEXT_TOKENS_MIN <= context_tokens <= CONTEXT_TOKENS_MAX:
        raise ValueError(
            f'Brave context token budget {context_tokens} must be between '
            f'{CONTEXT_TOKENS_MIN} and {CONTEXT_TOKENS_MAX}.'
        )
    return context_tokens


def search_brave_llm_context(
    api_key: str,
    query: str,
    count: int,
    filter_list: Optional[list[str]] = None,
    context_tokens: int = 8192,
    country: Optional[str] = None,
    search_language: Optional[str] = None,
    freshness: Optional[str] = None,
    snippet_tokens: Optional[int] = None,
) -> list[SearchResult]:
    """Search using Brave's LLM Context API and return pre-extracted, relevance-scored
    page content ready for LLM consumption.

    Uses /res/v1/llm/context instead of /res/v1/web/search. Same API key, same pricing.
    Returns full extracted passages per URL rather than short snippets, eliminating
    the need for post-search scraping.

    Args:
        api_key (str): A Brave Search API key (same key as web search)
        query (str): The query to search for
        count (int): Maximum number of results to return
        filter_list (list[str], optional): Domain filter list
        context_tokens (int): Maximum total tokens to retrieve (1024–32768, default 8192)
        country (str, optional): ISO 3166-1 alpha-2 country code, sent as ``country``
            (e.g. "BR" for Portuguese-local results)
        search_language (str, optional): Language code for the ``search_lang``
            parameter (e.g. "pt" or "pt-BR")
        freshness (str, optional): ``freshness`` parameter: one of "pd", "pw",
            "pm", "py" or an explicit age like "7d"
        snippet_tokens (int, optional): Per-result snippet token budget
            (``maximum_number_of_snippet_tokens``); must not exceed
            ``context_tokens``. When omitted, no snippet cap is sent and Brave
            applies its own default.

    Raises:
        ValueError: If any optional parameter is malformed, or if
            ``snippet_tokens`` exceeds the total ``context_tokens`` budget.
    """
    context_tokens = _validate_context_tokens(context_tokens)
    country = _validate_country(country)
    search_language = _validate_search_language(search_language)
    freshness = _validate_freshness(freshness)
    snippet_tokens = _validate_snippet_tokens(snippet_tokens, context_tokens)

    headers = {
        'Accept': 'application/json',
        'Accept-Encoding': 'gzip',
        'X-Subscription-Token': api_key,
    }
    # Keep the original request shape (q/count/maximum_number_of_tokens) when none
    # of the optional parameters are configured; each extra parameter is only
    # appended after passing validation.
    params = {
        'q': query,
        'count': count,
        'maximum_number_of_tokens': context_tokens,
    }
    if country is not None:
        params['country'] = country
    if search_language is not None:
        params['search_lang'] = search_language
    if freshness is not None:
        params['freshness'] = freshness
    if snippet_tokens is not None:
        params['maximum_number_of_snippet_tokens'] = snippet_tokens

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

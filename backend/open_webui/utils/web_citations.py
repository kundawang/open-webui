"""Automatic web citation for URLs pasted into a chat message.

When the user enables the auto web-citation mode, chat preprocessing scans the
last user message for real ``http``/``https`` URLs, removes sentence-end
punctuation, normalizes and de-duplicates them, and turns at most
:data:`MAX_AUTO_WEB_CITATION_URLS` pages into the existing RAG ``url`` file
items. Those items flow through ``chat_completion_files_handler`` and
``get_sources_from_items``, so the current URL safety validation
(``validate_url`` / the SSRF-safe fetch session) and the normal citation
pipeline are reused unchanged.

The parsing/planning helpers in this module are pure (stdlib only at import
time) so they can be unit tested without the full backend stack. Network and
permission concerns are resolved by the async helpers below, which import the
heavy application modules lazily.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import re
import urllib.parse
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

#: Fixed upper bound on the number of pasted pages fetched for one message.
MAX_AUTO_WEB_CITATION_URLS = 3

#: Per-request feature flag the chat UI / API client sets to opt into the mode.
FEATURE_KEY = 'auto_web_citation'

#: Admin-configurable fallback key (persisted config table / env override).
CONFIG_KEY = 'web.citation.auto_enable'
ENV_ENABLED = 'ENABLE_AUTO_WEB_CITATION'

#: Status event actions emitted on the chat event stream.
ACTION_URL_CITATION_FETCH = 'url_citation_fetch'
ACTION_URL_CITATION_LOADED = 'url_citations_loaded'
ACTION_URL_CITATION_FAILED = 'url_citation_failed'

# A run of non-whitespace starting at an explicit http(s) scheme. The token is
# cleaned afterwards so trailing punctuation never becomes part of the URL.
_URL_TOKEN_RE = re.compile(r'https?://[^\s]+', re.IGNORECASE)

# A fenced code fence opens/closes a block: optional indentation (up to 3
# spaces) followed by at least three backticks or tildes.
_FENCE_LINE_RE = re.compile(r'^[ \t]{0,3}(?P<fence>`{3,}|~{3,})')

# Inline code spans such as ``code`` or ``a `b` c`` (single line only).
_INLINE_CODE_RE = re.compile(r'`+[^`\n]+?`+')

# Sentence punctuation that belongs to the prose, never to the URL. Includes
# ASCII and common CJK sentence marks plus ellipsis dots.
_SENTENCE_TRAILING = frozenset('.,!?;:，。！？；：、…')

# Closing quotes/brackets that frequently terminate a URL token in prose.
_QUOTE_TRAILING = frozenset('"\'”’」』》')

# Closing brackets are only stripped when their opener is not balanced inside the
# token; balanced parentheses are legal in real URLs (e.g. Wikipedia titles).
# Includes ASCII and common CJK closing brackets.
_CLOSING_BRACKETS = {
    ')': '(',
    ']': '[',
    '}': '{',
    '）': '（',  # full-width parentheses
    '】': '【',  # black lenticular brackets
    '〉': '〈',  # single angle brackets
    '｝': '｛',  # full-width curly brace
}

# Conservative hostname shape for structural recognition. The authoritative
# safety/realness check happens later in ``validate_url``.
_HOST_LABEL_RE = re.compile(r'^[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?$')

# CJK/full-width punctuation never appears raw inside a real http(s) URL (it
# would be percent-encoded). In Chinese prose a link is often glued to the
# following sentence ("见 https://x.com/a。后续文字"), so cut the token at the
# first such mark instead of swallowing the surrounding prose.
_CJK_PUNCTUATION = frozenset('。，！？；：、…·「」『』（）【】〈〉《》“”‘’　')


def _env_default_enabled() -> bool:
    return os.getenv(ENV_ENABLED, 'true').strip().lower() in ('1', 'true', 'yes', 'on', 'enabled')


def mask_code_regions(text: str) -> str:
    """Blank out fenced code blocks and inline code spans.

    Newlines are preserved (replaced characters become spaces) so line-based
    structure and offsets stay stable. URLs inside code are therefore never
    offered to the auto-citation chain.
    """
    if not text:
        return ''

    masked_lines: list[str] = []
    active_fence: str | None = None  # '`' or '~' while inside a fenced block

    for line in text.splitlines(keepends=True):
        fence_match = _FENCE_LINE_RE.match(line)
        fence_char = fence_match.group('fence')[0] if fence_match else None

        if active_fence is not None:
            # Every line inside the block (including its closing fence) is code.
            masked_lines.append(re.sub(r'[^\n]', ' ', line))
            if fence_char == active_fence:
                active_fence = None
            continue

        if fence_char is not None:
            # Opening fence: the fence line itself is code. An unterminated
            # fence keeps masking to the end of the message, matching CommonMark.
            active_fence = fence_char
            masked_lines.append(re.sub(r'[^\n]', ' ', line))
            continue

        masked_lines.append(_INLINE_CODE_RE.sub(lambda match: ' ' * len(match.group(0)), line))

    return ''.join(masked_lines)


def _valid_host(host: str) -> bool:
    if not host:
        return False
    try:
        ipaddress.ip_address(host.strip('[]'))
        return True
    except ValueError:
        pass
    if host == 'localhost':
        return True
    # IPv6 literals reach here without brackets from urlsplit.hostname.
    if ':' in host and all(c in '0123456789abcdefABCDEF:' for c in host):
        return True
    labels = host.split('.')
    return all(_HOST_LABEL_RE.match(label) for label in labels if label) and all(labels)


def _cut_at_cjk_punctuation(url: str) -> str:
    """Truncate at the first CJK/full-width punctuation glued to the URL."""
    for index, char in enumerate(url):
        if char in _CJK_PUNCTUATION:
            return url[:index]
    return url


def _strip_trailing_prose(url: str) -> str:
    """Remove sentence punctuation and unmatched closing wrappers from the tail."""
    while url:
        last = url[-1]
        if last in _SENTENCE_TRAILING or last in _QUOTE_TRAILING:
            url = url[:-1]
            continue
        opener = _CLOSING_BRACKETS.get(last)
        if opener is not None and url.count(last) > url.count(opener):
            url = url[:-1]
            continue
        break
    return url.strip()


def _canonical_netloc(scheme: str, host: str, port: int | None) -> str:
    """Rebuild netloc without default ports, bracketing IPv6 literals."""
    default_port = (scheme == 'http' and port == 80) or (scheme == 'https' and port == 443)
    if not port or default_port:
        return host
    return f'[{host}]:{port}' if ':' in host else f'{host}:{port}'


def canonicalize_url(raw_url: str) -> str | None:
    """Validate the scheme/host and return a normalized canonical URL.

    Normalization lowercases scheme and host, removes default ports and a
    redundant trailing slash, and drops the fragment (client-side only). Query
    order and percent-encoding are preserved to avoid merging distinct pages.
    Returns ``None`` when the token is not a usable http(s) URL.
    """
    if not isinstance(raw_url, str):
        return None

    url = _strip_trailing_prose(_cut_at_cjk_punctuation(raw_url.strip())).strip()
    if not url:
        return None

    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return None

    scheme = (parsed.scheme or '').lower()
    if scheme not in ('http', 'https'):
        return None

    host = (parsed.hostname or '').lower()
    if not _valid_host(host):
        return None

    try:
        port = parsed.port
    except ValueError:
        return None

    path = parsed.path or '/'
    if len(path) > 1 and path.endswith('/'):
        path = path.rstrip('/')

    return urllib.parse.urlunsplit((scheme, _canonical_netloc(scheme, host, port), path, parsed.query, ''))


# Backwards-friendly alias used by callers that think in terms of normalization.
normalize_citation_url = canonicalize_url


def extract_citation_urls(text: str | None, *, limit: int | None = MAX_AUTO_WEB_CITATION_URLS) -> list[str]:
    """Extract cleaned, canonical, de-duplicated http(s) URLs from message text.

    Code regions are ignored. Results keep first-seen order and are capped at
    ``limit`` (default :data:`MAX_AUTO_WEB_CITATION_URLS`); pass ``limit=None``
    to return every distinct URL.
    """
    if not isinstance(text, str) or not text:
        return []

    masked = mask_code_regions(text)
    seen: set[str] = set()
    urls: list[str] = []

    for match in _URL_TOKEN_RE.finditer(masked):
        canonical = canonicalize_url(match.group(0))
        if canonical is None or canonical in seen:
            continue
        seen.add(canonical)
        urls.append(canonical)
        if limit is not None and len(urls) >= limit:
            break

    return urls


def extract_all_urls(text: str | None) -> list[str]:
    """Return every distinct cleaned URL in ``text`` without a count cap."""
    return extract_citation_urls(text, limit=None)


def _http_candidate(value: Any) -> str | None:
    if isinstance(value, str) and value.lower().startswith(('http://', 'https://')):
        return value
    return None


def _metadata_url_candidates(metadata: Any) -> list[str]:
    if not isinstance(metadata, dict):
        return []
    candidates: list[str] = []
    for key in ('source', 'url'):
        candidate = _http_candidate(metadata.get(key))
        if candidate:
            candidates.append(candidate)
    return candidates


def _item_url_candidates(item: dict) -> list[str]:
    """Collect raw URL strings from every place a file item can carry a link."""
    candidates: list[str] = []

    if item.get('type') == 'url':
        candidate = _http_candidate(item.get('url'))
        if candidate:
            candidates.append(candidate)

    for key in ('url', 'name'):
        candidate = _http_candidate(item.get(key))
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    file_obj = item.get('file')
    if isinstance(file_obj, dict):
        candidates.extend(_metadata_url_candidates(file_obj.get('meta')))
        data = file_obj.get('data')
        if isinstance(data, dict):
            candidates.extend(_metadata_url_candidates(data.get('metadata')))

    candidates.extend(_metadata_url_candidates(item.get('meta')))
    return candidates


def iter_existing_citation_urls(files: list[Any] | None):
    """Yield canonical URLs already represented by request file items.

    Covers explicit ``type: url`` items, URL-valued ``url``/``name`` fields and
    the ``source``/``url`` metadata of already-processed web attachments
    (including the ``{type: 'text', file: {meta: {source: ...}}}`` shape the
    frontend creates when a link is loaded explicitly).
    """
    for item in files or []:
        if not isinstance(item, dict):
            continue
        for raw in _item_url_candidates(item):
            canonical = canonicalize_url(raw)
            if canonical:
                yield canonical


def plan_citation_urls(
    prompt: str | None,
    existing_files: list[Any] | None = None,
    *,
    limit: int = MAX_AUTO_WEB_CITATION_URLS,
) -> list[str]:
    """Select the URLs that still need fetching for this message.

    Extraction is de-duplicated and capped first; URLs already present on
    attached files or explicit URL items are removed so the same page is never
    fetched twice.
    """
    extracted = extract_citation_urls(prompt, limit=None)
    already_attached = set(iter_existing_citation_urls(existing_files))
    selected: list[str] = []
    for url in extracted:
        if url in already_attached or url in selected:
            continue
        selected.append(url)
        if len(selected) >= limit:
            break
    return selected


def build_url_citation_items(
    prompt: str | None,
    existing_files: list[Any] | None = None,
    *,
    limit: int = MAX_AUTO_WEB_CITATION_URLS,
) -> list[dict[str, str]]:
    """Build the RAG ``url`` file items for the auto-citation chain."""
    return [{'type': 'url', 'url': url, 'name': url} for url in plan_citation_urls(prompt, existing_files, limit=limit)]


def explicit_feature_enabled(features: dict[str, Any] | None) -> bool | None:
    """Return the client's explicit mode choice, or ``None`` when absent."""
    if isinstance(features, dict) and FEATURE_KEY in features:
        return bool(features.get(FEATURE_KEY))
    return None


def mode_is_enabled(
    features: dict[str, Any] | None = None,
    config_value: Any = None,
    env_default: bool | None = None,
) -> bool:
    """Resolve the mode gate: explicit request flag > admin config > env default."""
    flag = explicit_feature_enabled(features)
    if flag is not None:
        return flag
    if config_value is not None:
        return bool(config_value)
    return _env_default_enabled() if env_default is None else bool(env_default)


def format_citation_failure_message(url: str | None) -> str:
    """User-safe explanation for a page that could not be fetched."""
    target = url or 'the linked page'
    return f'Could not load {target}: the page could not be fetched or returned no readable content.'


@dataclass
class CitationPreparation:
    enabled: bool
    items: list[dict[str, str]] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)


async def auto_web_citation_allowed(request: Any, user: Any, features: dict[str, Any] | None) -> bool:
    """Whether the auto-citation chain may run for this request.

    The mode is resolved from the request feature flag, then the persisted admin
    config (``web.citation.auto_enable``), then the ``ENABLE_AUTO_WEB_CITATION``
    env default. The same ``chat.web_upload`` permission boundary used by the
    explicit "load URL" attachment flow is enforced for non-admin users.
    """
    flag = explicit_feature_enabled(features)
    config_value: Any = None
    if flag is None:
        # Lazy import: the config/permission stack is only needed on the backend.
        from open_webui.models.config import Config

        config_value = await Config.get(CONFIG_KEY, None)

    if not mode_is_enabled(features, config_value):
        return False

    if getattr(user, 'role', None) == 'admin':
        return True

    from open_webui.models.config import Config
    from open_webui.utils.access_control import has_permission

    permissions = await Config.get('user.permissions')
    return await has_permission(
        getattr(user, 'id', ''),
        'chat.web_upload',
        permissions if isinstance(permissions, dict) else {},
    )


async def prepare_auto_citation_items(
    *,
    prompt: str | None,
    files: list[Any] | None,
    features: dict[str, Any] | None,
    user: Any,
    request: Any = None,
    event_emitter: Any = None,
    limit: int = MAX_AUTO_WEB_CITATION_URLS,
) -> CitationPreparation:
    """Gate the mode/permission and build the URL items to append to ``files``.

    Emits a lightweight in-progress status event when URLs will be fetched.
    This function never performs network I/O itself; fetching happens through
    the existing files/retrieval pipeline so all safety checks apply.
    """
    allowed = await auto_web_citation_allowed(request, user, features)
    if not allowed:
        return CitationPreparation(enabled=False)

    urls = plan_citation_urls(prompt, files, limit=limit)
    if not urls:
        return CitationPreparation(enabled=True)

    items = [{'type': 'url', 'url': url, 'name': url} for url in urls]

    if event_emitter is not None:
        try:
            await event_emitter(
                {
                    'type': 'status',
                    'data': {
                        'action': ACTION_URL_CITATION_FETCH,
                        'description': f'Fetching {len(urls)} linked page(s) for citation.',
                        'urls': urls,
                        'count': len(urls),
                        'done': False,
                    },
                }
            )
        except Exception:
            log.debug('Failed to emit url citation fetch status', exc_info=True)

    return CitationPreparation(enabled=True, items=items, urls=urls)

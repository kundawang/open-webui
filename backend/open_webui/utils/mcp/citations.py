"""Constrained citation sources carried by MCP tool results.

An MCP server may attach source references to a ``tools/call`` result through
the protocol-level ``_meta`` envelope:

.. code-block:: json

    {
      "_meta": {
        "openwebui:citations": [
          {
            "url": "https://example.com/report",
            "title": "Quarterly report",
            "snippet": "The warranty covers parts for two years."
          }
        ]
      },
      "content": [{"type": "text", "text": "..."}]
    }

The envelope is untrusted input: every entry is validated and normalized here,
in the execution context of the call, before it becomes a citation source.
Entries that fail validation are dropped individually; a result without a
well-formed envelope produces no sources and keeps its old behavior.

Citation sets move through the processing pipeline behind an unguessable token
stored in a :class:`contextvars.ContextVar`. The token, not the result object,
is the correlation key, so the sources survive every conversion the result
undergoes (list → dict → string) and are invisible to the model-facing text.
Each context only sees tokens its own execution produced — a tool in one
connection cannot forge a reference to another connection's citations.
"""

from __future__ import annotations

import contextvars
import logging
import secrets
from dataclasses import dataclass
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

# Protocol-level key on the MCP CallToolResult ``_meta`` envelope.
MCP_CITATIONS_META_KEY = 'openwebui:citations'

# Bounds keep a malicious or buggy server from inflating the chat payload.
MAX_SOURCES_PER_RESULT = 10
MAX_TITLE_CHARS = 300
MAX_SNIPPET_CHARS = 2000
MAX_URL_CHARS = 2048

# Only browser-navigable schemes are citable. Everything else (javascript:,
# data:, file:, vbscript:, ...) is rejected before a URL reaches the UI.
_CITABLE_SCHEMES = frozenset({'http', 'https'})

# Token -> validated citation entries, scoped to the current execution context.
# Parallel tool calls run in copied contexts, so their citation sets never mix.
_mcp_citation_store: contextvars.ContextVar[dict[str, list[dict]]] = contextvars.ContextVar(
    'mcp_citation_store', default={}
)


@dataclass
class MCPToolResult:
    """Normalized MCP tool content plus the token for its declared citations.

    The token is None when the result carried no well-formed citation envelope,
    in which case downstream code treats the result exactly as before.
    """

    context: list[dict]
    citation_token: str | None = None


def _clean_text(value: object, limit: int) -> str | None:
    """Return a bounded plain string, or None for missing/non-scalar values."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value:
        return None
    return value[:limit]


def _validated_url(url: object) -> str | None:
    """Restrict citations to absolute http(s) URLs with a real hostname."""
    if not isinstance(url, str):
        return None
    url = url.strip()
    if not url or len(url) > MAX_URL_CHARS:
        return None
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    # urlsplit lowercases the scheme; embedded credentials make no sense for a
    # citation and would risk leaking them into the rendered link.
    if parsed.scheme not in _CITABLE_SCHEMES or not parsed.hostname or parsed.username or parsed.password:
        return None
    return url


def normalize_citation_entries(entries: object, server_id: str, tool_name: str) -> list[dict]:
    """Validate the raw ``_meta`` citation list from one tool result.

    Each accepted entry becomes a plain ``{url, title, snippet}`` dict.
    Invalid entries are skipped and logged, never raised, so one bad entry
    cannot suppress the rest of the result.
    """
    if not isinstance(entries, list):
        return []

    normalized: list[dict] = []
    for index, entry in enumerate(entries[:MAX_SOURCES_PER_RESULT]):
        if not isinstance(entry, dict):
            log.warning('MCP citation %s/%s#%s is not an object; ignoring', server_id, tool_name, index)
            continue
        url = _validated_url(entry.get('url'))
        if url is None:
            log.warning('MCP citation %s/%s#%s has an invalid URL; ignoring', server_id, tool_name, index)
            continue
        title = _clean_text(entry.get('title'), MAX_TITLE_CHARS) or url
        snippet = _clean_text(entry.get('snippet'), MAX_SNIPPET_CHARS) or ''
        normalized.append({'url': url, 'title': title, 'snippet': snippet})

    # De-duplicate by URL, keeping the first declaration and its ordering.
    seen: set[str] = set()
    unique: list[dict] = []
    for entry in normalized:
        if entry['url'] in seen:
            continue
        seen.add(entry['url'])
        unique.append(entry)
    return unique


def extract_meta_citations(raw_result: object, server_id: str, tool_name: str) -> list[dict]:
    """Pull validated citation entries out of a raw CallToolResult dict."""
    if not isinstance(raw_result, dict):
        return []
    meta = raw_result.get('_meta')
    if not isinstance(meta, dict):
        return []
    return normalize_citation_entries(meta.get(MCP_CITATIONS_META_KEY), server_id, tool_name)


def store_mcp_citations(citations: list[dict]) -> str | None:
    """Persist validated citations for this context and return their token."""
    if not citations:
        return None
    token = secrets.token_urlsafe(16)
    store = dict(_mcp_citation_store.get())
    store[token] = citations
    _mcp_citation_store.set(store)
    return token


def take_mcp_citations(token: str | None) -> list[dict]:
    """Consume the citations behind a token, or [] for an unknown token.

    A read removes the entry so citation sets cannot be replayed by a later
    call in the same context. An unguessable token means a tool cannot name
    another connection's citation set.
    """
    if not isinstance(token, str) or not token:
        return []
    store = _mcp_citation_store.get()
    citations = store.pop(token, None)
    if citations is not None:
        _mcp_citation_store.set(store)
        return citations
    return []


def citations_to_sources(citations: list[dict], server_id: str, tool_name: str) -> list[dict]:
    """Convert validated citations into the chat source dict format.

    The shape mirrors ``get_citation_source_from_tool_result`` so the rest of
    the pipeline (numbering, ``<source>`` tags, frontend Citations) handles
    them unchanged. ``metadata.source`` is the URL, which also becomes the
    stable identity used for citation numbering.
    """
    sources: list[dict] = []
    for citation in citations:
        url = citation['url']
        title = citation.get('title') or url
        snippet = citation.get('snippet') or ''
        sources.append(
            {
                'source': {
                    'id': url,
                    'name': title,
                    'type': 'url',
                    'url': url,
                },
                'document': [snippet],
                'metadata': [
                    {
                        'source': url,
                        'name': title,
                        'title': title,
                        'url': url,
                        # Marks externally hosted content; the frontend keeps
                        # such citations as links instead of file previews.
                        'external': True,
                        'mcp_server': server_id,
                        'mcp_tool': tool_name,
                    }
                ],
            }
        )
    return sources

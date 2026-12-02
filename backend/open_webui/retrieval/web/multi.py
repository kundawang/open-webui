"""Multi-engine parallel web search.

This module adds the ability to fan a single query out to several search
engines in parallel and merge their results into one explainable, stable
list.  It is deliberately split into two layers:

1. Pure, dependency-light helpers (:func:`normalize_url`,
   :func:`filter_accessible_engines`, :func:`merge_engine_results`, ...)
   that only rely on the standard library and :mod:`pydantic`, so they can
   be unit-tested without a database or a running application.
2. Async orchestration (:func:`search_multi_web`) that runs engine calls
   concurrently with per-engine timeouts and fault isolation: a timeout or
   an error from one engine never prevents the other engines from
   returning their results.

Design invariants
-----------------
- Every result keeps its provenance.  ``SearchResult.engine`` names the
  engine that first returned a URL and ``SearchResult.sources`` lists every
  engine that returned it (after normalization-based deduplication).
- Ranking is deterministic and explainable: results are interleaved by
  their rank inside each engine, breaking ties by the configured engine
  order, then by the normalized URL.
- Engines a user is not authorized to use are filtered out *before* any
  network request is made and never appear in results or failure notices.
- No query, result, or permission decision is stored at module scope, so
  nothing can leak between sessions or concurrent requests.
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from open_webui.retrieval.web.main import SearchResult

log = logging.getLogger(__name__)

# Query parameters that never change the identity of a page.  Stripping
# them makes the same result reached through different tracking links
# deduplicate reliably.
_TRACKING_PARAM_PREFIXES = ('utm_',)
_TRACKING_PARAMS = frozenset(
    {
        'gclid',
        'fbclid',
        'msclkid',
        'mc_cid',
        'mc_eid',
        'ref',
        'ref_src',
        'ref_url',
        'spm',
        'igshid',
        '_hsenc',
        '_hsmi',
    }
)

# Default ports that are implied by the scheme and therefore irrelevant
# for URL identity.
_DEFAULT_PORTS = {'http': 80, 'https': 443, 'ftp': 21}


def normalize_url(url: str) -> str:
    """Return a canonical form of *url* used for deduplication.

    The canonical form applies the following lossless-for-identity rules:

    - leading/trailing whitespace is stripped;
    - scheme and host are lower-cased;
    - default ports for the scheme are removed;
    - a trailing ``/`` on an empty path is removed (``https://a.com/`` and
      ``https://a.com`` are the same page);
    - fragments are dropped;
    - tracking query parameters (``utm_*``, ``gclid``, ...) are removed
      while every other parameter is preserved in sorted order;
    - ``www.`` host prefixes are NOT stripped — different hosts may serve
      different content, so collapsing them would risk false merges.

    URLs that cannot be parsed are returned unchanged (trimmed), so a
    malformed link never causes a search failure and never collides with a
    different malformed link unless they are byte-identical.
    """
    if not isinstance(url, str):
        return ''

    url = url.strip()
    if not url:
        return ''

    try:
        parts = urlsplit(url)
    except ValueError:
        return url

    if not parts.scheme or not parts.netloc:
        # Relative or otherwise non-absolute URL: nothing safe to
        # canonicalize beyond trimming.
        return url

    scheme = parts.scheme.lower()
    hostname = parts.hostname or ''
    netloc = hostname.lower()

    port = parts.port
    if port is not None and _DEFAULT_PORTS.get(scheme) != port:
        netloc = f'{netloc}:{port}'

    if parts.username:
        credentials = parts.username
        if parts.password:
            credentials = f'{credentials}:{parts.password}'
        netloc = f'{credentials}@{netloc}'

    path = parts.path
    # Drop trailing slashes for any path length: '/', '/guide/' and
    # '/guide' all identify the same resource. Sites that genuinely use
    # trailing-slash routing still serve the slash-less URL in practice.
    path = path.rstrip('/')

    kept_params = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_tracking_param(key)
    ]
    # Sorting parameters makes ?b=2&a=1 and ?a=1&b=2 identical while
    # keeping repeated parameters (and their relative order) stable.
    kept_params.sort(key=lambda item: item[0])
    query = urlencode(kept_params, doseq=True)

    return urlunsplit((scheme, netloc, path, query, ''))


def _is_tracking_param(key: str) -> bool:
    lowered = key.lower()
    return lowered in _TRACKING_PARAMS or any(lowered.startswith(prefix) for prefix in _TRACKING_PARAM_PREFIXES)


async def filter_accessible_engines(
    engines: list[str],
    user,
    engine_access: dict[str, list[dict]] | None,
    *,
    has_access_fn: Callable[..., Awaitable[bool]] | None = None,
    user_group_ids: set[str] | None = None,
) -> list[str]:
    """Return the engines *user* is allowed to query, preserving order.

    Engines denied here are never requested and must never surface in
    citations or failure messages.
    """
    if user is not None and getattr(user, 'role', None) == 'admin':
        return list(engines)

    engine_access = engine_access or {}
    if has_access_fn is None:
        from open_webui.utils.access_control import has_access

        has_access_fn = has_access

    if user_group_ids is None and user is not None:
        from open_webui.models.groups import Groups

        user_group_ids = {group.id for group in await Groups.get_groups_by_member_id(user.id, include_inherited=True)}

    accessible: list[str] = []
    for engine in engines:
        grants = engine_access.get(engine) or []
        if not grants:
            # No explicit sharing => private to admins.
            continue
        if await has_access_fn(user.id if user is not None else '', 'read', grants, user_group_ids):
            accessible.append(engine)
    return accessible


def _build_engine_order(
    engine_results: dict[str, list[SearchResult]],
    engine_order: list[str],
) -> list[str]:
    """Return all engines carrying results, sorted by configured priority.

    Engines missing from the declared order (e.g. a stale config entry)
    are appended afterward, sorted by name to stay deterministic.
    """
    order_index = {engine: index for index, engine in enumerate(engine_order)}
    extra_engines = sorted(engine for engine in engine_results if engine not in order_index)
    for offset, engine in enumerate(extra_engines):
        order_index[engine] = len(engine_order) + offset
    return sorted(engine_results, key=lambda name: order_index.get(name, len(order_index)))


def _normalized_entries(
    engine: str,
    results: list[SearchResult],
) -> list[tuple[str, SearchResult]]:
    """Pair each link-bearing result with its canonical URL."""
    entries: list[tuple[str, SearchResult]] = []
    for result in results or []:
        if result and result.link:
            entries.append((normalize_url(result.link), result))
    return entries


def merge_engine_results(
    engine_results: dict[str, list[SearchResult]],
    engine_order: list[str],
    limit: int,
) -> list[SearchResult]:
    """Merge per-engine result lists into one deduplicated, ranked list.

    Ranking rule (stable and explainable):

    1. Each engine's own results keep their internal rank (the order the
       engine returned them in).
    2. The merged list is a round-robin interleave: rank 0 of every engine
       (in *engine_order*), then rank 1 of every engine, and so on.  This
       gives every configured source a fair, position-independent share of
       the top slots instead of letting the first engine dominate.
    3. URLs are deduplicated on :func:`normalize_url`.  The first
       occurrence (by the rule above) wins the position; every other
       engine that returned the same URL is recorded in ``sources``.
    4. The merged list is capped at *limit*.

    Results without a link are dropped — a citation needs a URL.
    """
    if limit <= 0:
        return []

    per_engine = {engine: _normalized_entries(engine, results) for engine, results in engine_results.items()}
    max_depth = max((len(entries) for entries in per_engine.values()), default=0)
    ordered_engines = _build_engine_order(per_engine, engine_order)

    seen: OrderedDict[str, SearchResult] = OrderedDict()

    for rank in range(max_depth):
        for engine in ordered_engines:
            entries = per_engine[engine]
            if rank >= len(entries):
                continue
            normalized_url, result = entries[rank]
            existing = seen.get(normalized_url)
            if existing is not None:
                # Same canonical URL from another engine: keep the winning
                # position but remember every contributing source.
                if engine not in existing.sources:
                    existing.sources.append(engine)
                continue

            seen[normalized_url] = SearchResult(
                link=result.link,
                title=result.title,
                snippet=result.snippet,
                engine=engine,
                sources=[engine],
            )

            if len(seen) >= limit:
                return list(seen.values())

    return list(seen.values())


def resolve_engine_list(
    primary_engine: str,
    multi_engine_config: list[str] | str | None,
) -> list[str]:
    """Resolve the ordered, de-duplicated list of engines to query.

    Accepts either a JSON list (admin settings) or a comma-separated
    string (env var).  When no multi-engine list is configured the primary
    engine is returned alone, preserving the legacy single-engine
    behavior.
    """
    if isinstance(multi_engine_config, str):
        engines = [item.strip() for item in multi_engine_config.split(',') if item.strip()]
    elif isinstance(multi_engine_config, (list, tuple)):
        engines = [str(item).strip() for item in multi_engine_config if str(item).strip()]
    else:
        engines = []

    # The primary engine always participates and always comes first, so
    # existing single-engine setups keep their ordering and behavior.
    if primary_engine and primary_engine not in engines:
        engines.insert(0, primary_engine)
    elif primary_engine:
        engines.remove(primary_engine)
        engines.insert(0, primary_engine)

    # De-duplicate while preserving order.
    return list(dict.fromkeys(engines))


async def search_multi_web(
    engines: list[str],
    search_call: Callable[[str], Awaitable[list[SearchResult]]],
    query: str,
    count: int,
    *,
    engine_timeout: float | None = None,
) -> tuple[list[SearchResult], list[dict]]:
    """Run *query* against every engine in *engines* in parallel.

    ``search_call(engine)`` is an awaitable returned by a closure the
    caller builds from its own config and permission context; keeping it
    injected means this layer stays free of router/config imports.

    Fault isolation:

    - each engine is wrapped in :func:`asyncio.wait_for`, so a hung engine
      is abandoned after *engine_timeout* seconds;
    - exceptions are captured per engine instead of aborting the batch;
    - the returned failure list is ordered exactly like *engines*, which
      makes output deterministic and lets callers map notices to sources.

    Returns a tuple ``(merged_results, failures)`` where *failures* is a
    list of ``{"engine": str, "error": str, "timeout": bool}`` dicts.
    Nothing is written to module-level state, so concurrent calls never
    share queries or results.
    """
    failures: list[dict] = []
    if not engines:
        return [], failures

    async def _run_one(index: int, engine: str) -> tuple[str, list[SearchResult]]:
        try:
            if engine_timeout and engine_timeout > 0:
                results = await asyncio.wait_for(search_call(engine), timeout=engine_timeout)
            else:
                results = await search_call(engine)
        except TimeoutError:
            failures.append(
                {
                    'engine': engine,
                    'error': f'Timed out after {engine_timeout}s',
                    'timeout': True,
                    'order': index,
                }
            )
            log.warning('Multi-engine search: engine %r timed out after %ss', engine, engine_timeout)
            return engine, []
        except asyncio.CancelledError:
            raise
        except Exception as e:
            failures.append(
                {'engine': engine, 'error': str(e) or e.__class__.__name__, 'timeout': False, 'order': index}
            )
            log.warning('Multi-engine search: engine %r failed: %s', engine, e)
            return engine, []
        return engine, list(results or [])

    # gather preserves input order; failures settle in completion order, so
    # sort them by the captured engine index afterward for deterministic
    # output regardless of scheduling.
    settled = await asyncio.gather(*(_run_one(index, engine) for index, engine in enumerate(engines)))
    failures.sort(key=lambda item: item.pop('order'))

    engine_results = {engine: results for engine, results in settled}
    merged = merge_engine_results(engine_results, engines, count)
    return merged, failures

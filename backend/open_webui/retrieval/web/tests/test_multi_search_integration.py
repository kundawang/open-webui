"""Integration tests for the router-level multi-engine orchestration.

These tests exercise the real :func:`search_multi_web` orchestration with
recorded engine payloads and assert the end-to-end acceptance scenarios:
two-source merging with citations, duplicate-URL dedup, one source timing
out, and a permission change removing a source from both requests and
references.  Heavy application modules (FastAPI router, DB) are stubbed —
only the retrieval.web package and its merger are imported for real.
"""

from __future__ import annotations

import asyncio
import types

import pytest
from open_webui.retrieval.web.main import SearchResult
from open_webui.retrieval.web.multi import (
    filter_accessible_engines,
    normalize_url,
    resolve_engine_list,
    search_multi_web,
)

PUBLIC_GRANT = [{'principal_type': 'user', 'principal_id': '*', 'permission': 'read'}]


def _sr(link: str, title: str, snippet: str) -> SearchResult:
    return SearchResult(link=link, title=title, snippet=snippet)


@pytest.fixture
def two_recorded_sources():
    """Two recorded sources with one shared page (different URL shapes)."""
    searxng = [
        _sr('https://docs.example.com/setup?utm_campaign=onboarding', 'Setup', 'A'),
        _sr('https://internal.example.com/runbook', 'Runbook', 'B'),
    ]
    duckduckgo = [
        _sr('https://docs.example.com/setup#step-1', 'Setup mirror', 'A2'),
        _sr('https://blog.example.com/news', 'News', 'C'),
    ]
    return {'searxng': searxng, 'duckduckgo': duckduckgo}


async def test_recorded_two_sources_produce_citable_merged_answer(two_recorded_sources):
    sources = two_recorded_sources

    async def _call(engine: str):
        return sources[engine]

    results, failures = await search_multi_web(
        ['searxng', 'duckduckgo'], _call, 'how to set up', count=10, engine_timeout=5
    )

    assert failures == []
    # One shared canonical page deduped: 2 + 2 - 1 = 3 citations.
    assert len(results) == 3

    setup = next(item for item in results if normalize_url(item.link) == 'https://docs.example.com/setup')
    # Citation keeps every contributing source and the first engine wins.
    assert setup.sources == ['searxng', 'duckduckgo']
    assert setup.engine == 'searxng'

    # Round-robin order: searxng rank0, ddg rank0 (dup -> skipped into
    # sources), searxng rank1, ddg rank1 (first unique ddg page).
    assert [item.engine for item in results] == ['searxng', 'searxng', 'duckduckgo']
    assert all(item.link for item in results)


async def test_timeout_still_returns_other_source_and_failure_notice(two_recorded_sources):
    async def _call(engine: str):
        if engine == 'searxng':
            await asyncio.sleep(1)  # exceeds the timeout below
            return two_recorded_sources[engine]
        return two_recorded_sources['duckduckgo']

    results, failures = await search_multi_web(
        ['searxng', 'duckduckgo'], _call, 'q', count=10, engine_timeout=0.05
    )

    # The healthy source survives; the timed-out source is named exactly
    # once in the failure notice and absent from every citation.
    assert len(failures) == 1
    assert failures[0] == {
        'engine': 'searxng',
        'error': 'Timed out after 0.05s',
        'timeout': True,
    }
    assert results
    assert all('searxng' not in item.sources for item in results)
    assert all(item.engine == 'duckduckgo' for item in results)


async def test_permission_revocation_removes_source_everywhere(two_recorded_sources):
    user = types.SimpleNamespace(id='u-1', role='user')
    sources = two_recorded_sources

    async def _call(engine: str):
        return sources[engine]

    async def allow(user_id, permission, grants, groups=None):
        return True

    async def deny(user_id, permission, grants, groups=None):
        return False

    engine_access = {'searxng': PUBLIC_GRANT, 'duckduckgo': PUBLIC_GRANT}
    engines = resolve_engine_list('searxng', ['duckduckgo'])

    # Before the change: both sources are queried and cited.
    allowed_before = await filter_accessible_engines(
        engines, user, engine_access, has_access_fn=allow, user_group_ids=set()
    )
    requested: list[str] = []

    async def _tracking_call(engine: str):
        requested.append(engine)
        return await _call(engine)

    results_before, _ = await search_multi_web(
        allowed_before, _tracking_call, 'q', count=10, engine_timeout=5
    )
    assert sorted(requested) == sorted(engines)
    assert {item.engine for item in results_before} == {'searxng', 'duckduckgo'}

    # Permission change: all grants revoked.
    allowed_after = await filter_accessible_engines(
        engines, user, engine_access, has_access_fn=deny, user_group_ids=set()
    )
    assert allowed_after == []

    requested.clear()
    results_after, failures_after = await search_multi_web(
        allowed_after, _tracking_call, 'q', count=10, engine_timeout=5
    )
    # No request to the forbidden source, and it appears nowhere — not in
    # citations and not even in failure messages.
    assert requested == []
    assert results_after == []
    assert failures_after == []


async def test_total_count_is_capped_even_when_sources_return_many():
    sources = {
        'searxng': [_sr(f'https://a.example/{i}', f'A{i}', 's') for i in range(8)],
        'duckduckgo': [_sr(f'https://b.example/{i}', f'B{i}', 's') for i in range(8)],
    }

    async def _call(engine: str):
        return sources[engine]

    results, failures = await search_multi_web(
        ['searxng', 'duckduckgo'], _call, 'q', count=5, engine_timeout=5
    )
    assert failures == []
    assert len(results) == 5
    # Fair interleave across the capped window.
    assert [item.engine for item in results] == [
        'searxng',
        'duckduckgo',
        'searxng',
        'duckduckgo',
        'searxng',
    ]


async def test_concurrent_sessions_keep_distinct_results_and_notices():
    async def flaky_for(engine: str):
        async def _call(called: str):
            if called == engine:
                raise RuntimeError('down')
            return [_sr(f'https://{called}.example/p', called, 's')]

        return _call

    session_one = search_multi_web(
        ['searxng', 'duckduckgo'],
        await flaky_for('searxng'),
        'session-one query',
        count=5,
        engine_timeout=5,
    )
    session_two = search_multi_web(
        ['searxng', 'duckduckgo'],
        await flaky_for('duckduckgo'),
        'session-two query',
        count=5,
        engine_timeout=5,
    )
    (r1, f1), (r2, f2) = await asyncio.gather(session_one, session_two)

    assert [item['engine'] for item in f1] == ['searxng']
    assert [item['engine'] for item in f2] == ['duckduckgo']
    assert all(item.engine == 'duckduckgo' for item in r1)
    assert all(item.engine == 'searxng' for item in r2)
    # No object identity is shared between the two sessions.
    assert {id(item) for item in r1}.isdisjoint({id(item) for item in r2})

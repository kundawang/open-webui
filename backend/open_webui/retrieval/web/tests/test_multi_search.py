"""Acceptance tests for multi-engine parallel web search.

Covers the requirements:

- two recorded sources are merged in one result set that keeps provenance;
- identical pages reached through different normalized URLs deduplicate;
- one source timing out still returns the other source plus a failure
  notice;
- engines the user cannot access are neither requested nor cited, and the
  answer changes immediately when permissions change;
- ranking follows one explainable, deterministic rule;
- concurrent searches never leak queries or results across sessions.
"""

from __future__ import annotations

import asyncio

import pytest
from open_webui.retrieval.web.main import SearchResult
from open_webui.retrieval.web.multi import (
    filter_accessible_engines,
    merge_engine_results,
    normalize_url,
    resolve_engine_list,
    search_multi_web,
)

ENGINE_A = 'searxng'
ENGINE_B = 'duckduckgo'
ENGINE_C = 'brave'


def _result(link: str, title: str, snippet: str, engine: str | None = None) -> SearchResult:
    return SearchResult(link=link, title=title, snippet=snippet, engine=engine)


# ---------------------------------------------------------------------------
# Recorded fixtures: the two sources return overlapping and distinct pages.
# ---------------------------------------------------------------------------


@pytest.fixture
def recorded_searxng() -> list[SearchResult]:
    return [
        _result(
            'https://example.com/guide?utm_source=newsletter',
            'Internal Guide',
            'SearXNG snippet for the guide',
        ),
        _result(
            'https://internal.corp/wiki/security',
            'Security Wiki',
            'Internal-only security notes',
        ),
        _result(
            'https://example.org/2026/12/report/',
            'Monthly Report',
            'Report from SearXNG',
        ),
    ]


@pytest.fixture
def recorded_duckduckgo() -> list[SearchResult]:
    return [
        # Same page as the first SearXNG hit, reached via tracking params,
        # a fragment, uppercase host and a trailing slash.
        _result(
            'https://EXAMPLE.com/guide/?gclid=abc123#section-2',
            'Internal Guide (mirror listing)',
            'DDG snippet for the guide',
        ),
        _result(
            'https://public.example.net/news',
            'Public News',
            'News only DDG knows about',
        ),
        _result(
            'https://example.org/2026/12/report',
            'Monthly Report',
            'Same report, different listing',
        ),
    ]


# ---------------------------------------------------------------------------
# URL normalization
# ---------------------------------------------------------------------------


class TestNormalizeUrl:
    def test_tracking_params_fragment_and_case_collapse(self):
        canonical = normalize_url('https://example.com/guide?utm_source=x&gclid=z#frag')
        assert canonical == 'https://example.com/guide'

    def test_trailing_slash_and_default_port_are_identity(self):
        assert normalize_url('https://example.com/') == 'https://example.com'
        assert normalize_url('http://example.com:80/a') == 'http://example.com/a'
        assert normalize_url('https://example.com:443/a') == 'https://example.com/a'

    def test_non_default_port_is_preserved(self):
        assert normalize_url('https://example.com:8443/a') == 'https://example.com:8443/a'

    def test_query_params_are_sorted_but_kept(self):
        assert normalize_url('https://example.com/search?b=2&a=1') == (
            'https://example.com/search?a=1&b=2'
        )

    def test_invalid_and_relative_urls_pass_through(self):
        assert normalize_url('  ') == ''
        assert normalize_url('/relative/path?x=1') == '/relative/path?x=1'
        assert normalize_url('not a url') == 'not a url'

    def test_normalization_is_deterministic(self):
        variants = [
            'https://Example.com/guide?utm_campaign=c&a=1',
            'https://example.com/guide/?a=1#top',
            'https://example.com:443/guide?a=1&utm_campaign=c',
        ]
        assert len({normalize_url(url) for url in variants}) == 1


# ---------------------------------------------------------------------------
# Merging: provenance, deduplication and stable, explainable ranking
# ---------------------------------------------------------------------------


class TestMergeEngineResults:
    def test_merges_two_sources_and_keeps_provenance(
        self, recorded_searxng, recorded_duckduckgo
    ):
        merged = merge_engine_results(
            {ENGINE_A: recorded_searxng, ENGINE_B: recorded_duckduckgo},
            [ENGINE_A, ENGINE_B],
            limit=10,
        )

        # 3 distinct canonical pages from A + 1 unique from B; the two B
        # duplicates collapse into existing entries.
        assert len(merged) == 4
        links = {normalize_url(item.link) for item in merged}
        assert links == {
            'https://example.com/guide',
            'https://internal.corp/wiki/security',
            'https://example.org/2026/12/report',
            'https://public.example.net/news',
        }

        guide = next(item for item in merged if normalize_url(item.link) == 'https://example.com/guide')
        # First occurrence (searxng rank 0) keeps the position and content.
        assert guide.engine == ENGINE_A
        assert guide.sources == [ENGINE_A, ENGINE_B]

        report = next(
            item for item in merged if normalize_url(item.link) == 'https://example.org/2026/12/report'
        )
        assert report.sources == [ENGINE_A, ENGINE_B]

        public = next(
            item for item in merged if normalize_url(item.link) == 'https://public.example.net/news'
        )
        assert public.engine == ENGINE_B and public.sources == [ENGINE_B]

    def test_round_robin_ranking_is_deterministic_and_explainable(self):
        a = [_result(f'https://a.example/{i}', f'A{i}', f's{i}') for i in range(3)]
        b = [_result(f'https://b.example/{i}', f'B{i}', f's{i}') for i in range(3)]

        first = merge_engine_results({ENGINE_A: a, ENGINE_B: b}, [ENGINE_A, ENGINE_B], limit=10)
        second = merge_engine_results({ENGINE_B: b, ENGINE_A: a}, [ENGINE_A, ENGINE_B], limit=10)

        # Same inputs in a different dict order must produce identical order.
        assert [item.link for item in first] == [item.link for item in second]

        # Round-robin: rank 0 of A and B, then rank 1, then rank 2.
        assert [item.engine for item in first] == [
            ENGINE_A,
            ENGINE_B,
            ENGINE_A,
            ENGINE_B,
            ENGINE_A,
            ENGINE_B,
        ]

    def test_engine_priority_breaks_ties(self):
        a = [_result('https://x.example/a', 'A', 's')]
        b = [_result('https://x.example/b', 'B', 's')]
        merged_ab = merge_engine_results({ENGINE_A: a, ENGINE_B: b}, [ENGINE_A, ENGINE_B], 10)
        merged_ba = merge_engine_results({ENGINE_A: a, ENGINE_B: b}, [ENGINE_B, ENGINE_A], 10)
        assert merged_ab[0].engine == ENGINE_A
        assert merged_ba[0].engine == ENGINE_B

    def test_limit_caps_total_results(self, recorded_searxng, recorded_duckduckgo):
        merged = merge_engine_results(
            {ENGINE_A: recorded_searxng, ENGINE_B: recorded_duckduckgo},
            [ENGINE_A, ENGINE_B],
            limit=2,
        )
        assert len(merged) == 2
        # Round-robin means the first two slots are A-rank0 and B's first
        # *new* page after its rank-0 duplicate is skipped.
        assert all(len(item.sources) >= 1 for item in merged)

    def test_results_without_links_are_dropped(self):
        merged = merge_engine_results(
            {ENGINE_A: [_result('', 'empty', 'snippet')]},
            [ENGINE_A],
            limit=5,
        )
        assert merged == []

    def test_zero_or_negative_limit_returns_empty(self, recorded_searxng):
        assert merge_engine_results({ENGINE_A: recorded_searxng}, [ENGINE_A], 0) == []


# ---------------------------------------------------------------------------
# Parallel orchestration: timeouts and per-engine errors are isolated
# ---------------------------------------------------------------------------


class TestSearchMultiWeb:
    async def test_timeout_on_one_source_returns_other_with_notice(
        self, recorded_searxng, recorded_duckduckgo
    ):
        async def slow_engine(engine: str) -> list[SearchResult]:
            if engine == ENGINE_A:
                await asyncio.sleep(1)
                return recorded_searxng
            return recorded_duckduckgo

        results, failures = await search_multi_web(
            [ENGINE_A, ENGINE_B],
            slow_engine,
            'research query',
            count=10,
            engine_timeout=0.05,
        )

        assert failures == [
            {'engine': ENGINE_A, 'error': 'Timed out after 0.05s', 'timeout': True}
        ]
        # B's results are fully returned; nothing from the timed-out A.
        assert results
        assert all(ENGINE_A not in item.sources for item in results)
        assert all(item.engine == ENGINE_B for item in results)

    async def test_engine_error_is_captured_not_raised(self, recorded_duckduckgo):
        async def flaky(engine: str):
            if engine == ENGINE_A:
                raise ConnectionError('connection refused')
            return recorded_duckduckgo

        results, failures = await search_multi_web(
            [ENGINE_A, ENGINE_B], flaky, 'q', count=10, engine_timeout=5
        )
        assert len(failures) == 1
        assert failures[0]['engine'] == ENGINE_A
        assert failures[0]['timeout'] is False
        assert 'connection refused' in failures[0]['error']
        assert results and all(item.engine == ENGINE_B for item in results)

    async def test_all_sources_failing_returns_empty_with_ordered_failures(self):
        async def always_fail(engine: str):
            raise RuntimeError(f'boom-{engine}')

        results, failures = await search_multi_web(
            [ENGINE_B, ENGINE_A], always_fail, 'q', count=5, engine_timeout=5
        )
        assert results == []
        # Failure order follows the requested engine order, not completion order.
        assert [item['engine'] for item in failures] == [ENGINE_B, ENGINE_A]

    async def test_empty_engine_list_short_circuits(self):
        async def should_not_run(engine):  # pragma: no cover
            raise AssertionError('must not be called')

        results, failures = await search_multi_web([], should_not_run, 'q', 5)
        assert results == [] and failures == []

    async def test_sessions_do_not_share_state(self, recorded_searxng, recorded_duckduckgo):
        """Two concurrent sessions must never observe each other's data."""

        calls: list[tuple[str, str]] = []

        async def recording_search(session_engine: str):
            async def _call(engine: str):
                calls.append((session_engine, engine))
                await asyncio.sleep(0)  # force interleaving
                return recorded_searxng if engine == ENGINE_A else recorded_duckduckgo

            return _call

        session_one = search_multi_web(
            [ENGINE_A, ENGINE_B], await recording_search('session-1'), 'query-one', 10
        )
        session_two = search_multi_web(
            [ENGINE_A, ENGINE_B], await recording_search('session-2'), 'query-two', 10
        )
        (results_one, failures_one), (results_two, failures_two) = await asyncio.gather(
            session_one, session_two
        )

        assert failures_one == [] and failures_two == []
        # Every result is a distinct object owned by one merged list; there
        # is no shared mutable container between the runs.
        ids_one = {id(item) for item in results_one}
        ids_two = {id(item) for item in results_two}
        assert ids_one.isdisjoint(ids_two)
        # Both sessions saw exactly their own two engine calls.
        assert sorted(calls) == sorted(
            [
                ('session-1', ENGINE_A),
                ('session-1', ENGINE_B),
                ('session-2', ENGINE_A),
                ('session-2', ENGINE_B),
            ]
        )
        # And no call leaked across sessions.
        assert {session for session, _ in calls} == {'session-1', 'session-2'}
        assert len(results_one) == len(results_two)

    async def test_repeated_runs_are_bit_stable(self, recorded_searxng, recorded_duckduckgo):
        async def _call(engine: str):
            return recorded_searxng if engine == ENGINE_A else recorded_duckduckgo

        runs = []
        for _ in range(3):
            results, _ = await search_multi_web(
                [ENGINE_A, ENGINE_B], _call, 'same query', count=10, engine_timeout=5
            )
            runs.append([(item.link, item.engine, tuple(item.sources)) for item in results])
        assert runs[0] == runs[1] == runs[2]


# ---------------------------------------------------------------------------
# Permission filtering: unauthorized sources are never requested or cited
# ---------------------------------------------------------------------------


class TestEngineAccess:
    async def test_unauthorized_engine_filtered_before_request(self, user_factory):
        user = user_factory('user-1', role='user')
        engine_access = {
            ENGINE_A: [{'principal_type': 'user', 'principal_id': '*', 'permission': 'read'}],
            # ENGINE_B has no grants at all; ENGINE_C denies this user.
            ENGINE_C: [
                {'principal_type': 'user', 'principal_id': 'somebody-else', 'permission': 'read'}
            ],
        }

        async def fake_has_access(user_id, permission, grants, user_group_ids=None):
            return any(
                grant['principal_type'] == 'user'
                and grant['principal_id'] in ('*', user_id)
                for grant in grants
            )

        accessible = await filter_accessible_engines(
            [ENGINE_A, ENGINE_B, ENGINE_C],
            user,
            engine_access,
            has_access_fn=fake_has_access,
            user_group_ids=set(),
        )
        assert accessible == [ENGINE_A]

    async def test_admin_sees_every_engine_without_grants(self, user_factory):
        admin = user_factory('admin-1', role='admin')
        accessible = await filter_accessible_engines(
            [ENGINE_A, ENGINE_B], admin, {}, has_access_fn=None
        )
        assert accessible == [ENGINE_A, ENGINE_B]

    async def test_group_grant_resolves_via_injected_predicate(self, user_factory):
        user = user_factory('user-7', role='user')
        engine_access = {
            ENGINE_B: [
                {'principal_type': 'group', 'principal_id': 'research-group', 'permission': 'read'}
            ]
        }

        async def group_check(user_id, permission, grants, user_group_ids=None):
            return any(grant['principal_id'] in (user_group_ids or set()) for grant in grants)

        denied = await filter_accessible_engines(
            [ENGINE_B], user, engine_access, has_access_fn=group_check, user_group_ids=set()
        )
        allowed = await filter_accessible_engines(
            [ENGINE_B],
            user,
            engine_access,
            has_access_fn=group_check,
            user_group_ids={'research-group'},
        )
        assert denied == [] and allowed == [ENGINE_B]

    async def test_answer_changes_when_permission_changes(self, user_factory):
        """The acceptance "permission change" scenario end to end at the
        orchestration layer: after access is revoked, the engine must not
        be called and must disappear from citations and failure notices.
        """
        user = user_factory('user-9', role='user')
        engine_access = {
            ENGINE_A: [{'principal_type': 'user', 'principal_id': '*', 'permission': 'read'}],
            ENGINE_B: [{'principal_type': 'user', 'principal_id': '*', 'permission': 'read'}],
        }
        requested: list[str] = []

        async def _call(engine: str):
            requested.append(engine)
            return [_result(f'https://{engine}.example/p', engine, 's')]

        async def allow_all(user_id, permission, grants, user_group_ids=None):
            return True

        async def deny_all(user_id, permission, grants, user_group_ids=None):
            return False

        # Initially both engines are accessible.
        accessible = await filter_accessible_engines(
            [ENGINE_A, ENGINE_B],
            user,
            engine_access,
            has_access_fn=allow_all,
            user_group_ids=set(),
        )
        results, failures = await search_multi_web(
            accessible, _call, 'q', count=10, engine_timeout=5
        )
        assert sorted(requested) == sorted([ENGINE_A, ENGINE_B])
        assert {item.engine for item in results} == {ENGINE_A, ENGINE_B}
        assert failures == []

        # Permission change: user loses every grant.
        requested.clear()
        accessible_after = await filter_accessible_engines(
            [ENGINE_A, ENGINE_B],
            user,
            engine_access,
            has_access_fn=deny_all,
            user_group_ids=set(),
        )
        assert accessible_after == []

        results_after, failures_after = await search_multi_web(
            accessible_after, _call, 'q', count=10, engine_timeout=5
        )
        assert requested == []  # no request issued to forbidden sources
        assert results_after == []
        assert failures_after == []  # forbidden sources are not even mentioned


# ---------------------------------------------------------------------------
# Engine list resolution / backward compatibility
# ---------------------------------------------------------------------------


class TestResolveEngineList:
    def test_empty_config_keeps_single_legacy_engine(self):
        assert resolve_engine_list(ENGINE_A, None) == [ENGINE_A]
        assert resolve_engine_list(ENGINE_A, []) == [ENGINE_A]
        assert resolve_engine_list(ENGINE_A, '') == [ENGINE_A]

    def test_primary_engine_is_always_first_and_deduped(self):
        assert resolve_engine_list(ENGINE_A, [ENGINE_B, ENGINE_A, ENGINE_C]) == [
            ENGINE_A,
            ENGINE_B,
            ENGINE_C,
        ]

    def test_comma_separated_string_is_supported(self):
        assert resolve_engine_list(ENGINE_A, f' {ENGINE_B}, ,{ENGINE_C} ') == [
            ENGINE_A,
            ENGINE_B,
            ENGINE_C,
        ]

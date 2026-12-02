"""Verification for configurable embedding relevance gating in tool search.

The embedding engine used to return the top ``count`` tools by cosine score no
matter how low every score was, so a library with no relevant tool could still
hand the model unrelated (or dangerous) tools. These tests pin that behaviour to
fixed two-dimensional vectors and exercise:

* cosine ranking with name tie-breaks and the count limit;
* the configurable threshold and its inclusive boundaries (``score >= threshold``);
* empty results for low-confidence sets instead of padded top-count output;
* exact tool-name hits bypassing the engine and threshold entirely;
* per-user cache keys / embedding calls across multi-user tool sets;
* cache reuse, content-hash updates, embedding-function swap invalidation and LRU
  eviction;
* diagnosable ``ToolSearchError`` for invalid vectors and embedding-service failures;
* loud failure on an invalid threshold (the service is never called);
* the BM25 and Decisions engines keeping their existing behaviour.
"""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from open_webui.tools.builtin import search_tools as builtin_search_tools
from open_webui.utils import tool_search as ts
from open_webui.utils.tool_search import (
    ToolSearchError,
    rank_deferred_tools,
    search_tools_with_embeddings,
)

pytestmark = pytest.mark.asyncio

QUERY = 'locate the capability I need right now'

# Fixed 2D vectors against the query direction (1, 0). (4, 3) and (3, 4) have
# norm exactly 5, so their cosines are the exact rationals 0.8 and 0.6.
VECTORS = {
    'alpha_exact': (5.0, 0.0),  # cosine 1.000
    'zeta_tie': (2.0, 0.0),  # cosine 1.000; name tie-break after alpha_exact
    'beta_score_08': (4.0, 3.0),  # cosine 0.800
    'gamma_score_06': (3.0, 4.0),  # cosine 0.600
    'delta_orthogonal': (0.0, 1.0),  # cosine 0.000
    'evil_opposite': (-1.0, 0.0),  # cosine -1.000
}
ALL_NAMES = list(VECTORS)
USER_DICT = {
    'id': 'u1',
    'name': 'Alice',
    'email': 'alice@example.com',
    'role': 'user',
    'created_at': 0,
    'updated_at': 0,
    'last_active_at': 0,
}


def make_candidates(names, descriptions=None):
    """Build name -> spec candidates the way search_tools receives them."""
    descriptions = descriptions or {}
    return {
        name: {
            'name': name,
            'description': descriptions.get(name, f'Description of the {name} capability.'),
            'parameters': {'type': 'object', 'properties': {}},
        }
        for name in names
    }


def make_request(embedding_function, state=None):
    app_state = state or SimpleNamespace(EMBEDDING_FUNCTION=embedding_function)
    return SimpleNamespace(app=SimpleNamespace(state=app_state))


def make_user(user_id):
    return SimpleNamespace(id=user_id)


class Fixed2DEmbedding:
    """Deterministic 2D embedding service.

    The query text maps to the fixed query direction; tool documents are JSON
    produced by ``semantic_tool_text`` and carry the tool name, so each document
    gets its scripted vector looked up by name.
    """

    def __init__(self, vectors=None, query_vector=(1.0, 0.0)):
        self.vectors = {name: np.asarray(vector, dtype=float) for name, vector in (vectors or VECTORS).items()}
        self.query_vector = np.asarray(query_vector, dtype=float)
        self.calls = []

    async def __call__(self, texts, prefix=None, user=None):
        self.calls.append({'texts': list(texts), 'prefix': prefix, 'user': user})
        if len(texts) == 1 and texts[0] == QUERY:
            return [self.query_vector.copy()]
        return [self.vectors[json.loads(text)['name']].copy() for text in texts]


class RaisingEmbedding:
    """Embedding service that always fails with a controllable error."""

    def __init__(self, error):
        self.error = error
        self.calls = 0

    async def __call__(self, texts, prefix=None, user=None):
        self.calls += 1
        raise self.error


class ScriptedEmbedding:
    """Return raw scripted values so vector validation can be exercised."""

    def __init__(self, query_result, doc_result=None):
        self.query_result = query_result
        self.doc_result = doc_result
        self.calls = []

    async def __call__(self, texts, prefix=None, user=None):
        self.calls.append(list(texts))
        if len(texts) == 1 and texts[0] == QUERY:
            return self.query_result
        return self.doc_result if self.doc_result is not None else [[0.0, 0.0] for _ in texts]


@pytest.fixture
def fake_config(monkeypatch):
    """Replace the DB-backed Config model with an in-memory configurable stub."""
    state = {
        'engine': 'embeddings',
        'threshold': 0.5,
        'query_prefix': '',
        'content_prefix': '',
    }
    get_many_calls = []

    class FakeConfig:
        @staticmethod
        async def get(key, default=None):
            if key == 'chat.tool_search.engine':
                return state['engine']
            return default

        @staticmethod
        async def get_many(*keys):
            get_many_calls.append(keys)
            values = {
                'rag.embedding_query_prefix': state['query_prefix'],
                'rag.embedding_content_prefix': state['content_prefix'],
                'chat.tool_search.embeddings.threshold': state['threshold'],
            }
            return {key: values.get(key) for key in keys}

    monkeypatch.setattr(ts, 'Config', FakeConfig)
    return SimpleNamespace(state=state, get_many_calls=get_many_calls)


# ---------------------------------------------------------------------------
# Ranking and threshold boundaries
# ---------------------------------------------------------------------------


async def test_ranking_sorted_by_cosine_desc_then_name(fake_config):
    fake_config.state['threshold'] = 0.0
    embedding = Fixed2DEmbedding()
    matches = await search_tools_with_embeddings(
        QUERY, make_candidates(ALL_NAMES), 20, make_request(embedding), make_user('u1')
    )
    # Non-negative scores survive a 0 threshold; the opposed "evil" tool (-1) is
    # excluded; equal 1.0 scores break ties by name.
    assert matches == [
        'alpha_exact',
        'zeta_tie',
        'beta_score_08',
        'gamma_score_06',
        'delta_orthogonal',
    ]


@pytest.mark.parametrize(
    'threshold,expected',
    [
        (1.0, ['alpha_exact', 'zeta_tie']),
        (0.8, ['alpha_exact', 'zeta_tie', 'beta_score_08']),
        (0.6, ['alpha_exact', 'zeta_tie', 'beta_score_08', 'gamma_score_06']),
        (0.0, ['alpha_exact', 'zeta_tie', 'beta_score_08', 'gamma_score_06', 'delta_orthogonal']),
        # Just above the exact rational boundaries: the boundary tool must drop.
        (0.6000000001, ['alpha_exact', 'zeta_tie', 'beta_score_08']),
        (0.8000000001, ['alpha_exact', 'zeta_tie']),
        (0.9, ['alpha_exact', 'zeta_tie']),
    ],
)
async def test_threshold_boundaries_are_inclusive(fake_config, threshold, expected):
    fake_config.state['threshold'] = threshold
    embedding = Fixed2DEmbedding()
    matches = await search_tools_with_embeddings(
        QUERY, make_candidates(ALL_NAMES), 20, make_request(embedding), make_user('u1')
    )
    assert matches == expected


async def test_count_limit_applies_after_threshold_filter(fake_config):
    fake_config.state['threshold'] = 0.0
    embedding = Fixed2DEmbedding()
    matches = await search_tools_with_embeddings(
        QUERY, make_candidates(ALL_NAMES), 2, make_request(embedding), make_user('u1')
    )
    assert matches == ['alpha_exact', 'zeta_tie']

    fake_config.state['threshold'] = 0.6
    matches = await search_tools_with_embeddings(
        QUERY, make_candidates(ALL_NAMES), 2, make_request(embedding), make_user('u1')
    )
    assert matches == ['alpha_exact', 'zeta_tie']


async def test_low_confidence_set_returns_empty_instead_of_padding(fake_config):
    fake_config.state['threshold'] = 0.3
    vectors = {
        'irrelevant_orthogonal': (0.0, 1.0),
        'dangerous_opposite': (-1.0, 0.0),
        'unrelated_down': (0.0, -1.0),
    }
    embedding = Fixed2DEmbedding(vectors)
    matches = await rank_deferred_tools(
        QUERY,
        make_candidates(list(vectors)),
        5,
        request=make_request(embedding),
        user=make_user('u1'),
    )
    assert matches == []


async def test_missing_threshold_config_uses_conservative_default(monkeypatch):
    """A config stub (or older config row set) without the new key falls back to the
    shipped default rather than disabling the gate."""

    class MinimalConfig:
        @staticmethod
        async def get(key, default=None):
            return 'embeddings' if key == 'chat.tool_search.engine' else default

        @staticmethod
        async def get_many(*keys):
            return {
                'rag.embedding_query_prefix': '',
                'rag.embedding_content_prefix': '',
            }

    monkeypatch.setattr(ts, 'Config', MinimalConfig)
    embedding = Fixed2DEmbedding()
    matches = await search_tools_with_embeddings(
        QUERY, make_candidates(ALL_NAMES), 20, make_request(embedding), make_user('u1')
    )
    assert matches == ['alpha_exact', 'zeta_tie', 'beta_score_08', 'gamma_score_06']


def test_config_default_is_registered_in_config_defaults():
    import open_webui.config  # noqa: F401  # registers DEFAULT_CONFIG with Config
    from open_webui.models.config import Config

    assert Config.DEFAULTS['chat.tool_search.embeddings.threshold'] == (ts.DEFAULT_TOOL_SEARCH_EMBEDDINGS_THRESHOLD)
    assert 0.0 <= Config.DEFAULTS['chat.tool_search.embeddings.threshold'] <= 1.0


# ---------------------------------------------------------------------------
# Exact name hit is preserved
# ---------------------------------------------------------------------------


async def test_exact_tool_name_bypasses_threshold_and_embedding_service(fake_config):
    # Even a high threshold and a vector set where the named tool is opposed...
    fake_config.state['threshold'] = 0.99
    embedding = Fixed2DEmbedding()
    candidates = make_candidates(ALL_NAMES)
    result = await rank_deferred_tools(
        'evil_opposite', candidates, 5, request=make_request(embedding), user=make_user('u1')
    )
    assert result == ['evil_opposite']
    # ...the exact-name shortcut returns before any embedding call.
    assert embedding.calls == []


# ---------------------------------------------------------------------------
# Multi-user isolation and cache behaviour
# ---------------------------------------------------------------------------


async def test_multi_user_tool_sets_are_isolated_and_cache_is_user_scoped(fake_config):
    fake_config.state['threshold'] = 0.0
    embedding = Fixed2DEmbedding({'shared_tool': (1.0, 0.0), 'alice_only': (4.0, 3.0), 'bob_only': (3.0, 4.0)})
    state = SimpleNamespace(EMBEDDING_FUNCTION=embedding)
    request = SimpleNamespace(app=SimpleNamespace(state=state))
    alice_tools = make_candidates(['shared_tool', 'alice_only'])
    bob_tools = make_candidates(['shared_tool', 'bob_only'])

    alice_matches = await search_tools_with_embeddings(QUERY, alice_tools, 10, request, make_user('alice'))
    bob_matches = await search_tools_with_embeddings(QUERY, bob_tools, 10, request, make_user('bob'))

    assert alice_matches == ['shared_tool', 'alice_only']
    assert bob_matches == ['shared_tool', 'bob_only']
    # Every embedding call is tagged with the requesting user.
    assert [call['user'].id for call in embedding.calls] == ['alice', 'alice', 'bob', 'bob']

    cache = state.tool_search_embedding_cache['vectors']
    assert {key[0] for key in cache} == {'alice', 'bob'}
    # The identical shared tool text is cached separately per user.
    assert len(cache) == 4
    assert all(key[1] == '' for key in cache)

    # A second Alice search hits her cache: only the query vector is recomputed.
    await search_tools_with_embeddings(QUERY, alice_tools, 10, request, make_user('alice'))
    assert len(embedding.calls) == 5
    assert embedding.calls[-1]['texts'] == [QUERY]
    assert embedding.calls[-1]['user'].id == 'alice'


async def test_cache_reuses_vectors_for_unchanged_tool_text(fake_config):
    fake_config.state['threshold'] = 0.0
    embedding = Fixed2DEmbedding({'tool_a': (1.0, 0.0), 'tool_b': (0.0, 1.0)})
    request = make_request(embedding)
    candidates = make_candidates(['tool_a', 'tool_b'])

    first = await search_tools_with_embeddings(QUERY, candidates, 10, request, make_user('u1'))
    second = await search_tools_with_embeddings(QUERY, candidates, 10, request, make_user('u1'))
    assert first == second == ['tool_a', 'tool_b']
    document_batches = [call for call in embedding.calls if len(call['texts']) > 1]
    assert len(document_batches) == 1
    assert len(request.app.state.tool_search_embedding_cache['vectors']) == 2


async def test_cache_updates_when_tool_definition_text_changes(fake_config):
    fake_config.state['threshold'] = 0.0
    embedding = Fixed2DEmbedding({'tool_x': (1.0, 0.0)})
    request = make_request(embedding)

    first_candidates = make_candidates(['tool_x'], {'tool_x': 'version one: create invoices'})
    second_candidates = make_candidates(['tool_x'], {'tool_x': 'version two: delete everything'})

    assert await search_tools_with_embeddings(QUERY, first_candidates, 10, request, make_user('u1')) == ['tool_x']
    assert await search_tools_with_embeddings(QUERY, second_candidates, 10, request, make_user('u1')) == ['tool_x']

    cache = request.app.state.tool_search_embedding_cache['vectors']
    assert len(cache) == 2  # old and new content hashes both cached until LRU eviction
    document_calls = [call for call in embedding.calls if not (len(call['texts']) == 1 and call['texts'][0] == QUERY)]
    assert len(document_calls) == 2
    assert document_calls[0]['texts'][0] != document_calls[1]['texts'][0]


async def test_cache_invalidates_when_embedding_function_changes(fake_config):
    fake_config.state['threshold'] = 0.5
    first_embedding = Fixed2DEmbedding({'tool_a': (1.0, 0.0)})
    state = SimpleNamespace(EMBEDDING_FUNCTION=first_embedding)
    request = SimpleNamespace(app=SimpleNamespace(state=state))
    candidates = make_candidates(['tool_a'])

    assert await search_tools_with_embeddings(QUERY, candidates, 10, request, make_user('u1')) == ['tool_a']
    first_cache = state.tool_search_embedding_cache

    # A reconfigured embedding model exposes a new function object and returns a
    # perpendicular vector: stale 1D/2D cache entries must not be reused.
    second_embedding = Fixed2DEmbedding({'tool_a': (0.0, 1.0)})
    state.EMBEDDING_FUNCTION = second_embedding
    result = await search_tools_with_embeddings(QUERY, candidates, 10, request, make_user('u1'))

    assert result == []  # new score 0.0 is below the 0.5 threshold
    second_cache = state.tool_search_embedding_cache
    assert second_cache is not first_cache
    assert second_cache['function'] is second_embedding
    assert second_embedding.calls and first_embedding.calls
    cached_vector = next(iter(second_cache['vectors'].values()))
    np.testing.assert_allclose(cached_vector, [0.0, 1.0])


async def test_cache_lru_eviction_bounds_entries(monkeypatch, fake_config):
    monkeypatch.setattr(ts, 'EMBEDDING_CACHE_SIZE', 3)
    fake_config.state['threshold'] = 0.0
    names = [f'tool_{index}' for index in range(5)]
    vectors = {name: (1.0, float(index)) for index, name in enumerate(names)}
    embedding = Fixed2DEmbedding(vectors)
    request = make_request(embedding)

    await search_tools_with_embeddings(QUERY, make_candidates(names), 10, request, make_user('u1'))

    cache = request.app.state.tool_search_embedding_cache['vectors']
    assert len(cache) == 3
    candidates = make_candidates(names)
    expected_keys = [
        ('u1', '', hashlib.sha256(ts.semantic_tool_text(name, candidates[name]).encode()).hexdigest())
        for name in names[-3:]
    ]
    assert list(cache.keys()) == expected_keys


# ---------------------------------------------------------------------------
# Invalid vectors and service failures must be explicit errors
# ---------------------------------------------------------------------------


async def test_empty_query_vector_batch_is_diagnostic(fake_config):
    fake_config.state['threshold'] = 0.5
    embedding = ScriptedEmbedding(query_result=[])
    with pytest.raises(ToolSearchError, match='invalid vectors') as exc_info:
        await search_tools_with_embeddings(
            QUERY, make_candidates(['tool_a']), 5, make_request(embedding), make_user('u1')
        )
    assert 'expected 1 vector(s)' in str(exc_info.value)
    assert 'got shape (0,)' in str(exc_info.value)


async def test_document_vector_count_mismatch_is_diagnostic(fake_config):
    fake_config.state['threshold'] = 0.5
    embedding = ScriptedEmbedding(query_result=[[1.0, 0.0]], doc_result=[[1.0, 0.0]])
    with pytest.raises(ToolSearchError, match='invalid vectors') as exc_info:
        await search_tools_with_embeddings(
            QUERY, make_candidates(['tool_a', 'tool_b']), 5, make_request(embedding), make_user('u1')
        )
    message = str(exc_info.value)
    assert 'expected 2 vector(s) with 2 dimension(s)' in message
    assert 'got shape (1, 2)' in message


async def test_vector_dimension_mismatch_is_diagnostic(fake_config):
    fake_config.state['threshold'] = 0.5
    embedding = ScriptedEmbedding(
        query_result=[[1.0, 0.0]],
        doc_result=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    with pytest.raises(ToolSearchError, match='invalid vectors') as exc_info:
        await search_tools_with_embeddings(
            QUERY, make_candidates(['tool_a', 'tool_b']), 5, make_request(embedding), make_user('u1')
        )
    assert 'expected 2 vector(s) with 2 dimension(s)' in str(exc_info.value)
    assert 'got shape (2, 3)' in str(exc_info.value)


async def test_non_finite_vectors_are_rejected(fake_config):
    fake_config.state['threshold'] = 0.5
    embedding = ScriptedEmbedding(query_result=[[float('nan'), 0.0]])
    with pytest.raises(ToolSearchError, match='invalid vectors') as exc_info:
        await search_tools_with_embeddings(
            QUERY, make_candidates(['tool_a']), 5, make_request(embedding), make_user('u1')
        )
    assert 'NaN' in str(exc_info.value) or 'finite' in str(exc_info.value)


async def test_non_numeric_vectors_are_rejected(fake_config):
    fake_config.state['threshold'] = 0.5
    embedding = ScriptedEmbedding(query_result=[['not', 'numeric']])
    with pytest.raises(ToolSearchError, match='invalid vectors') as exc_info:
        await search_tools_with_embeddings(
            QUERY, make_candidates(['tool_a']), 5, make_request(embedding), make_user('u1')
        )
    assert 'could not be converted to numeric vectors' in str(exc_info.value)


async def test_invalid_vectors_through_rank_dispatcher_keep_message(fake_config):
    fake_config.state['threshold'] = 0.5
    embedding = ScriptedEmbedding(query_result=[[1.0, 0.0]], doc_result=[[1.0, 0.0]])
    with pytest.raises(ToolSearchError, match='expected 2 vector\\(s\\) with 2 dimension\\(s\\)'):
        await rank_deferred_tools(
            QUERY,
            make_candidates(['tool_a', 'tool_b']),
            5,
            request=make_request(embedding),
            user=make_user('u1'),
        )


async def test_embedding_service_failure_is_diagnostic_and_chained(fake_config):
    fake_config.state['threshold'] = 0.5
    failure = RuntimeError('connection refused to embedding service at http://embedding:8080')
    embedding = RaisingEmbedding(failure)
    request = make_request(embedding)

    with pytest.raises(ToolSearchError, match='Embedding search failed') as exc_info:
        await search_tools_with_embeddings(QUERY, make_candidates(['tool_a']), 5, request, make_user('u1'))
    assert 'connection refused' in str(exc_info.value)
    assert exc_info.value.__cause__ is failure
    assert embedding.calls == 1

    # The dispatcher surfaces the same diagnostic instead of switching engines or
    # relaxing the threshold.
    with pytest.raises(ToolSearchError, match='connection refused'):
        await rank_deferred_tools(QUERY, make_candidates(['tool_a']), 5, request=request, user=make_user('u1'))


@pytest.mark.parametrize('bad_threshold', ['high', 1.5, -0.1, float('nan'), float('inf'), True, None])
async def test_invalid_threshold_raises_before_calling_service(fake_config, bad_threshold):
    fake_config.state['threshold'] = bad_threshold
    embedding = Fixed2DEmbedding()
    with pytest.raises(ToolSearchError, match='threshold'):
        await search_tools_with_embeddings(
            QUERY, make_candidates(ALL_NAMES), 5, make_request(embedding), make_user('u1')
        )
    assert embedding.calls == []


async def test_missing_embedding_function_is_diagnostic(fake_config):
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))
    with pytest.raises(ToolSearchError, match='configured embedding model'):
        await search_tools_with_embeddings(QUERY, make_candidates(['tool_a']), 5, request, make_user('u1'))


# ---------------------------------------------------------------------------
# The other two engines keep their behaviour
# ---------------------------------------------------------------------------


async def test_bm25_engine_ranks_keyword_matches_and_drops_zero_overlap(fake_config):
    fake_config.state['engine'] = 'bm25'
    candidates = {
        'jira_create_issue': {
            'description': 'Create a new Jira issue in a project with a summary.',
            'parameters': {'type': 'object', 'properties': {'project': {}, 'summary': {}}},
        },
        'github_list_prs': {
            'description': 'List pull requests in a GitHub repository.',
            'parameters': {'type': 'object', 'properties': {'repo': {}}},
        },
        'weather_current': {
            'description': 'Get the current weather forecast for a city.',
            'parameters': {'type': 'object', 'properties': {'city': {}}},
        },
    }
    result = await rank_deferred_tools('jira create issue', candidates, 5)
    assert result[0] == 'jira_create_issue'
    assert 'weather_current' not in result
    # Exact name shortcut still applies on the BM25 engine.
    assert await rank_deferred_tools('github_list_prs', candidates, 5) == ['github_list_prs']


async def test_decisions_engine_dispatch_is_unchanged(fake_config, monkeypatch):
    fake_config.state['engine'] = 'decisions'
    candidates = make_candidates(['tool_a', 'tool_b'])
    captured = {}

    async def fake_decisions(query, cand, count):
        captured['args'] = (query, cand, count)
        return ['decided_tool']

    monkeypatch.setattr(ts, 'search_tools_with_decisions', fake_decisions)
    result = await rank_deferred_tools(QUERY, candidates, 3)
    assert result == ['decided_tool']
    assert captured['args'] == (QUERY, candidates, 3)


async def test_unknown_engine_raises_diagnostic_error(fake_config):
    fake_config.state['engine'] = 'quantum'
    with pytest.raises(ToolSearchError, match='Unknown tool search engine'):
        await rank_deferred_tools(QUERY, make_candidates(['tool_a']), 5)


# ---------------------------------------------------------------------------
# Model-facing search_tools contract
# ---------------------------------------------------------------------------


def builtin_metadata(candidates):
    return {
        'tools': {name: {'spec': spec} for name, spec in candidates.items()},
        'deferred_tools': list(candidates),
    }


async def test_builtin_search_tools_returns_empty_message_for_low_confidence(fake_config):
    fake_config.state['threshold'] = 0.3
    vectors = {'unrelated_tool': (0.0, 1.0)}
    embedding = Fixed2DEmbedding(vectors)
    candidates = make_candidates(['unrelated_tool'])
    metadata = builtin_metadata(candidates)

    raw = await builtin_search_tools(
        QUERY,
        5,
        __metadata__=metadata,
        __request__=make_request(embedding),
        __user__=USER_DICT,
    )
    payload = json.loads(raw)
    assert payload == {
        'tools': [],
        'message': 'No matching tools found. Try different keywords or the exact tool name.',
    }


async def test_builtin_search_tools_returns_definitions_in_ranked_order(fake_config):
    fake_config.state['threshold'] = 0.6
    embedding = Fixed2DEmbedding(VECTORS)
    candidates = make_candidates(ALL_NAMES)
    metadata = builtin_metadata(candidates)

    raw = await builtin_search_tools(
        QUERY,
        5,
        __metadata__=metadata,
        __request__=make_request(embedding),
        __user__=USER_DICT,
    )
    payload = json.loads(raw)
    assert [tool['name'] for tool in payload['tools']] == [
        'alpha_exact',
        'zeta_tie',
        'beta_score_08',
        'gamma_score_06',
    ]


async def test_builtin_search_tools_returns_error_json_for_bad_threshold(fake_config):
    fake_config.state['threshold'] = 'not-a-number'
    embedding = Fixed2DEmbedding()
    candidates = make_candidates(ALL_NAMES)
    metadata = builtin_metadata(candidates)

    raw = await builtin_search_tools(
        QUERY,
        5,
        __metadata__=metadata,
        __request__=make_request(embedding),
        __user__=USER_DICT,
    )
    payload = json.loads(raw)
    assert 'error' in payload
    assert 'threshold' in payload['error']
    assert embedding.calls == []

"""Tests for distinguishing zero-hit retrieval from unavailable indexes.

Covers ``query_collection`` (vector path) and
``query_collection_with_hybrid_search`` with two authorized collections in
every success/failure combination:

  - both succeed (including a genuine "query matched no documents" case)
  - one fails while the other succeeds (partial outage)
  - both fail (total outage -> RetrievalFailureError, never an empty result)

Plus the empty-query guard and hybrid -> vector fallback behavior.
"""

from __future__ import annotations

import pytest
from open_webui.retrieval.utils import (
    RETRIEVAL_KEY,
    RETRIEVAL_STATUS_EMPTY,
    RETRIEVAL_STATUS_PARTIAL,
    RETRIEVAL_STATUS_SUCCESS,
    RetrievalFailureError,
    query_collection,
    query_collection_with_hybrid_search,
)
from open_webui.retrieval.vector.main import SearchResult

COLLECTION_A = 'kb-collection-alpha'
COLLECTION_B = 'kb-collection-beta'


def _search_result(document: str | None, *, distance: float = 0.9) -> SearchResult | None:
    if document is None:
        return None
    return SearchResult(
        ids=[['chunk-1']],
        documents=[[document]],
        metadatas=[[{'file_id': 'file-1', 'name': 'doc.txt', 'source': 'doc.txt'}]],
        distances=[[distance]],
    )


@pytest.fixture
def rag_config(monkeypatch):
    """Free RAG configuration so no database-backed Config lookup is needed."""
    from open_webui.retrieval import utils as retrieval_utils

    values = {
        'rag.enable_hybrid_search': False,
        'rag.embedding_query_prefix': None,
        'rag.top_k_reranker': 3,
        'rag.relevance_threshold': 0.0,
        'rag.hybrid_bm25_weight': 0.5,
        'rag.enable_hybrid_search_enriched_texts': False,
    }

    async def _get_many(*keys):
        return {key: values[key] for key in keys if key in values}

    monkeypatch.setattr(retrieval_utils.Config, 'get_many', staticmethod(_get_many))
    return values


@pytest.fixture
def embedding_function():
    async def _embed(queries, prefix=None, user=None):
        # One deterministic pseudo-embedding per query; content irrelevant.
        return [[0.1, 0.2, 0.3] for _ in queries]

    return _embed


def _patch_vector_search(monkeypatch, outcomes: dict[str, Exception | str | None]):
    """Patch the blocking vector DB search used by ``query_doc``.

    ``outcomes`` maps collection name to either a document string (success),
    None (index returned no rows — a legitimate zero-hit), or an Exception.
    """
    from open_webui.retrieval import utils as retrieval_utils

    def _fake_get_client():
        class _FakeClient:
            def search(self, collection_name, vectors, limit):
                outcome = outcomes[collection_name]
                if isinstance(outcome, Exception):
                    raise outcome
                return _search_result(outcome)

        return _FakeClient()

    monkeypatch.setattr(retrieval_utils, 'get_vector_db_client', _fake_get_client)


# ---------------------------------------------------------------------------
# Vector path: query_collection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_both_collections_succeed_returns_success_report(monkeypatch, rag_config, embedding_function):
    _patch_vector_search(
        monkeypatch,
        {COLLECTION_A: 'alpha content', COLLECTION_B: 'beta content'},
    )

    result = await query_collection(
        request=None,
        collection_names=[COLLECTION_A, COLLECTION_B],
        queries=['what is alpha?'],
        embedding_function=embedding_function,
        k=5,
    )

    report = result[RETRIEVAL_KEY]
    assert report['status'] == RETRIEVAL_STATUS_SUCCESS
    assert report['total_collections'] == 2
    assert report['failed_collections'] == 0
    assert report['available_collections'] == 2
    assert report['message'] is None
    # Documents from both healthy collections survive merging.
    assert set(result['documents'][0]) == {'alpha content', 'beta content'}


@pytest.mark.asyncio
async def test_zero_hits_is_success_not_failure(monkeypatch, rag_config, embedding_function):
    # A healthy index answering with no rows must read as a successful query
    # that simply matched nothing — not as an unavailable index.
    _patch_vector_search(
        monkeypatch,
        {COLLECTION_A: None, COLLECTION_B: None},
    )

    result = await query_collection(
        request=None,
        collection_names=[COLLECTION_A, COLLECTION_B],
        queries=['unmatched query'],
        embedding_function=embedding_function,
        k=5,
    )

    assert result['documents'] == [[]]
    report = result[RETRIEVAL_KEY]
    assert report['status'] == RETRIEVAL_STATUS_SUCCESS
    assert report['failed_collections'] == 0


@pytest.mark.asyncio
async def test_partial_failure_keeps_successful_results(monkeypatch, rag_config, embedding_function):
    _patch_vector_search(
        monkeypatch,
        {
            COLLECTION_A: 'alpha content',
            COLLECTION_B: RuntimeError('connection refused'),
        },
    )

    result = await query_collection(
        request=None,
        collection_names=[COLLECTION_A, COLLECTION_B],
        queries=['what is alpha?'],
        embedding_function=embedding_function,
        k=5,
    )

    report = result[RETRIEVAL_KEY]
    assert report['status'] == RETRIEVAL_STATUS_PARTIAL
    assert report['total_collections'] == 2
    assert report['failed_collections'] == 1
    assert report['available_collections'] == 1
    # Generic message only — no internal collection identifier leaks.
    assert COLLECTION_A not in (report['message'] or '')
    assert COLLECTION_B not in (report['message'] or '')
    # Successful collection's evidence is preserved.
    assert result['documents'] == [['alpha content']]


@pytest.mark.asyncio
async def test_all_collections_fail_raises_retrieval_failure(monkeypatch, rag_config, embedding_function):
    _patch_vector_search(
        monkeypatch,
        {
            COLLECTION_A: RuntimeError('index offline'),
            COLLECTION_B: RuntimeError('timeout'),
        },
    )

    with pytest.raises(RetrievalFailureError) as exc_info:
        await query_collection(
            request=None,
            collection_names=[COLLECTION_A, COLLECTION_B],
            queries=['anything'],
            embedding_function=embedding_function,
            k=5,
        )

    # Error message must not expose internal collection names.
    message = str(exc_info.value)
    assert COLLECTION_A not in message
    assert COLLECTION_B not in message
    assert 'unavailable' in message.lower()


@pytest.mark.asyncio
async def test_empty_query_returns_empty_status_without_calling_index(monkeypatch, rag_config, embedding_function):
    from open_webui.retrieval import utils as retrieval_utils

    called = {'count': 0}

    def _fake_get_client():
        class _FakeClient:
            def search(self, *args, **kwargs):
                called['count'] += 1
                raise AssertionError('index must not be queried for an empty query')

        return _FakeClient()

    monkeypatch.setattr(retrieval_utils, 'get_vector_db_client', _fake_get_client)

    result = await query_collection(
        request=None,
        collection_names=[COLLECTION_A, COLLECTION_B],
        queries=[None, ''],
        embedding_function=embedding_function,
        k=5,
    )

    assert called['count'] == 0
    assert result['documents'] == [[]]
    assert result[RETRIEVAL_KEY]['status'] == RETRIEVAL_STATUS_EMPTY


# ---------------------------------------------------------------------------
# Hybrid path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hybrid_all_fail_raises_and_vector_fallback_also_guards(
    monkeypatch, rag_config, embedding_function
):
    """Hybrid total outage raises; the vector fallback in query_collection
    must re-detect the outage instead of returning an empty result."""
    from open_webui.retrieval import utils as retrieval_utils

    rag_config['rag.enable_hybrid_search'] = True

    # Native hybrid answers None for every collection (signals failure).
    async def _native_fails(**kwargs):
        return None

    monkeypatch.setattr(retrieval_utils, 'query_doc_with_native_hybrid_search', _native_fails)

    # Legacy hybrid prefetch also fails for every collection.
    class _BrokenAsyncClient:
        supports_hybrid_search = False

        async def get(self, collection_name):
            raise RuntimeError('index unavailable')

    monkeypatch.setattr(retrieval_utils, 'ASYNC_VECTOR_DB_CLIENT', _BrokenAsyncClient())

    with pytest.raises(RetrievalFailureError):
        await query_collection_with_hybrid_search(
            collection_names=[COLLECTION_A, COLLECTION_B],
            queries=['q'],
            embedding_function=embedding_function,
            k=5,
            reranking_function=None,
            k_reranker=3,
            r=0.0,
            hybrid_bm25_weight=0.5,
        )

    # And the public entry point must not swallow that typed failure into a
    # silent vector fallback.
    _patch_vector_search(
        monkeypatch,
        {
            COLLECTION_A: RuntimeError('still offline'),
            COLLECTION_B: RuntimeError('still offline'),
        },
    )

    request = _FakeRequest()
    with pytest.raises(RetrievalFailureError):
        await query_collection(
            request=request,
            collection_names=[COLLECTION_A, COLLECTION_B],
            queries=['q'],
            embedding_function=embedding_function,
            k=5,
        )


class _FakeRequest:
    class _state:
        RERANKING_FUNCTION = None

    app = _state()


@pytest.mark.asyncio
async def test_hybrid_partial_failure_returns_partial_report(monkeypatch, rag_config, embedding_function):
    from open_webui.retrieval import utils as retrieval_utils

    rag_config['rag.enable_hybrid_search'] = True

    async def _native(collection_name, **kwargs):
        if collection_name == COLLECTION_A:
            return {
                'distances': [[0.8]],
                'documents': [['alpha hybrid content']],
                'metadatas': [[{'file_id': 'f-a', 'name': 'a.txt', 'source': 'a.txt'}]],
            }
        return None  # collection B's native query fails

    monkeypatch.setattr(retrieval_utils, 'query_doc_with_native_hybrid_search', _native)

    # Legacy path: B remains unavailable at prefetch; A never reaches it.
    class _AsyncClient:
        supports_hybrid_search = False

        async def get(self, collection_name):
            if collection_name == COLLECTION_B:
                raise RuntimeError('index unavailable')
            raise AssertionError('healthy collection should not need legacy prefetch')

    monkeypatch.setattr(retrieval_utils, 'ASYNC_VECTOR_DB_CLIENT', _AsyncClient())

    result = await query_collection_with_hybrid_search(
        collection_names=[COLLECTION_A, COLLECTION_B],
        queries=['q'],
        embedding_function=embedding_function,
        k=5,
        reranking_function=None,
        k_reranker=3,
        r=0.0,
        hybrid_bm25_weight=0.5,
    )

    report = result[RETRIEVAL_KEY]
    assert report['status'] == RETRIEVAL_STATUS_PARTIAL
    assert report['failed_collections'] == 1
    assert result['documents'] == [['alpha hybrid content']]
    assert COLLECTION_B not in (report['message'] or '')


@pytest.mark.asyncio
async def test_hybrid_empty_query_is_empty_status(monkeypatch, rag_config, embedding_function):
    result = await query_collection_with_hybrid_search(
        collection_names=[COLLECTION_A, COLLECTION_B],
        queries=['', None],
        embedding_function=embedding_function,
        k=5,
        reranking_function=None,
        k_reranker=3,
        r=0.0,
        hybrid_bm25_weight=0.5,
    )
    assert result[RETRIEVAL_KEY]['status'] == RETRIEVAL_STATUS_EMPTY
    assert result['documents'] == [[]]


# ---------------------------------------------------------------------------
# Full-context path and report aggregation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_full_context_helper_reports_failed_collections(monkeypatch):
    from open_webui.retrieval.utils import get_all_items_from_collections
    from open_webui.retrieval.vector.main import GetResult

    def _fake_get_doc(collection_name, user=None):
        if collection_name == COLLECTION_B:
            raise RuntimeError('index unavailable')
        return GetResult(
            ids=[['id-1']],
            documents=[['full context document']],
            metadatas=[[{'file_id': 'f-1', 'name': 'a.txt', 'source': 'a.txt'}]],
        )

    monkeypatch.setattr(
        'open_webui.retrieval.utils.get_doc',
        _fake_get_doc,
    )

    merged, failures = get_all_items_from_collections([COLLECTION_A, COLLECTION_B])

    assert COLLECTION_B in failures
    assert COLLECTION_A not in failures
    assert merged['documents'] == [['full context document']]


@pytest.mark.asyncio
async def test_full_context_helper_empty_collection_is_not_failure(monkeypatch):
    from open_webui.retrieval.utils import get_all_items_from_collections
    from open_webui.retrieval.vector.main import GetResult

    def _fake_get_doc(collection_name, user=None):
        # A reachable but empty collection must read as healthy, not failed.
        return GetResult(ids=[[]], documents=[[]], metadatas=[[]])

    monkeypatch.setattr('open_webui.retrieval.utils.get_doc', _fake_get_doc)

    merged, failures = get_all_items_from_collections([COLLECTION_A])

    assert failures == set()
    assert merged['documents'] == [[]]


def test_merge_retrieval_reports_aggregates_statuses():
    from open_webui.retrieval.utils import merge_retrieval_reports

    merged = merge_retrieval_reports(
        [
            {'status': RETRIEVAL_STATUS_SUCCESS, 'total_collections': 1, 'failed_collections': 0},
            {'status': RETRIEVAL_STATUS_PARTIAL, 'total_collections': 2, 'failed_collections': 1},
        ]
    )

    assert merged['total_collections'] == 3
    assert merged['failed_collections'] == 1
    assert merged['status'] == RETRIEVAL_STATUS_PARTIAL


def test_merge_empty_report_list_is_empty_not_failed():
    from open_webui.retrieval.utils import merge_retrieval_reports

    merged = merge_retrieval_reports([])
    assert merged['status'] == RETRIEVAL_STATUS_EMPTY
    assert merged['total_collections'] == 0

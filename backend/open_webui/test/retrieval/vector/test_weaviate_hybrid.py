"""
Tests for WeaviateClient.hybrid_search (native server-side dense + BM25 hybrid).

The Weaviate server is replaced by a fake that plays back recorded dense and
keyword candidate lists, applies the *real* weaviate filter objects it receives
(so tenant/metadata scoping is only honored if the client actually passes the
filter to the server), fuses the two rankings, and applies the limit — mirroring
what a real server does. The corpus spans two tenants and contains a duplicate
document (same text in both tenants) so ordering, source-id citability and the
number of server round-trips can all be verified.
"""

import logging
import sys
import types
import uuid
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[4]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

# Stub the heavy open_webui dependency chain before importing the backend module.
_env_stub = types.ModuleType('open_webui.env')
_env_stub.RAG_METADATA_MAX_VALUE_CHARS = None
sys.modules.setdefault('open_webui.env', _env_stub)

_misc_stub = types.ModuleType('open_webui.utils.misc')
_misc_stub.sanitize_text_for_db = lambda value: value
sys.modules.setdefault('open_webui.utils.misc', _misc_stub)

_config_stub = types.ModuleType('open_webui.config')
for _name in (
    'WEAVIATE_API_KEY',
    'WEAVIATE_GRPC_HOST',
    'WEAVIATE_GRPC_PORT',
    'WEAVIATE_GRPC_SECURE',
    'WEAVIATE_HTTP_HOST',
    'WEAVIATE_HTTP_PORT',
    'WEAVIATE_HTTP_SECURE',
    'WEAVIATE_SKIP_INIT_CHECKS',
):
    setattr(_config_stub, _name, None)
sys.modules.setdefault('open_webui.config', _config_stub)

from open_webui.retrieval.vector.dbs.weaviate import WeaviateClient  # noqa: E402
from open_webui.retrieval.vector.main import VectorDBBase  # noqa: E402
from weaviate.collections.classes.filters import _FilterAnd, _FilterOr, _FilterValue, _Operator  # noqa: E402

# ---------------------------------------------------------------------------
# Recorded corpus: two tenants, one document text duplicated across tenants.
# ---------------------------------------------------------------------------

DOC_A1 = str(uuid.uuid4())  # tenant-a, text duplicated with B1
DOC_A2 = str(uuid.uuid4())  # tenant-a, unique text
DOC_B1 = str(uuid.uuid4())  # tenant-b, text duplicated with A1
DOC_B2 = str(uuid.uuid4())  # tenant-b, unique text

CORPUS = {
    DOC_A1: {'text': 'shared refund policy', 'tenant_id': 'tenant-a', 'file_id': 'file-1'},
    DOC_A2: {'text': 'alpha warranty terms', 'tenant_id': 'tenant-a', 'file_id': 'file-2'},
    DOC_B1: {'text': 'shared refund policy', 'tenant_id': 'tenant-b', 'file_id': 'file-3'},
    DOC_B2: {'text': 'beta onboarding guide', 'tenant_id': 'tenant-b', 'file_id': 'file-4'},
}

# Recorded candidate rankings for the query "refund policy" (server view,
# before tenant filtering): the dense leg and the keyword (BM25) leg.
DENSE_RANKING = [DOC_A1, DOC_B1, DOC_A2, DOC_B2]
KEYWORD_RANKING = [DOC_B1, DOC_A1]

QUERY_VECTOR = [0.1, 0.2, 0.3]


class _FakeMetadata:
    def __init__(self, score=None, distance=None):
        self.score = score
        self.distance = distance


class _FakeObject:
    def __init__(self, doc_id, score=None, distance=None):
        self.uuid = uuid.UUID(doc_id)
        self.properties = dict(CORPUS[doc_id])
        self.metadata = _FakeMetadata(score=score, distance=distance)


class _FakeResponse:
    def __init__(self, objects):
        self.objects = objects


def _evaluate_filter(filter_obj, properties):
    """Evaluate real weaviate filter objects against a property dict."""
    if filter_obj is None:
        return True
    if isinstance(filter_obj, _FilterAnd):
        return all(_evaluate_filter(f, properties) for f in filter_obj.filters)
    if isinstance(filter_obj, _FilterOr):
        return any(_evaluate_filter(f, properties) for f in filter_obj.filters)
    if isinstance(filter_obj, _FilterValue):
        if filter_obj.operator == _Operator.EQUAL:
            return properties.get(filter_obj.target) == filter_obj.value
        raise AssertionError(f'unsupported operator in fake server: {filter_obj.operator}')
    raise AssertionError(f'unsupported filter node in fake server: {type(filter_obj).__name__}')


class _FakeQuery:
    """Simulates the Weaviate server: filters, fuses and limits server-side."""

    def __init__(self, collection):
        self._collection = collection
        self.hybrid_calls = []
        self.near_vector_calls = []

    def hybrid(self, query, vector, alpha, limit, filters, return_metadata):
        self.hybrid_calls.append(
            {
                'query': query,
                'vector': vector,
                'alpha': alpha,
                'limit': limit,
                'filters': filters,
                'return_metadata': return_metadata,
            }
        )
        if self._collection.hybrid_error is not None:
            raise self._collection.hybrid_error

        # Server-side tenant/metadata scoping: only candidates matching the
        # filter are eligible for either leg.
        eligible = [doc_id for doc_id in CORPUS if _evaluate_filter(filters, CORPUS[doc_id])]

        # Ranked-fusion of the two recorded candidate legs (reciprocal rank,
        # alpha weights vector vs keyword like the real server; a zero-weight
        # leg contributes no candidates at all).
        scores = {}
        if alpha > 0:
            for rank, doc_id in enumerate(DENSE_RANKING, start=1):
                if doc_id in eligible:
                    scores[doc_id] = scores.get(doc_id, 0.0) + alpha / (60 + rank)
        if alpha < 1:
            for rank, doc_id in enumerate(KEYWORD_RANKING, start=1):
                if doc_id in eligible:
                    scores[doc_id] = scores.get(doc_id, 0.0) + (1 - alpha) / (60 + rank)

        ranked = sorted(scores, key=lambda doc_id: scores[doc_id], reverse=True)[:limit]
        return _FakeResponse([_FakeObject(doc_id, score=scores[doc_id]) for doc_id in ranked])

    def near_vector(self, **kwargs):
        self.near_vector_calls.append(kwargs)
        return _FakeResponse([])


class _FakeCollection:
    def __init__(self):
        self.query = _FakeQuery(self)
        self.hybrid_error = None


class _FakeCollections:
    def __init__(self, collection):
        self._collection = collection

    def exists(self, name):
        return True

    def get(self, name):
        return self._collection


class _FakeWeaviateClient:
    def __init__(self, collection):
        self.collections = _FakeCollections(collection)


@pytest.fixture()
def weaviate_client():
    client = WeaviateClient.__new__(WeaviateClient)
    collection = _FakeCollection()
    client.client = _FakeWeaviateClient(collection)
    return client, collection


# ---------------------------------------------------------------------------
# Native capability detection
# ---------------------------------------------------------------------------


def test_hybrid_search_is_a_native_override():
    assert WeaviateClient.hybrid_search is not VectorDBBase.hybrid_search


# ---------------------------------------------------------------------------
# Server-side tenant filtering, ordering, source ids and query counts
# ---------------------------------------------------------------------------


def test_hybrid_search_filters_tenant_server_side_and_preserves_sources(weaviate_client):
    client, collection = weaviate_client

    result = client.hybrid_search(
        collection_name='knowledge-base',
        query='refund policy',
        vectors=[QUERY_VECTOR],
        filter={'tenant_id': 'tenant-a'},
        limit=5,
        hybrid_bm25_weight=0.5,
    )

    # Exactly one server round-trip for one query vector, and the tenant
    # filter plus limit were handed to the server (not applied in-process).
    assert len(collection.query.hybrid_calls) == 1
    call = collection.query.hybrid_calls[0]
    assert call['filters'] is not None
    assert call['limit'] == 5
    assert call['query'] == 'refund policy'
    assert call['vector'] == QUERY_VECTOR
    assert call['alpha'] == 0.5
    assert collection.query.near_vector_calls == []

    # tenant-b documents never come back: the duplicate text (B1) and B2 are
    # excluded even though both rank in the recorded candidate lists.
    ids = result.ids[0]
    assert DOC_B1 not in ids
    assert DOC_B2 not in ids
    assert set(ids) == {DOC_A1, DOC_A2}

    # A1 ranks first (top of both recorded legs), A2 second (dense leg only).
    assert ids == [DOC_A1, DOC_A2]

    # Sources stay citable: ids are the stored uuid strings, documents and
    # metadata line up index-by-index, and tenant metadata survives.
    assert result.documents[0] == ['shared refund policy', 'alpha warranty terms']
    assert [m['tenant_id'] for m in result.metadatas[0]] == ['tenant-a', 'tenant-a']
    assert result.metadatas[0][0]['file_id'] == 'file-1'
    assert all(isinstance(i, str) for i in ids)

    # Scores are normalized to the 0..1 similarity convention, descending.
    distances = result.distances[0]
    assert distances[0] == pytest.approx(1.0)
    assert distances == sorted(distances, reverse=True)
    assert all(0.0 <= d <= 1.0 for d in distances)


def test_hybrid_search_duplicate_texts_keep_distinct_source_ids_per_tenant(weaviate_client):
    client, collection = weaviate_client

    result_b = client.hybrid_search(
        collection_name='knowledge-base',
        query='refund policy',
        vectors=[QUERY_VECTOR],
        filter={'tenant_id': 'tenant-b'},
        limit=5,
        hybrid_bm25_weight=0.5,
    )

    # The duplicate text resolves to tenant-b's own uuid, not tenant-a's.
    assert result_b.ids[0][0] == DOC_B1
    assert result_b.documents[0][0] == 'shared refund policy'
    assert result_b.metadatas[0][0]['file_id'] == 'file-3'
    assert DOC_A1 not in result_b.ids[0]

    # Without a tenant filter both duplicates survive as separate, citable
    # sources (no in-process dedup by text).
    result_all = client.hybrid_search(
        collection_name='knowledge-base',
        query='refund policy',
        vectors=[QUERY_VECTOR],
        limit=5,
        hybrid_bm25_weight=0.5,
    )
    assert DOC_A1 in result_all.ids[0]
    assert DOC_B1 in result_all.ids[0]
    assert result_all.documents[0].count('shared refund policy') == 2


def test_hybrid_search_limit_is_enforced_server_side(weaviate_client):
    client, collection = weaviate_client

    result = client.hybrid_search(
        collection_name='knowledge-base',
        query='refund policy',
        vectors=[QUERY_VECTOR],
        limit=1,
        hybrid_bm25_weight=0.5,
    )

    assert collection.query.hybrid_calls[0]['limit'] == 1
    assert len(result.ids[0]) == 1
    assert result.ids[0] == [DOC_A1]


def test_hybrid_search_one_server_query_per_vector(weaviate_client):
    client, collection = weaviate_client

    result = client.hybrid_search(
        collection_name='knowledge-base',
        query='refund policy',
        vectors=[QUERY_VECTOR, [0.9, 0.8, 0.7]],
        filter={'tenant_id': 'tenant-a'},
        limit=3,
        hybrid_bm25_weight=0.5,
    )

    assert len(collection.query.hybrid_calls) == 2
    assert len(result.ids) == 2
    assert all(ids == [DOC_A1, DOC_A2] for ids in result.ids)


def test_hybrid_search_pure_keyword_uses_alpha_zero_without_vector(weaviate_client):
    client, collection = weaviate_client

    result = client.hybrid_search(
        collection_name='knowledge-base',
        query='refund policy',
        vectors=[],
        filter={'tenant_id': 'tenant-a'},
        limit=5,
        hybrid_bm25_weight=1.0,
    )

    assert len(collection.query.hybrid_calls) == 1
    call = collection.query.hybrid_calls[0]
    assert call['alpha'] == 0.0
    assert call['vector'] is None
    # Keyword leg for tenant-a only: A1.
    assert result.ids[0] == [DOC_A1]


def test_hybrid_search_pure_vector_delegates_to_near_vector(weaviate_client):
    client, collection = weaviate_client

    result = client.hybrid_search(
        collection_name='knowledge-base',
        query='refund policy',
        vectors=[QUERY_VECTOR],
        filter={'tenant_id': 'tenant-a'},
        limit=5,
        hybrid_bm25_weight=0.0,
    )

    # No hybrid call at all: the plain vector path already enforces
    # filter/limit server-side.
    assert collection.query.hybrid_calls == []
    assert len(collection.query.near_vector_calls) == 1
    assert collection.query.near_vector_calls[0]['filters'] is not None
    assert collection.query.near_vector_calls[0]['limit'] == 5
    assert result is not None


# ---------------------------------------------------------------------------
# Explicit fallback when the backend cannot serve native hybrid queries
# ---------------------------------------------------------------------------


def test_hybrid_search_falls_back_explicitly_when_backend_lacks_support(weaviate_client, caplog):
    client, collection = weaviate_client
    collection.hybrid_error = Exception('unknown argument "hybrid": BM25 inverted index not enabled for collection')

    with caplog.at_level(logging.WARNING):
        result = client.hybrid_search(
            collection_name='knowledge-base',
            query='refund policy',
            vectors=[QUERY_VECTOR],
            filter={'tenant_id': 'tenant-a'},
            limit=5,
            hybrid_bm25_weight=0.5,
        )

    # None signals the caller to use the legacy (still tenant-scoped) path.
    assert result is None
    # The failure and the reason are logged, not swallowed.
    assert any('falling back to legacy hybrid search' in r.message for r in caplog.records)
    assert any('BM25 inverted index not enabled' in r.message for r in caplog.records)
    # No silent retry with a widened (unfiltered) scope: exactly one hybrid
    # attempt and no unfiltered near_vector fallback inside this method.
    assert len(collection.query.hybrid_calls) == 1
    assert collection.query.hybrid_calls[0]['filters'] is not None
    assert collection.query.near_vector_calls == []


def test_hybrid_search_missing_collection_falls_back_with_reason(weaviate_client, caplog):
    client, collection = weaviate_client
    client.client.collections = _FakeCollections(collection)
    client.client.collections.exists = lambda name: False

    with caplog.at_level(logging.WARNING):
        result = client.hybrid_search(
            collection_name='missing',
            query='refund policy',
            vectors=[QUERY_VECTOR],
            filter={'tenant_id': 'tenant-a'},
            limit=5,
            hybrid_bm25_weight=0.5,
        )

    assert result is None
    assert any('does not exist' in r.message for r in caplog.records)
    assert collection.query.hybrid_calls == []


def test_hybrid_search_missing_vector_for_weighted_hybrid_falls_back(weaviate_client, caplog):
    client, collection = weaviate_client

    with caplog.at_level(logging.WARNING):
        result = client.hybrid_search(
            collection_name='knowledge-base',
            query='refund policy',
            vectors=[],
            filter={'tenant_id': 'tenant-a'},
            limit=5,
            hybrid_bm25_weight=0.5,
        )

    assert result is None
    assert any('missing query vector' in r.message for r in caplog.records)
    assert collection.query.hybrid_calls == []

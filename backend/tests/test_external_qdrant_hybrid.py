"""Verification for per-collection dense + BM25 sparse hybrid retrieval on external Qdrant.

The task scenario: searching the external Qdrant knowledge base for the error code
``ERR-042``, pure dense recall ranks a semantically similar paragraph that does not
contain the identifier above the chunk that actually documents ``ERR-042``.

The suite pins the two first-stage routes with fixed hits and checks:

1. **Fixed two-route ordering** — dense route returns the semantic neighbour at rank 1
   and the ``ERR-042`` chunk at rank 2; the BM25 sparse route returns the ``ERR-042``
   chunk at rank 1. RRF merge must promote the identifier-bearing chunk to position 1,
   keep every chunk's Qdrant point identity and its citable metadata (source/name/url).
2. **Citations** — merged chunks still carry ``document_id`` (point id), ``source``,
   ``name``, ``url``, ``knowledge_id`` and ``external=True``.
3. **Sparse timeout / missing sparse index** — the sparse branch is bounded by its own
   timeout and failures degrade to the original dense ordering with an explicit reason.
4. **Default path** — without the per-collection opt-in only the dense call is made and
   the returned chunks are the unchanged dense normalization.
5. **Config validation** — the router normalizes/validates the per-collection options.

The Qdrant client and the embedding function are doubles; everything under test
(``_retrieve_qdrant`` and ``retrieve_external_knowledge_for_connection``) is real code.
"""

import logging
import time
from types import SimpleNamespace
from typing import Any

import pytest
from open_webui.models.knowledge import KnowledgeModel
from open_webui.retrieval import external as ext
from open_webui.retrieval.qdrant_hybrid import token_index
from open_webui.routers.knowledge import (
    ExternalKnowledgeSourceForm,
    _get_normalized_external_source,
)
from qdrant_client.http import models as qmodels

COLLECTION = 'error-codes-prod'
SPARSE_FIELD = 'bm25'
DENSE_FIELD = 'dense'
QUERY = 'ERR-042 rate limit error'

CONNECTION = {
    'id': 'conn-qdrant',
    'name': 'External Qdrant',
    'provider': 'qdrant',
    'endpoint': 'http://qdrant.example:6333',
    'auth_config': {'api_key': 'qdrant-api-key'},
    'config': {'timeout': 30},
    'enabled': True,
}
AUTH_CONFIG = {'api_key': 'qdrant-api-key'}


# ---------------------------------------------------------------------------
# Fixtures / doubles
# ---------------------------------------------------------------------------


def make_point(
    point_id: str,
    text: str,
    score: float,
    *,
    source: str,
    name: str,
    url: str | None = None,
    metadata: dict | None = None,
) -> qmodels.ScoredPoint:
    payload_metadata = {'source': source, 'name': name}
    if url is not None:
        payload_metadata['url'] = url
    if metadata:
        payload_metadata.update(metadata)
    return qmodels.ScoredPoint(
        id=point_id,
        version=1,
        score=score,
        payload={'text': text, 'metadata': payload_metadata},
    )


# Fixed route hits for the ERR-042 scenario.
DENSE_SEMANTIC = make_point(
    'chunk-semantic-general',
    'General troubleshooting guide: most API failures come from timeouts, connection '
    'resets or upstream throttling. Check retry backoff and monitor request volume.',
    0.93,
    source='general-runbook',
    name='General API Troubleshooting',
    url='https://kb.example.com/runbooks/general-api',
)
DENSE_ERR_042 = make_point(
    'chunk-err-042',
    'ERR-042: rate limit exceeded. The ERR-042 code is returned when the client exceeds '
    'the requests-per-minute quota of the error-code service.',
    0.81,
    source='error-code-catalog',
    name='ERR-042 Rate Limit Exceeded',
    url='https://kb.example.com/errors/ERR-042',
)
DENSE_OTHER = make_point(
    'chunk-auth-refresh',
    'Authentication tokens expire after one hour; refresh them with the /auth/refresh '
    'endpoint before retrying failed requests.',
    0.72,
    source='auth-docs',
    name='Token Refresh',
    url='https://kb.example.com/auth/refresh',
)

SPARSE_ERR_042 = make_point(
    'chunk-err-042',
    'ERR-042: rate limit exceeded. The ERR-042 code is returned when the client exceeds '
    'the requests-per-minute quota of the error-code service.',
    14.2,
    source='error-code-catalog',
    name='ERR-042 Rate Limit Exceeded',
    url='https://kb.example.com/errors/ERR-042',
)
SPARSE_ERR_REFERENCE = make_point(
    'chunk-err-042-billing-ref',
    'Billing throttle reference: the ERR-042 identifier is also emitted by the billing '
    'layer when per-tenant quotas are hit.',
    6.5,
    source='billing-notes',
    name='ERR-042 Billing Reference',
    url='https://kb.example.com/errors/ERR-042-billing',
)

DENSE_FIXTURE = [DENSE_SEMANTIC, DENSE_ERR_042, DENSE_OTHER]
SPARSE_FIXTURE = [SPARSE_ERR_042, SPARSE_ERR_REFERENCE]

EXPECTED_HYBRID_ORDER = [
    'chunk-err-042',
    'chunk-semantic-general',
    'chunk-err-042-billing-ref',
]
EXPECTED_DENSE_ORDER = ['chunk-semantic-general', 'chunk-err-042', 'chunk-auth-refresh']


def hybrid_config(**overrides: Any) -> dict:
    config = {
        'content_field': 'payload.text',
        'metadata_field': 'payload.metadata',
        'document_id_field': 'id',
        'vector_field': DENSE_FIELD,
        'hybrid_enabled': True,
        'sparse_vector_field': SPARSE_FIELD,
        'fusion': 'rrf',
        'rrf_k': 60,
        'sparse_timeout': 5.0,
    }
    config.update(overrides)
    return config


def make_knowledge(config: dict) -> KnowledgeModel:
    return KnowledgeModel(
        id='kb-err-042',
        user_id='user-1',
        name='External Error Codes KB',
        description='External Qdrant error-code knowledge base',
        meta={
            'source': 'external',
            'external': {
                'connection_id': CONNECTION['id'],
                'provider': 'qdrant',
                'source': {
                    'type': 'collection',
                    'name': COLLECTION,
                    'config': config,
                },
                'auth_mode': 'service_account',
                'capabilities': {'retrieve': True},
            },
        },
        access_grants=[],
        created_at=1700000000,
        updated_at=1700000000,
    )


async def fake_embedding(query: str, prefix: str | None = None) -> list[float]:
    # Fixed dense vector; the fake Qdrant client routes purely on ``using``.
    return [0.01] * 16


class FakeConfig:
    @staticmethod
    async def get(key: str, default: Any = None, **kwargs: Any) -> Any:
        return None


class FakeQdrantClient:
    """Records query_points calls and returns the scripted fixed route hits."""

    scenario: 'QdrantScenario' = None  # type: ignore[assignment]

    def __init__(self, url: str | None = None, api_key: str | None = None, timeout: Any = None, **kwargs: Any):
        self.url = url
        self.api_key = api_key
        self.timeout = timeout

    def query_points(
        self,
        collection_name: str,
        query: Any = None,
        using: str | None = None,
        limit: int | None = None,
        query_filter: Any = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        FakeQdrantClient.scenario.calls.append(
            SimpleNamespace(
                collection_name=collection_name,
                query=query,
                using=using,
                limit=limit,
                query_filter=query_filter,
                client_timeout=self.timeout,
            )
        )
        if using == FakeQdrantClient.scenario.sparse_field:
            if FakeQdrantClient.scenario.sparse_delay:
                # Simulate a branch that outlives its per-route timeout.
                time.sleep(FakeQdrantClient.scenario.sparse_delay)
            if FakeQdrantClient.scenario.sparse_error is not None:
                raise FakeQdrantClient.scenario.sparse_error
            return SimpleNamespace(points=list(FakeQdrantClient.scenario.sparse_points))
        if FakeQdrantClient.scenario.dense_error is not None:
            raise FakeQdrantClient.scenario.dense_error
        return SimpleNamespace(points=list(FakeQdrantClient.scenario.dense_points))


class QdrantScenario:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, **kwargs: Any):
        self.calls: list[SimpleNamespace] = []
        self.dense_points: list[qmodels.ScoredPoint] = list(DENSE_FIXTURE)
        self.sparse_points: list[qmodels.ScoredPoint] = list(SPARSE_FIXTURE)
        self.sparse_field = SPARSE_FIELD
        self.sparse_error: BaseException | None = None
        self.sparse_delay = 0.0
        self.dense_error: BaseException | None = None
        for key, value in kwargs.items():
            setattr(self, key, value)
        FakeQdrantClient.scenario = self
        import qdrant_client

        monkeypatch.setattr(qdrant_client, 'QdrantClient', FakeQdrantClient)
        monkeypatch.setattr(ext, 'Config', FakeConfig)


@pytest.fixture
def qdrant_scenario(monkeypatch: pytest.MonkeyPatch) -> QdrantScenario:
    return QdrantScenario(monkeypatch)


def chunk_ids(chunks: list[dict]) -> list[str]:
    return [chunk['metadata']['document_id'] for chunk in chunks]


# ---------------------------------------------------------------------------
# 1. Default path: dense only, unchanged output
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_default_dense_path_makes_one_call_and_keeps_citations(qdrant_scenario: QdrantScenario):
    knowledge = make_knowledge({'content_field': 'payload.text', 'metadata_field': 'payload.metadata'})

    chunks = await ext._retrieve_qdrant(
        CONNECTION, AUTH_CONFIG, knowledge, QUERY, count=5, embedding_function=fake_embedding
    )

    assert len(qdrant_scenario.calls) == 1
    call = qdrant_scenario.calls[0]
    assert call.collection_name == COLLECTION
    assert call.using is None  # no dense vector field configured -> Qdrant default vector
    assert call.query == [0.01] * 16
    assert call.limit == 5
    assert call.query_filter is None

    assert chunk_ids(chunks) == EXPECTED_DENSE_ORDER
    first = chunks[0]
    assert first['content'] == DENSE_SEMANTIC.payload['text']
    meta = first['metadata']
    # Citable source identity preserved through normalization.
    assert meta['document_id'] == 'chunk-semantic-general'
    assert meta['source'] == 'general-runbook'
    assert meta['name'] == 'General API Troubleshooting'
    assert meta['url'] == 'https://kb.example.com/runbooks/general-api'
    assert meta['knowledge_id'] == 'kb-err-042'
    assert meta['external'] is True
    # The default path does not add hybrid provenance markers.
    assert 'retrieval_mode' not in meta
    assert first['distance'] == pytest.approx(0.93)


@pytest.mark.asyncio
async def test_explicit_hybrid_disabled_stays_dense(qdrant_scenario: QdrantScenario):
    knowledge = make_knowledge(hybrid_config(hybrid_enabled=False))

    chunks = await ext._retrieve_qdrant(
        CONNECTION, AUTH_CONFIG, knowledge, QUERY, count=3, embedding_function=fake_embedding
    )

    assert len(qdrant_scenario.calls) == 1
    assert qdrant_scenario.calls[0].using == DENSE_FIELD
    assert chunk_ids(chunks) == EXPECTED_DENSE_ORDER[:3]
    assert 'retrieval_mode' not in chunks[0]['metadata']


# ---------------------------------------------------------------------------
# 2. Fixed two-route hits: RRF ordering and citation/identity preservation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hybrid_rrf_promotes_err_042_and_preserves_identity_and_citations(
    qdrant_scenario: QdrantScenario, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.DEBUG, logger='open_webui.retrieval.external')
    knowledge = make_knowledge(hybrid_config())

    chunks = await ext._retrieve_qdrant(
        CONNECTION, AUTH_CONFIG, knowledge, QUERY, count=3, embedding_function=fake_embedding
    )

    # Both routes ran once, with the right fields/query shapes.
    assert len(qdrant_scenario.calls) == 2
    dense_call = next(c for c in qdrant_scenario.calls if c.using == DENSE_FIELD)
    sparse_call = next(c for c in qdrant_scenario.calls if c.using == SPARSE_FIELD)
    assert dense_call.query == [0.01] * 16
    assert isinstance(sparse_call.query, qmodels.SparseVector)
    # The sparse query mirrors the Qdrant/bm25 token->mmh3-index convention for the
    # identifier tokens of ERR-042 (tokenizer splits on '-').
    assert token_index('err') in sparse_call.query.indices
    assert token_index('042') in sparse_call.query.indices
    assert len(sparse_call.query.indices) == len(sparse_call.query.values)
    assert all(value == 1.0 for value in sparse_call.query.values)
    assert sparse_call.limit == 3
    # Both routes see the same (currently empty) filter boundary.
    assert dense_call.query_filter is None
    assert sparse_call.query_filter is None

    # The identifier-bearing chunk wins even though dense ranked the semantic neighbour first.
    assert chunk_ids(chunks) == EXPECTED_HYBRID_ORDER
    err_chunk = chunks[0]
    assert err_chunk['metadata']['document_id'] == 'chunk-err-042'
    assert 'ERR-042' in err_chunk['content']
    assert err_chunk['metadata']['url'] == 'https://kb.example.com/errors/ERR-042'
    assert err_chunk['metadata']['source'] == 'error-code-catalog'
    assert err_chunk['metadata']['name'] == 'ERR-042 Rate Limit Exceeded'
    assert err_chunk['metadata']['knowledge_id'] == 'kb-err-042'
    assert err_chunk['metadata']['external'] is True
    # Overlap identity collapsed to one fragment; dense score/normalization retained.
    assert err_chunk['distance'] == pytest.approx(0.81)
    assert err_chunk['metadata']['retrieval_mode'] == 'hybrid_rrf'
    assert err_chunk['metadata']['hybrid_routes'] == 'dense+sparse'
    assert err_chunk['metadata']['hybrid_rrf_score'] > 0

    # The pure-dense rank-1 semantic paragraph is now second and stays citable.
    semantic_chunk = chunks[1]
    assert semantic_chunk['metadata']['document_id'] == 'chunk-semantic-general'
    assert 'ERR-042' not in semantic_chunk['content']
    assert semantic_chunk['metadata']['url'] == 'https://kb.example.com/runbooks/general-api'

    # Sparse-only hit keeps its own identity and citation.
    reference_chunk = chunks[2]
    assert reference_chunk['metadata']['document_id'] == 'chunk-err-042-billing-ref'
    assert reference_chunk['metadata']['url'] == 'https://kb.example.com/errors/ERR-042-billing'
    assert reference_chunk['metadata']['retrieval_mode'] == 'hybrid_rrf'
    assert reference_chunk['metadata']['hybrid_routes'] == 'sparse'

    # No duplicate point identities after fusion/cut.
    assert len(set(chunk_ids(chunks))) == len(chunks)

    # Structured retrieval log records the merge outcome.
    assert any('external_qdrant_hybrid_retrieval' in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_hybrid_via_entrypoint_returns_citation_envelope(qdrant_scenario: QdrantScenario):
    """The full ``retrieve_external_knowledge_for_connection`` envelope used by RAG/citations."""
    knowledge = make_knowledge(hybrid_config())
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(EMBEDDING_FUNCTION=fake_embedding)))

    result = await ext.retrieve_external_knowledge_for_connection(
        request, knowledge, CONNECTION, [QUERY], count=3, user=None
    )

    assert set(result) == {'documents', 'metadatas', 'distances'}
    assert len(result['documents']) == 1
    documents = result['documents'][0]
    metadatas = result['metadatas'][0]
    distances = result['distances'][0]
    assert [meta['document_id'] for meta in metadatas] == EXPECTED_HYBRID_ORDER
    assert 'ERR-042' in documents[0]
    assert metadatas[0]['url'] == 'https://kb.example.com/errors/ERR-042'
    assert metadatas[0]['knowledge_id'] == 'kb-err-042'
    assert len(distances) == len(documents) == len(metadatas) == 3


# ---------------------------------------------------------------------------
# 3. Sparse branch failure policy: timeout + missing sparse index + generic error
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sparse_timeout_falls_back_to_dense_order(
    qdrant_scenario: QdrantScenario, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.WARNING, logger='open_webui.retrieval.external')
    # The sparse worker sleeps longer than the per-route timeout; asyncio.wait_for
    # must abandon the branch and return the dense ranking quickly.
    qdrant_scenario.sparse_delay = 0.3
    knowledge = make_knowledge(hybrid_config(sparse_timeout=0.05))

    started = time.monotonic()
    chunks = await ext._retrieve_qdrant(
        CONNECTION, AUTH_CONFIG, knowledge, QUERY, count=3, embedding_function=fake_embedding
    )
    elapsed = time.monotonic() - started
    assert elapsed < 1.0

    assert chunk_ids(chunks) == EXPECTED_DENSE_ORDER
    for chunk in chunks:
        assert chunk['metadata']['retrieval_mode'] == 'dense'
        assert chunk['metadata']['hybrid_fallback_reason'] == 'timeout'
        assert chunk['metadata']['url']  # citations survive the fallback
    assert any(
        'sparse branch failed' in record.message and 'reason=timeout' in record.message for record in caplog.records
    )
    # Dense route still ran and its call was not affected by the sparse timeout.
    assert sum(1 for call in qdrant_scenario.calls if call.using == DENSE_FIELD) == 1


@pytest.mark.asyncio
async def test_sparse_timeout_exception_uses_explicit_timeout_reason(qdrant_scenario: QdrantScenario):
    qdrant_scenario.sparse_error = TimeoutError('Qdrant request timed out after 0.1s')
    knowledge = make_knowledge(hybrid_config(sparse_timeout=1.0))

    chunks = await ext._retrieve_qdrant(
        CONNECTION, AUTH_CONFIG, knowledge, QUERY, count=3, embedding_function=fake_embedding
    )

    assert chunk_ids(chunks) == EXPECTED_DENSE_ORDER
    assert all(chunk['metadata']['hybrid_fallback_reason'] == 'timeout' for chunk in chunks)


@pytest.mark.asyncio
async def test_missing_sparse_index_falls_back_to_dense(
    qdrant_scenario: QdrantScenario, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.WARNING, logger='open_webui.retrieval.external')
    qdrant_scenario.sparse_error = RuntimeError(
        'UnexpectedResponse: status_code=404, body={"status":"error","error":"Vector with name `bm25` does not exist"}'
    )
    knowledge = make_knowledge(hybrid_config())

    chunks = await ext._retrieve_qdrant(
        CONNECTION, AUTH_CONFIG, knowledge, QUERY, count=3, embedding_function=fake_embedding
    )

    assert chunk_ids(chunks) == EXPECTED_DENSE_ORDER
    assert all(chunk['metadata']['hybrid_fallback_reason'] == 'sparse_index_missing' for chunk in chunks)
    assert any('reason=sparse_index_missing' in record.message for record in caplog.records)
    # The dense citations are intact.
    assert chunks[0]['metadata']['document_id'] == 'chunk-semantic-general'
    assert chunks[0]['metadata']['url'] == 'https://kb.example.com/runbooks/general-api'


@pytest.mark.asyncio
async def test_generic_sparse_failure_falls_back_to_dense(qdrant_scenario: QdrantScenario):
    qdrant_scenario.sparse_error = ConnectionError('connection reset by peer')
    knowledge = make_knowledge(hybrid_config())

    chunks = await ext._retrieve_qdrant(
        CONNECTION, AUTH_CONFIG, knowledge, QUERY, count=3, embedding_function=fake_embedding
    )

    assert chunk_ids(chunks) == EXPECTED_DENSE_ORDER
    assert all(chunk['metadata']['hybrid_fallback_reason'] == 'sparse_route_error' for chunk in chunks)


@pytest.mark.asyncio
async def test_dense_failure_still_raises(qdrant_scenario: QdrantScenario):
    # The dense route is the primary path: its failure keeps the original error behavior.
    qdrant_scenario.dense_error = RuntimeError('qdrant unavailable')
    knowledge = make_knowledge(hybrid_config())

    with pytest.raises(RuntimeError, match='qdrant unavailable'):
        await ext._retrieve_qdrant(
            CONNECTION, AUTH_CONFIG, knowledge, QUERY, count=3, embedding_function=fake_embedding
        )


@pytest.mark.asyncio
async def test_hybrid_config_error_falls_back_to_dense(qdrant_scenario: QdrantScenario):
    # Opt-in without a sparse field is rejected by the router, but a config that reaches
    # the retriever (e.g. written directly) still degrades safely.
    knowledge = make_knowledge({'content_field': 'payload.text', 'hybrid_enabled': True})

    chunks = await ext._retrieve_qdrant(
        CONNECTION, AUTH_CONFIG, knowledge, QUERY, count=3, embedding_function=fake_embedding
    )

    assert len(qdrant_scenario.calls) == 1
    assert qdrant_scenario.calls[0].using is None
    assert chunk_ids(chunks) == EXPECTED_DENSE_ORDER


# ---------------------------------------------------------------------------
# 4. Router per-collection configuration normalization/validation
# ---------------------------------------------------------------------------


def test_router_accepts_and_coerces_hybrid_config():
    form = ExternalKnowledgeSourceForm(
        name=COLLECTION,
        config={
            'content_field': 'payload.text',
            'vector_field': DENSE_FIELD,
            'hybrid_enabled': 'true',
            'sparse_vector_field': f' {SPARSE_FIELD} ',
            'fusion': 'RRF',
            'rrf_k': '60',
            'sparse_timeout': '10.5',
        },
    )
    normalized = _get_normalized_external_source(form, 'qdrant')
    config = normalized.config
    assert config['hybrid_enabled'] is True
    assert config['sparse_vector_field'] == SPARSE_FIELD
    assert config['fusion'] == 'rrf'
    assert config['rrf_k'] == 60
    assert config['sparse_timeout'] == 10.5


def test_router_hybrid_requires_sparse_field():
    form = ExternalKnowledgeSourceForm(
        name=COLLECTION,
        config={'content_field': 'payload.text', 'hybrid_enabled': True},
    )
    with pytest.raises(Exception) as exc_info:
        _get_normalized_external_source(form, 'qdrant')
    assert exc_info.value.status_code == 400
    assert 'Sparse vector field' in exc_info.value.detail


@pytest.mark.parametrize(
    'overrides,detail_fragment',
    [
        ({'fusion': 'weighted'}, 'fusion'),
        ({'rrf_k': 0}, 'RRF k'),
        ({'rrf_k': 'not-an-int'}, 'RRF k'),
        ({'sparse_timeout': 0.01}, 'Sparse timeout'),
        ({'sparse_timeout': 'fast'}, 'Sparse timeout'),
        ({'sparse_vector_field': 'bad field!'}, 'Invalid sparse vector field'),
    ],
)
def test_router_rejects_invalid_hybrid_values(overrides: dict, detail_fragment: str):
    config = {'content_field': 'payload.text', 'hybrid_enabled': True, 'sparse_vector_field': SPARSE_FIELD}
    config.update(overrides)
    form = ExternalKnowledgeSourceForm(name=COLLECTION, config=config)
    with pytest.raises(Exception) as exc_info:
        _get_normalized_external_source(form, 'qdrant')
    assert exc_info.value.status_code == 400
    assert detail_fragment in exc_info.value.detail


def test_router_default_keeps_dense_only_config():
    form = ExternalKnowledgeSourceForm(
        name=COLLECTION, config={'content_field': 'payload.text', 'vector_field': DENSE_FIELD}
    )
    normalized = _get_normalized_external_source(form, 'qdrant')
    assert 'hybrid_enabled' not in normalized.config
    assert 'sparse_vector_field' not in normalized.config


def test_router_strips_hybrid_keys_for_other_providers():
    form = ExternalKnowledgeSourceForm(
        name='milvus-col',
        config={
            'content_field': 'data.text',
            'vector_field': 'vector',
            'hybrid_enabled': True,
            'sparse_vector_field': SPARSE_FIELD,
        },
    )
    normalized = _get_normalized_external_source(form, 'milvus')
    assert 'hybrid_enabled' not in normalized.config
    assert 'sparse_vector_field' not in normalized.config
    assert normalized.config['vector_field'] == 'vector'


# ---------------------------------------------------------------------------
# 5. Pure fusion helpers
# ---------------------------------------------------------------------------


def test_rrf_dedups_by_identity_and_is_order_deterministic():
    from open_webui.retrieval.qdrant_hybrid import RouteHit, reciprocal_rank_fuse

    dense = [
        RouteHit('a', {'id': 'a'}, 0, 0.9, 'dense'),
        RouteHit('b', {'id': 'b'}, 1, 0.8, 'dense'),
    ]
    sparse = [
        RouteHit('b', {'id': 'b'}, 0, 10.0, 'sparse'),
        RouteHit('c', {'id': 'c'}, 1, 4.0, 'sparse'),
    ]
    fused = reciprocal_rank_fuse([dense, sparse], rrf_k=60)
    assert [entry.identity for entry in fused] == ['b', 'a', 'c']
    assert fused[0].routes == ['dense', 'sparse']
    # The overlapping identity keeps the dense chunk object (first route).
    assert fused[0].chunk == {'id': 'b'}


def test_bm25_sparse_vector_is_deterministic_and_valid():
    from open_webui.retrieval.qdrant_hybrid import bm25_query_sparse_vector

    indices_a, values_a = bm25_query_sparse_vector('ERR-042 error')
    indices_b, values_b = bm25_query_sparse_vector('err 042 ERROR')
    assert indices_a == indices_b  # case/punctuation normalization
    assert values_a == [1.0] * len(indices_a)
    assert token_index('err') in indices_a
    assert token_index('042') in indices_a

"""Acceptance tests for external-knowledge multi-query reranking (uid506).

The scenario reproduces the task's acceptance recipe with TWO FIXED QUERIES and
a RECORDED score table standing in for the admin-configured external reranker:

* the external source returns different candidate sets per query in vector
  rank order (the old code truncated by the first query's order);
* the recorded reranker scores every candidate through the REAL
  ``RerankCompressor`` chain (the same chain built-in collections use);
* candidates from both queries are fused, deduplicated on the best score and
  truncated by the total ``count``, while every source citation survives;
* reranker timeout / ``None`` scores trigger the explicit rank-order fallback
  and never produce a false zero hit;
* no candidates / total source failure get explicit statuses;
* a deployment without a reranker keeps the original rank order, and an
  explicit per-connection opt-out does the same even with a reranker present;
* the integrated ``get_sources_from_items`` path applies the knowledge-level
  permission gate before any external retrieval and threads the chat
  pipeline's rerank callable into the external chain.

The provider layer and the rerank HTTP service are faked/in-process; no network
and no model weights are required.
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from open_webui.models.knowledge import KnowledgeForm, KnowledgeModel, Knowledges
from open_webui.models.users import UserModel, Users
from open_webui.retrieval import external as ext
from open_webui.retrieval.models.external import ExternalReranker
from open_webui.retrieval.utils import get_reranking_function, get_sources_from_items

# Importing the builtin tool surface registers the complete SQLAlchemy model
# graph (channels/messages/...) so Base.metadata.create_all resolves every FK.
from open_webui.tools import builtin  # noqa: F401,E402

# ---------------------------------------------------------------------------
# Fixed acceptance inputs: two fixed queries + recorded scores
# ---------------------------------------------------------------------------

Q1 = 'fixed query one: external rerank timeout fallback policy'
Q2 = 'fixed query two: external source citation preservation'

DOC_SPECS: dict[str, dict[str, Any]] = {
    'ALPHA': {
        'text': 'alpha chunk describing citation metadata and source references',
        'name': 'alpha-report',
        'source': 'alpha-report.pdf',
        'url': 'https://ext.example.test/alpha',
        'document_id': 'doc-alpha',
        'page': 1,
        'vector_distance': 0.91,
    },
    'BETA': {
        'text': 'beta chunk describing rerank timeout and fallback strategy',
        'name': 'beta-spec',
        'source': 'beta-spec.md',
        'url': 'https://ext.example.test/beta',
        'document_id': 'doc-beta',
        'page': 2,
        'vector_distance': 0.88,
    },
    'GAMMA': {
        'text': 'gamma chunk describing cross-query deduplication',
        'name': 'gamma-wiki',
        'source': 'gamma-wiki',
        'url': 'https://ext.example.test/gamma',
        'document_id': 'doc-gamma',
        'page': 3,
        'vector_distance': 0.70,
    },
    'DELTA': {
        'text': 'delta chunk describing permission filtering before retrieval',
        'name': 'delta-paper',
        'source': 'delta-doc.pdf',
        'url': 'https://ext.example.test/delta',
        'document_id': 'doc-delta',
        'page': 4,
        'vector_distance': 0.95,
    },
    'EPSILON': {
        'text': 'epsilon chunk describing total-count truncation',
        'name': 'epsilon-notes',
        'source': 'epsilon-notes',
        'url': 'https://ext.example.test/epsilon',
        'document_id': 'doc-epsilon',
        'page': 5,
        'vector_distance': 0.60,
    },
}

# Vector/rank order each fixed query's source returns (the buggy truncation
# follows Q1's rank order first). ALPHA is returned by both queries.
VECTOR_LAYOUT: dict[str, list[str]] = {
    Q1: ['ALPHA', 'BETA', 'GAMMA'],
    Q2: ['DELTA', 'ALPHA', 'EPSILON'],
}

# Recorded reranker scores keyed by (fixed query, document id). These are the
# "录制分数" the final ordering is accepted against.
RECORDED_SCORES: dict[tuple[str, str], float] = {
    (Q1, 'ALPHA'): 0.12,
    (Q1, 'BETA'): 0.97,
    (Q1, 'GAMMA'): 0.55,
    (Q2, 'DELTA'): 0.30,
    (Q2, 'ALPHA'): 0.99,
    (Q2, 'EPSILON'): 0.72,
}

# Fused global order after per-query rerank + max-score dedup + score sort.
EXPECTED_RERANK_ORDER = ['ALPHA', 'BETA', 'EPSILON', 'GAMMA', 'DELTA']
EXPECTED_TOP3 = ['ALPHA', 'BETA', 'EPSILON']
EXPECTED_TOP3_SCORES = [0.99, 0.97, 0.72]

# Legacy rank-interleave + content dedup order, truncated to count=3:
# rank0: Q1 ALPHA, Q2 DELTA; rank1: Q1 BETA, Q2 ALPHA dup; ...
EXPECTED_LEGACY_TOP3 = ['ALPHA', 'DELTA', 'BETA']

KB_ID = 'kb-uid506-acceptance'
CONNECTION_ID = 'conn-uid506-acceptance'
ALICE_ID = 'alice-uid506'
BOB_ID = 'bob-uid506'


def make_chunk(doc_id: str, rank: int) -> dict:
    spec = DOC_SPECS[doc_id]
    return {
        'content': f'[{doc_id}] {spec["text"]}',
        'metadata': {
            'name': spec['name'],
            'source': spec['source'],
            'url': spec['url'],
            'document_id': spec['document_id'],
            'page': spec['page'],
            'knowledge_id': KB_ID,
            'knowledge_name': 'External KB uid506',
            'external': True,
            'vector_rank': rank,
        },
        'distance': spec['vector_distance'],
    }


def marker_ids(result: dict) -> list[str]:
    return [content.split(']', 1)[0].lstrip('[') for content in result['documents'][0]]


class RecordedReranker:
    """Sync reranker fake returning the recorded score table.

    Matches the ``app.state.RERANKING_FUNCTION`` contract used by
    ``RerankCompressor``: ``(query, documents) -> list[float]`` aligned with the
    documents, or ``None`` when the service fails (like ``ExternalReranker``).
    """

    def __init__(self, scores: dict[tuple[str, str], float] | None = None, fail_mode: str | None = None):
        self.scores = scores if scores is not None else RECORDED_SCORES
        self.fail_mode = fail_mode  # None | 'raise' | 'none'
        self.calls: list[dict[str, Any]] = []

    def __call__(self, query: str, documents: list[Any], user: Any = None) -> list[float] | None:
        doc_ids = []
        for document in documents:
            content = document.page_content if hasattr(document, 'page_content') else document.get('content')
            doc_ids.append(content.split(']', 1)[0].lstrip('['))
        self.calls.append({'query': query, 'doc_ids': doc_ids, 'user': user})

        if self.fail_mode == 'raise':
            raise TimeoutError('simulated rerank service timeout')
        if self.fail_mode == 'none':
            return None
        return [self.scores[(query, doc_id)] for doc_id in doc_ids]


def make_provider(layout: dict[str, list[str]] | None = None, *, fail_all: bool = False):
    """Monkeypatch target standing in for the qdrant external retriever."""
    layout = layout if layout is not None else VECTOR_LAYOUT
    calls: list[dict[str, Any]] = []

    async def fake_retrieve(connection, auth_config, knowledge, query, count, embedding_function):
        calls.append({'query': query, 'count': count, 'connection_id': connection.get('id')})
        if fail_all:
            raise RuntimeError('simulated external source outage')
        return [make_chunk(doc_id, rank) for rank, doc_id in enumerate(layout.get(query, []))]

    fake_retrieve.calls = calls
    return fake_retrieve


def make_knowledge(*, meta_overrides: dict | None = None) -> KnowledgeModel:
    external_meta = {
        'connection_id': CONNECTION_ID,
        'source': {'type': 'collection', 'name': 'collection-uid506', 'config': {}},
        'provider': 'qdrant',
        'auth_mode': 'service_account',
        'capabilities': {'retrieve': True},
    }
    if meta_overrides:
        external_meta.update(meta_overrides)
    return KnowledgeModel(
        id=KB_ID,
        user_id=ALICE_ID,
        name='External KB uid506',
        description='Recorded-score acceptance KB',
        meta={'source': 'external', 'read_only': True, 'external': external_meta},
        created_at=1_765_000_000,
        updated_at=1_765_000_000,
    )


CONNECTION = {
    'id': CONNECTION_ID,
    'name': 'Qdrant acceptance connection',
    'provider': 'qdrant',
    'endpoint': 'http://qdrant-uid506.example:6333',
    'enabled': True,
    'config': {'timeout': 5},
    'auth_config': {},
}


def make_request(reranker: Any = ..., *, with_embedding: bool = False) -> SimpleNamespace:
    state = SimpleNamespace()
    if reranker is not ...:
        state.RERANKING_FUNCTION = reranker
    if with_embedding:
        state.EMBEDDING_FUNCTION = lambda *args, **kwargs: None
    return SimpleNamespace(app=SimpleNamespace(state=state))


async def dummy_embedding_function(queries, prefix=None, user=None):
    return [[0.0] * 4 for _ in (queries if isinstance(queries, list) else [queries])]


@pytest_asyncio.fixture
async def db():
    """Fresh SQLite schema for the integrated permission test."""
    from open_webui.internal.db import Base, async_engine

    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(lambda sync_conn: Base.metadata.create_all(sync_conn, checkfirst=True))
    await Users.insert_new_user(id=ALICE_ID, name='Alice', email='alice-uid506@example.test', role='admin')
    await Users.insert_new_user(id=BOB_ID, name='Bob', email='bob-uid506@example.test', role='user')
    yield
    await async_engine.dispose()


# ---------------------------------------------------------------------------
# Core acceptance: two fixed queries + recorded scores
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_two_fixed_queries_recorded_scores_define_final_order(monkeypatch):
    monkeypatch.setattr(ext, '_retrieve_qdrant', make_provider())
    recorded = RecordedReranker()
    user = SimpleNamespace(id=ALICE_ID)
    request = make_request(recorded)  # admin-configured app-wide reranker

    result = await ext.retrieve_external_knowledge_for_connection(
        request,
        make_knowledge(),
        CONNECTION,
        [Q1, Q2],
        count=3,
        user=user,
        k_reranker=50,
        relevance_threshold=0.0,
    )

    info = result['rerank']
    assert info['status'] == ext.RERANK_STATUS_RERANKED
    assert info['enabled'] is True
    assert info['queries'] == 2
    assert info['candidate_count'] == 6
    assert info['returned_count'] == 3

    # The final order is the recorded-score fusion, NOT Q1's vector order.
    assert marker_ids(result) == EXPECTED_TOP3
    assert result['distances'][0] == pytest.approx(EXPECTED_TOP3_SCORES)
    assert marker_ids(result) != EXPECTED_LEGACY_TOP3

    # Both fixed queries were scored through the chain with their own candidates.
    assert [call['query'] for call in recorded.calls] == [Q1, Q2]
    assert recorded.calls[0]['doc_ids'] == ['ALPHA', 'BETA', 'GAMMA']
    assert recorded.calls[1]['doc_ids'] == ['DELTA', 'ALPHA', 'EPSILON']
    # The app-state wrapper forwards the request user (user-info headers etc.).
    assert recorded.calls[0]['user'] is user

    # Source references survive reranking and truncation.
    metadatas = result['metadatas'][0]
    assert len(metadatas) == 3
    by_id = {meta['document_id']: meta for meta in metadatas}
    alpha = by_id['doc-alpha']
    assert alpha['source'] == 'alpha-report.pdf'
    assert alpha['url'] == 'https://ext.example.test/alpha'
    assert alpha['knowledge_id'] == KB_ID
    assert alpha['knowledge_name'] == 'External KB uid506'
    assert alpha['external'] is True
    assert alpha['page'] == 1
    for meta in metadatas:
        assert meta['source'] and meta['url'] and meta['document_id']


@pytest.mark.asyncio
async def test_full_fused_order_contains_all_five_unique_documents(monkeypatch):
    monkeypatch.setattr(ext, '_retrieve_qdrant', make_provider())
    result = await ext.retrieve_external_knowledge_for_connection(
        make_request(RecordedReranker()),
        make_knowledge(),
        CONNECTION,
        [Q1, Q2],
        count=10,  # total count larger than the pool: nothing truncated
        k_reranker=50,
        relevance_threshold=0.0,
    )
    assert marker_ids(result) == EXPECTED_RERANK_ORDER
    assert result['rerank']['returned_count'] == 5  # ALPHA duplicate collapsed


# ---------------------------------------------------------------------------
# Disabled reranking -> original order
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_reranker_keeps_original_rank_order(monkeypatch):
    provider = make_provider()
    monkeypatch.setattr(ext, '_retrieve_qdrant', provider)
    request = make_request()  # state has no RERANKING_FUNCTION attribute

    result = await ext.retrieve_external_knowledge_for_connection(
        request,
        make_knowledge(),
        CONNECTION,
        [Q1, Q2],
        count=3,
    )

    assert result['rerank']['status'] == ext.RERANK_STATUS_DISABLED
    assert result['rerank']['enabled'] is False
    assert marker_ids(result) == EXPECTED_LEGACY_TOP3
    # Provider distances/order untouched by any scoring stage.
    assert result['distances'][0] == [0.91, 0.95, 0.88]
    assert all('score' not in meta for meta in result['metadatas'][0])
    assert [call['query'] for call in provider.calls] == [Q1, Q2]


@pytest.mark.asyncio
async def test_connection_rerank_false_optout_keeps_legacy_order(monkeypatch):
    provider = make_provider()
    monkeypatch.setattr(ext, '_retrieve_qdrant', provider)
    recorded = RecordedReranker()
    connection = {**CONNECTION, 'config': {'timeout': 5, 'rerank': False}}

    result = await ext.retrieve_external_knowledge_for_connection(
        make_request(recorded),  # app-wide reranker exists...
        make_knowledge(),
        connection,
        [Q1, Q2],
        count=3,
        k_reranker=50,
        relevance_threshold=0.0,
    )

    assert result['rerank']['status'] == ext.RERANK_STATUS_DISABLED
    assert marker_ids(result) == EXPECTED_LEGACY_TOP3
    assert recorded.calls == []  # the opt-out never enters the rerank chain


# ---------------------------------------------------------------------------
# Rerank failures / timeouts -> explicit fallback, never false zero hits
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('fail_mode', 'expected_reason'),
    [
        ('raise', ext.RERANK_REASON_TIMEOUT),  # reranker raises/timeout
        ('none', ext.RERANK_REASON_NO_SCORES),  # ExternalReranker swallows error -> None
    ],
)
async def test_rerank_failure_falls_back_to_rank_order(monkeypatch, fail_mode, expected_reason):
    monkeypatch.setattr(ext, '_retrieve_qdrant', make_provider())
    recorded = RecordedReranker(fail_mode=fail_mode)

    result = await ext.retrieve_external_knowledge_for_connection(
        make_request(recorded),
        make_knowledge(),
        CONNECTION,
        [Q1, Q2],
        count=3,
        reranking_function=recorded,
        k_reranker=50,
        relevance_threshold=0.0,
    )

    assert result['rerank']['status'] == ext.RERANK_STATUS_FALLBACK
    assert result['rerank']['reason'] == expected_reason
    # Candidates are returned in the deterministic pre-rerank order: not empty,
    # not an exception, not an empty "zero hits" payload.
    assert marker_ids(result) == EXPECTED_LEGACY_TOP3
    assert len(result['documents'][0]) == 3
    assert all(meta.get('external') for meta in result['metadatas'][0])


class _SlowRerankHandler(BaseHTTPRequestHandler):
    """Accepts the request then delays past the client timeout."""

    def do_POST(self):  # noqa: N802 - stdlib handler naming
        length = int(self.headers.get('Content-Length', 0))
        self.rfile.read(length)
        time.sleep(3)
        body = b'{"results":[]}'
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence test server logging
        pass


@pytest.mark.asyncio
async def test_real_external_reranker_http_timeout_falls_back(monkeypatch):
    """End-to-end timeout through the real ExternalReranker + chain wrapper."""
    monkeypatch.setattr(ext, '_retrieve_qdrant', make_provider())

    server = ThreadingHTTPServer(('127.0.0.1', 0), _SlowRerankHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        reranker = get_reranking_function(
            'external',
            'recorded-rerank-model',
            ExternalReranker(
                api_key='test-key',
                url=f'http://127.0.0.1:{port}/v1/rerank',
                model='recorded-rerank-model',
                timeout=0.5,
            ),
        )
        request = make_request(reranker)

        result = await ext.retrieve_external_knowledge_for_connection(
            request,
            make_knowledge(),
            CONNECTION,
            [Q1, Q2],
            count=3,
            k_reranker=50,
            relevance_threshold=0.0,
        )

        assert result['rerank']['status'] == ext.RERANK_STATUS_FALLBACK
        assert result['rerank']['reason'] in {ext.RERANK_REASON_NO_SCORES, ext.RERANK_REASON_ERROR}
        assert marker_ids(result) == EXPECTED_LEGACY_TOP3
        assert len(result['documents'][0]) == 3
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


# ---------------------------------------------------------------------------
# No candidates / source failure -> explicit status
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_candidates_returns_explicit_empty_status(monkeypatch):
    empty_layout = {Q1: [], Q2: []}
    provider = make_provider(empty_layout)
    monkeypatch.setattr(ext, '_retrieve_qdrant', provider)
    recorded = RecordedReranker()

    result = await ext.retrieve_external_knowledge_for_connection(
        make_request(recorded),
        make_knowledge(),
        CONNECTION,
        [Q1, Q2],
        count=3,
        reranking_function=recorded,
        k_reranker=50,
        relevance_threshold=0.0,
    )

    assert result['rerank']['status'] == ext.RERANK_STATUS_NO_CANDIDATES
    assert result['rerank']['candidate_count'] == 0
    assert result['documents'] == [[]]
    assert result['metadatas'] == [[]]
    assert result['distances'] == [[]]
    assert recorded.calls == []  # nothing to rerank


@pytest.mark.asyncio
async def test_all_source_queries_fail_returns_retrieval_failed(monkeypatch):
    monkeypatch.setattr(ext, '_retrieve_qdrant', make_provider(fail_all=True))
    recorded = RecordedReranker()

    result = await ext.retrieve_external_knowledge_for_connection(
        make_request(recorded),
        make_knowledge(),
        CONNECTION,
        [Q1, Q2],
        count=3,
        reranking_function=recorded,
        k_reranker=50,
        relevance_threshold=0.0,
    )

    assert result['rerank']['status'] == ext.RERANK_STATUS_RETRIEVAL_FAILED
    assert result['rerank']['reason'] == 'RuntimeError'
    assert result['documents'] == [[]]
    assert recorded.calls == []


# ---------------------------------------------------------------------------
# Integrated pipeline: permission gate + get_sources_from_items plumbing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_sources_from_items_permission_gate_and_rerank(db, monkeypatch):
    knowledge = await Knowledges.insert_new_knowledge(
        ALICE_ID, KnowledgeForm(name='External KB uid506', description='Integrated acceptance KB')
    )
    assert knowledge is not None
    await Knowledges.update_knowledge_meta_by_id(knowledge.id, make_knowledge().meta)

    async def fake_get_connection(connection_id: str):
        assert connection_id == CONNECTION_ID
        return CONNECTION

    provider = make_provider()
    monkeypatch.setattr(ext, '_get_external_connection', fake_get_connection)
    monkeypatch.setattr(ext, '_retrieve_qdrant', provider)

    recorded = RecordedReranker()
    request = make_request(with_embedding=True)
    item = {'type': 'collection', 'id': knowledge.id}

    alice = UserModel(
        id=ALICE_ID,
        email='alice-uid506@example.test',
        name='Alice',
        role='admin',
        created_at=1_765_000_000,
        updated_at=1_765_000_000,
        last_active_at=1_765_000_000,
    )
    sources = await get_sources_from_items(
        request=request,
        items=[item],
        queries=[Q1, Q2],
        embedding_function=dummy_embedding_function,
        k=3,
        reranking_function=recorded,
        k_reranker=50,
        r=0.0,
        hybrid_bm25_weight=0.5,
        hybrid_search=False,
        full_context=False,
        user=alice,
    )

    assert len(sources) == 1
    source = sources[0]
    assert marker_ids({'documents': [source['document']]}) == EXPECTED_TOP3
    assert source['distances'] == pytest.approx(EXPECTED_TOP3_SCORES)
    assert source['source']['id'] == knowledge.id
    assert len(source['metadata']) == 3
    assert all(meta.get('external') and meta.get('source') for meta in source['metadata'])
    assert [call['query'] for call in recorded.calls] == [Q1, Q2]

    # Bob is an unrelated regular user with no owner/grant/folder access: the
    # knowledge permission gate must block retrieval entirely.
    provider_bob = make_provider()
    monkeypatch.setattr(ext, '_retrieve_qdrant', provider_bob)
    bob = UserModel(
        id=BOB_ID,
        email='bob-uid506@example.test',
        name='Bob',
        role='user',
        created_at=1_765_000_000,
        updated_at=1_765_000_000,
        last_active_at=1_765_000_000,
    )
    sources_bob = await get_sources_from_items(
        request=request,
        items=[{'type': 'collection', 'id': knowledge.id}],
        queries=[Q1, Q2],
        embedding_function=dummy_embedding_function,
        k=3,
        reranking_function=RecordedReranker(),
        k_reranker=50,
        r=0.0,
        hybrid_bm25_weight=0.5,
        hybrid_search=False,
        full_context=False,
        user=bob,
    )
    assert sources_bob == []
    assert provider_bob.calls == []

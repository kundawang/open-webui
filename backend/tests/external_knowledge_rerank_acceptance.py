#!/usr/bin/env python3
"""Standalone acceptance recipe for uid506 — external knowledge rerank chain.

Reproduces the task's acceptance with TWO FIXED QUERIES and RECORDED SCORES
against the real ``retrieve_external_knowledge_for_connection`` pipeline and
the real ``RerankCompressor`` chain (the provider and the rerank HTTP service
are faked in-process; no network or model weights).

Checks cover:

  1. multi-query candidates from the external source are fused through the
     shared rerank chain and ordered by the recorded scores, then truncated by
     the total count (the old first-query vector order is no longer decisive);
  2. source citations (source/url/document_id/knowledge) survive;
  3. reranking disabled (no reranker / explicit connection opt-out) keeps the
     original rank-interleave order;
  4. reranker timeout / raised error / ``None`` scores fall back to the
     deterministic rank order with candidates intact — never a false zero hit;
  5. no candidates and total source failure return explicit statuses;
  6. a real ``ExternalReranker`` HTTP timeout degrades to the fallback;
  7. the integrated ``get_sources_from_items`` path enforces the knowledge
     permission gate (Bob is blocked, Alice admin gets the reranked order).

Usage: python -I tests/external_knowledge_rerank_acceptance.py [backend_dir]
Exit code 0 only if every check passes.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_BACKEND_DIR = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
if not (_BACKEND_DIR / 'open_webui').is_dir():
    _BACKEND_DIR = Path('/home/lk/feedback-tblukifqeVmDOfPb/uid506/backend')
sys.path.insert(0, str(_BACKEND_DIR))

_WORK = Path(tempfile.mkdtemp(prefix='uid506-external-rerank-accept-'))
os.environ.setdefault('WEBUI_SECRET_KEY', 'uid506-external-rerank-accept-secret')
os.environ.setdefault('ENABLE_DB_MIGRATIONS', 'false')
os.environ.setdefault('DATA_DIR', str(_WORK / 'data'))
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_WORK / "acceptance.db"}')
os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
os.environ['no_proxy'] = '127.0.0.1,localhost,::1'
Path(os.environ['DATA_DIR']).mkdir(parents=True, exist_ok=True)

from open_webui.models.knowledge import KnowledgeForm, KnowledgeModel, Knowledges  # noqa: E402
from open_webui.models.users import UserModel, Users  # noqa: E402
from open_webui.retrieval import external as ext  # noqa: E402
from open_webui.retrieval.models.external import ExternalReranker  # noqa: E402
from open_webui.retrieval.utils import get_reranking_function, get_sources_from_items  # noqa: E402
from open_webui.tools import builtin  # noqa: E402,F401  # registers the full model table graph

# ---------------------------------------------------------------------------
# Fixed acceptance inputs
# ---------------------------------------------------------------------------

Q1 = 'fixed query one: external rerank timeout fallback policy'
Q2 = 'fixed query two: external source citation preservation'

DOC_SPECS: dict[str, dict[str, Any]] = {
    'ALPHA': {
        'source': 'alpha-report.pdf',
        'url': 'https://ext.example.test/alpha',
        'document_id': 'doc-alpha',
        'page': 1,
        'dv': 0.91,
    },
    'BETA': {
        'source': 'beta-spec.md',
        'url': 'https://ext.example.test/beta',
        'document_id': 'doc-beta',
        'page': 2,
        'dv': 0.88,
    },
    'GAMMA': {
        'source': 'gamma-wiki',
        'url': 'https://ext.example.test/gamma',
        'document_id': 'doc-gamma',
        'page': 3,
        'dv': 0.70,
    },
    'DELTA': {
        'source': 'delta-doc.pdf',
        'url': 'https://ext.example.test/delta',
        'document_id': 'doc-delta',
        'page': 4,
        'dv': 0.95,
    },
    'EPSILON': {
        'source': 'epsilon-notes',
        'url': 'https://ext.example.test/epsilon',
        'document_id': 'doc-epsilon',
        'page': 5,
        'dv': 0.60,
    },
}
VECTOR_LAYOUT = {Q1: ['ALPHA', 'BETA', 'GAMMA'], Q2: ['DELTA', 'ALPHA', 'EPSILON']}
RECORDED_SCORES = {
    (Q1, 'ALPHA'): 0.12,
    (Q1, 'BETA'): 0.97,
    (Q1, 'GAMMA'): 0.55,
    (Q2, 'DELTA'): 0.30,
    (Q2, 'ALPHA'): 0.99,
    (Q2, 'EPSILON'): 0.72,
}
EXPECTED_TOP3 = ['ALPHA', 'BETA', 'EPSILON']
EXPECTED_TOP3_SCORES = [0.99, 0.97, 0.72]
EXPECTED_LEGACY_TOP3 = ['ALPHA', 'DELTA', 'BETA']

KB_ID = 'kb-uid506-acceptance'
CONNECTION_ID = 'conn-uid506-acceptance'
ALICE_ID, BOB_ID = 'alice-uid506', 'bob-uid506'

checks: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = '') -> None:
    checks.append((name, bool(ok), detail))
    print(f'[{"PASS" if ok else "FAIL"}] {name}' + (f' -- {detail}' if detail else ''))


def marker_ids(result: dict) -> list[str]:
    return [content.split(']', 1)[0].lstrip('[') for content in result['documents'][0]]


def make_chunk(doc_id: str, rank: int) -> dict:
    spec = DOC_SPECS[doc_id]
    return {
        'content': f'[{doc_id}] chunk for {spec["source"]}',
        'metadata': {
            'name': spec['source'],
            'source': spec['source'],
            'url': spec['url'],
            'document_id': spec['document_id'],
            'page': spec['page'],
            'knowledge_id': KB_ID,
            'knowledge_name': 'External KB uid506',
            'external': True,
            'vector_rank': rank,
        },
        'distance': spec['dv'],
    }


class RecordedReranker:
    def __init__(self, fail_mode: str | None = None):
        self.fail_mode = fail_mode
        self.calls: list[dict[str, Any]] = []

    def __call__(self, query: str, documents: list[Any], user: Any = None) -> list[float] | None:
        doc_ids = [
            (d.page_content if hasattr(d, 'page_content') else d.get('content')).split(']', 1)[0].lstrip('[')
            for d in documents
        ]
        self.calls.append({'query': query, 'doc_ids': doc_ids})
        if self.fail_mode == 'raise':
            raise TimeoutError('simulated rerank service timeout')
        if self.fail_mode == 'none':
            return None
        return [RECORDED_SCORES[(query, doc_id)] for doc_id in doc_ids]


def make_provider(layout: dict[str, list[str]] | None = None, *, fail_all: bool = False):
    layout = layout if layout is not None else VECTOR_LAYOUT
    calls: list[str] = []

    async def fake_retrieve(connection, auth_config, knowledge, query, count, embedding_function):
        calls.append(query)
        if fail_all:
            raise RuntimeError('simulated external source outage')
        return [make_chunk(doc_id, rank) for rank, doc_id in enumerate(layout.get(query, []))]

    fake_retrieve.calls = calls
    return fake_retrieve


def make_knowledge() -> KnowledgeModel:
    return KnowledgeModel(
        id=KB_ID,
        user_id=ALICE_ID,
        name='External KB uid506',
        description='Acceptance KB',
        meta={
            'source': 'external',
            'read_only': True,
            'external': {
                'connection_id': CONNECTION_ID,
                'source': {'type': 'collection', 'name': 'collection-uid506', 'config': {}},
                'provider': 'qdrant',
                'auth_mode': 'service_account',
                'capabilities': {'retrieve': True},
            },
        },
        created_at=1_765_000_000,
        updated_at=1_765_000_000,
    )


CONNECTION = {
    'id': CONNECTION_ID,
    'name': 'Qdrant acceptance',
    'provider': 'qdrant',
    'endpoint': 'http://qdrant-uid506.example:6333',
    'enabled': True,
    'config': {'timeout': 5},
    'auth_config': {},
}


def make_request(reranker: Any = ...) -> SimpleNamespace:
    state = SimpleNamespace()
    if reranker is not ...:
        state.RERANKING_FUNCTION = reranker
    state.EMBEDDING_FUNCTION = lambda *a, **k: None
    return SimpleNamespace(app=SimpleNamespace(state=state))


async def dummy_embedding(queries, prefix=None, user=None):
    return [[0.0] * 4 for _ in (queries if isinstance(queries, list) else [queries])]


class SlowRerankHandler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers.get('Content-Length', 0))
        self.rfile.read(length)
        time.sleep(3)
        body = b'{"results":[]}'
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


async def run_checks() -> None:
    original_qdrant = ext._retrieve_qdrant
    original_connection = ext._get_external_connection
    try:
        # --- Scenario 1: recorded-score rerank ordering + citations ----------
        provider = make_provider()
        ext._retrieve_qdrant = provider
        recorded = RecordedReranker()
        result = await ext.retrieve_external_knowledge_for_connection(
            make_request(recorded),
            make_knowledge(),
            CONNECTION,
            [Q1, Q2],
            3,
            user=SimpleNamespace(id=ALICE_ID),
            reranking_function=recorded,
            k_reranker=50,
            relevance_threshold=0.0,
        )
        info = result['rerank']
        check('recorded rerank status is reranked', info['status'] == 'reranked', str(info['status']))
        check('both fixed queries contributed 6 candidates', info['candidate_count'] == 6, str(info['candidate_count']))
        check('total-count truncation returns 3', info['returned_count'] == 3 and len(result['documents'][0]) == 3)
        order = marker_ids(result)
        check('final order follows recorded scores [ALPHA,BETA,EPSILON]', order == EXPECTED_TOP3, str(order))
        check('final order differs from first-query vector truncation', order != EXPECTED_LEGACY_TOP3, str(order))
        check(
            'rerank distances are the recorded fused scores',
            result['distances'][0] == [0.99, 0.97, 0.72],
            str(result['distances'][0]),
        )
        check(
            'reranker scored exactly the two fixed queries',
            [c['query'] for c in recorded.calls] == [Q1, Q2],
            str([c['query'] for c in recorded.calls]),
        )
        check('Q1 candidates entered chain in vector order', recorded.calls[0]['doc_ids'] == ['ALPHA', 'BETA', 'GAMMA'])
        check(
            'Q2 candidates entered chain (with duplicate ALPHA)',
            recorded.calls[1]['doc_ids'] == ['DELTA', 'ALPHA', 'EPSILON'],
        )
        metas = result['metadatas'][0]
        alpha = next(m for m in metas if m['document_id'] == 'doc-alpha')
        check(
            'source reference preserved (source/url/document_id)',
            alpha['source'] == 'alpha-report.pdf'
            and alpha['url'] == 'https://ext.example.test/alpha'
            and alpha['document_id'] == 'doc-alpha',
            str(alpha),
        )
        check(
            'knowledge provenance preserved',
            alpha['knowledge_id'] == KB_ID and alpha['external'] is True and alpha['page'] == 1,
        )
        check(
            'every returned chunk carries a source reference',
            all(m.get('source') and m.get('url') and m.get('document_id') for m in metas),
        )

        # --- Scenario 2: rerank disabled -> original order ------------------
        ext._retrieve_qdrant = make_provider()
        disabled = await ext.retrieve_external_knowledge_for_connection(
            make_request(), make_knowledge(), CONNECTION, [Q1, Q2], 3
        )
        check('no reranker -> status disabled', disabled['rerank']['status'] == 'disabled')
        check(
            'no reranker -> legacy rank order preserved',
            marker_ids(disabled) == EXPECTED_LEGACY_TOP3,
            str(marker_ids(disabled)),
        )
        check(
            'no reranker -> provider distances untouched',
            disabled['distances'][0] == [0.91, 0.95, 0.88],
            str(disabled['distances'][0]),
        )
        check('no reranker -> no score metadata injected', all('score' not in m for m in disabled['metadatas'][0]))

        ext._retrieve_qdrant = make_provider()
        optout_recorder = RecordedReranker()
        optout_conn = {**CONNECTION, 'config': {'timeout': 5, 'rerank': False}}
        optout = await ext.retrieve_external_knowledge_for_connection(
            make_request(optout_recorder),
            make_knowledge(),
            optout_conn,
            [Q1, Q2],
            3,
            k_reranker=50,
            relevance_threshold=0.0,
        )
        check(
            'connection rerank=false opt-out keeps legacy order',
            optout['rerank']['status'] == 'disabled' and marker_ids(optout) == EXPECTED_LEGACY_TOP3,
        )
        check('opt-out never calls the reranker', optout_recorder.calls == [])

        # --- Scenario 3: rerank failure / timeout -> explicit fallback --------
        for mode, reason in [('raise', ext.RERANK_REASON_TIMEOUT), ('none', ext.RERANK_REASON_NO_SCORES)]:
            ext._retrieve_qdrant = make_provider()
            failing = RecordedReranker(fail_mode=mode)
            fallback = await ext.retrieve_external_knowledge_for_connection(
                make_request(failing),
                make_knowledge(),
                CONNECTION,
                [Q1, Q2],
                3,
                reranking_function=failing,
                k_reranker=50,
                relevance_threshold=0.0,
            )
            check(
                f'{mode}: fallback status with explicit reason',
                fallback['rerank']['status'] == 'fallback' and fallback['rerank']['reason'] == reason,
                str(fallback['rerank']),
            )
            check(
                f'{mode}: failure is not a zero hit (legacy order, 3 chunks)',
                marker_ids(fallback) == EXPECTED_LEGACY_TOP3 and len(fallback['documents'][0]) == 3,
                str(marker_ids(fallback)),
            )
            check(
                f'{mode}: citations survive fallback',
                all(m.get('external') and m.get('source') for m in fallback['metadatas'][0]),
            )

        # --- Scenario 4: no candidates / source failure -----------------------
        ext._retrieve_qdrant = make_provider({Q1: [], Q2: []})
        empty_rec = RecordedReranker()
        empty = await ext.retrieve_external_knowledge_for_connection(
            make_request(empty_rec),
            make_knowledge(),
            CONNECTION,
            [Q1, Q2],
            3,
            reranking_function=empty_rec,
            k_reranker=50,
            relevance_threshold=0.0,
        )
        check(
            'no candidates -> explicit no_candidates empty payload',
            empty['rerank']['status'] == 'no_candidates' and empty['documents'] == [[]] and empty['distances'] == [[]],
            str(empty['rerank']),
        )
        check('no candidates -> reranker not invoked', empty_rec.calls == [])

        ext._retrieve_qdrant = make_provider(fail_all=True)
        failed_source = await ext.retrieve_external_knowledge_for_connection(
            make_request(RecordedReranker()),
            make_knowledge(),
            CONNECTION,
            [Q1, Q2],
            3,
            reranking_function=RecordedReranker(),
            k_reranker=50,
            relevance_threshold=0.0,
        )
        check(
            'all source queries fail -> retrieval_failed (not a silent zero hit)',
            failed_source['rerank']['status'] == 'retrieval_failed'
            and failed_source['rerank']['reason'] == 'RuntimeError'
            and failed_source['documents'] == [[]],
            str(failed_source['rerank']),
        )

        # --- Scenario 5: real ExternalReranker HTTP timeout ------------------
        ext._retrieve_qdrant = make_provider()
        server = ThreadingHTTPServer(('127.0.0.1', 0), SlowRerankHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            http_reranker = get_reranking_function(
                'external',
                'recorded-model',
                ExternalReranker(
                    api_key='k', url=f'http://127.0.0.1:{port}/v1/rerank', model='recorded-model', timeout=0.5
                ),
            )
            http_result = await ext.retrieve_external_knowledge_for_connection(
                make_request(http_reranker),
                make_knowledge(),
                CONNECTION,
                [Q1, Q2],
                3,
                k_reranker=50,
                relevance_threshold=0.0,
            )
            check(
                'real reranker HTTP timeout -> fallback strategy',
                http_result['rerank']['status'] == 'fallback'
                and http_result['rerank']['reason'] in {ext.RERANK_REASON_NO_SCORES, ext.RERANK_REASON_ERROR},
                str(http_result['rerank']),
            )
            check(
                'HTTP timeout still returns rank-ordered candidates',
                marker_ids(http_result) == EXPECTED_LEGACY_TOP3 and len(http_result['documents'][0]) == 3,
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        # --- Scenario 6: integrated permission gate via get_sources_from_items
        from open_webui.internal.db import Base, async_engine

        async with async_engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
            await conn.run_sync(lambda sync_conn: Base.metadata.create_all(sync_conn, checkfirst=True))
        await Users.insert_new_user(id=ALICE_ID, name='Alice', email='alice-uid506@example.test', role='admin')
        await Users.insert_new_user(id=BOB_ID, name='Bob', email='bob-uid506@example.test', role='user')
        knowledge = await Knowledges.insert_new_knowledge(
            ALICE_ID, KnowledgeForm(name='External KB uid506', description='Integrated acceptance')
        )
        check('integration knowledge row created', knowledge is not None)
        await Knowledges.update_knowledge_meta_by_id(knowledge.id, make_knowledge().meta)

        async def fake_get_connection(connection_id: str):
            return CONNECTION

        ext._get_external_connection = fake_get_connection
        integrated_provider = make_provider()
        ext._retrieve_qdrant = integrated_provider
        integrated_recorder = RecordedReranker()
        request = make_request()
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
            items=[{'type': 'collection', 'id': knowledge.id}],
            queries=[Q1, Q2],
            embedding_function=dummy_embedding,
            k=3,
            reranking_function=integrated_recorder,
            k_reranker=50,
            r=0.0,
            hybrid_bm25_weight=0.5,
            hybrid_search=False,
            full_context=False,
            user=alice,
        )
        check('Alice admin: one source assembled', len(sources) == 1, f'sources={len(sources)}')
        if sources:
            check(
                'Alice admin: integrated final order is the recorded rerank order',
                marker_ids({'documents': [sources[0]['document']]}) == EXPECTED_TOP3,
                str(marker_ids({'documents': [sources[0]['document']]})),
            )
            check('Alice admin: source item reference retained', sources[0]['source']['id'] == knowledge.id)
            check(
                'Alice admin: citations in integrated metadata',
                all(m.get('external') and m.get('source') for m in sources[0]['metadata']),
            )
        check(
            'Alice admin: both fixed queries reached the rerank chain',
            [c['query'] for c in integrated_recorder.calls] == [Q1, Q2],
        )

        bob_provider = make_provider()
        ext._retrieve_qdrant = bob_provider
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
            embedding_function=dummy_embedding,
            k=3,
            reranking_function=RecordedReranker(),
            k_reranker=50,
            r=0.0,
            hybrid_bm25_weight=0.5,
            hybrid_search=False,
            full_context=False,
            user=bob,
        )
        check('Bob (unauthorized) gets no sources', sources_bob == [], f'sources={len(sources_bob)}')
        check('Bob (unauthorized): external provider never called', bob_provider.calls == [])

        await async_engine.dispose()
    finally:
        ext._retrieve_qdrant = original_qdrant
        ext._get_external_connection = original_connection


def main() -> int:
    asyncio.run(run_checks())
    passed = sum(1 for _, ok, _ in checks if ok)
    failed = sum(1 for _, ok, _ in checks if not ok)
    print(
        f'\nACCEPTANCE {"OK" if failed == 0 else "FAILED"}: {passed}/{len(checks)} checks passed'
        + (f', {failed} failed' if failed else '')
    )
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())

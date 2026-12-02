"""Tests for the /retrieval/query/collection API distinction.

Verifies the HTTP contract:
  - total index failure -> 503 with a generic, name-free message;
  - partial failure     -> 200 carrying a ``retrieval`` status block;
  - zero hits           -> 200 with empty documents and a success block.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from open_webui.retrieval.utils import RETRIEVAL_KEY, RetrievalFailureError
from open_webui.routers import retrieval as retrieval_router

COLLECTION_A = 'kb-collection-alpha'
COLLECTION_B = 'kb-collection-beta'
GENERIC_MESSAGE = 'Knowledge base retrieval failed: all selected knowledge sources are currently unavailable.'


class _FakeRequest:
    class _state:
        EMBEDDING_FUNCTION = None
        RERANKING_FUNCTION = None

    app = _state()


def _form():
    return retrieval_router.QueryCollectionsForm(
        collection_names=[COLLECTION_A, COLLECTION_B],
        query='what is in the knowledge base?',
        k=5,
    )


def _user():
    from open_webui.models.users import UserModel

    now = 1_700_000_000
    return UserModel(
        id='user-1',
        name='Test User',
        email='tester@example.com',
        username='tester',
        role='admin',  # admin bypasses collection access checks
        profile_image_url='/static/favicon.png',
        created_at=now,
        updated_at=now,
        last_active_at=now,
    )


@pytest.fixture
def api_config(monkeypatch):
    async def _get_many(*keys, **kwargs):
        return {
            'rag.enable_hybrid_search': False,
            'rag.top_k': 5,
            'rag.embedding_query_prefix': None,
        }

    monkeypatch.setattr(retrieval_router.Config, 'get_many', staticmethod(_get_many))


@pytest.mark.asyncio
async def test_api_total_failure_returns_503_without_collection_names(monkeypatch, api_config):
    async def _failing_query_collection(*args, **kwargs):
        raise RetrievalFailureError(GENERIC_MESSAGE)

    monkeypatch.setattr(retrieval_router, 'query_collection', _failing_query_collection)

    with pytest.raises(HTTPException) as exc_info:
        await retrieval_router.query_collection_handler(_FakeRequest(), _form(), _user())

    assert exc_info.value.status_code == 503
    detail = exc_info.value.detail
    assert detail['message'] == GENERIC_MESSAGE
    assert detail['retrieval']['status'] == 'failed'
    assert detail['retrieval']['failed_collections'] == 2
    # Internal identifiers must never appear in the error payload.
    assert COLLECTION_A not in str(detail)
    assert COLLECTION_B not in str(detail)


@pytest.mark.asyncio
async def test_api_partial_failure_returns_200_with_report(monkeypatch, api_config):
    payload = {
        'distances': [[0.9]],
        'documents': [['surviving evidence']],
        'metadatas': [[{'file_id': 'f-1', 'name': 'a.txt', 'source': 'a.txt'}]],
        RETRIEVAL_KEY: {
            'status': 'partial',
            'total_collections': 2,
            'failed_collections': 1,
            'available_collections': 1,
            'message': (
                'Some knowledge sources were unavailable while retrieving information. '
                'The answer is based only on the sources that could be searched.'
            ),
        },
    }

    async def _partial_query_collection(*args, **kwargs):
        return payload

    monkeypatch.setattr(retrieval_router, 'query_collection', _partial_query_collection)

    response = await retrieval_router.query_collection_handler(_FakeRequest(), _form(), _user())

    assert response[RETRIEVAL_KEY]['status'] == 'partial'
    assert response['documents'] == [['surviving evidence']]
    assert COLLECTION_B not in str(response[RETRIEVAL_KEY])


@pytest.mark.asyncio
async def test_api_zero_hits_is_200_success_not_failure(monkeypatch, api_config):
    payload = {
        'distances': [[]],
        'documents': [[]],
        'metadatas': [[]],
        RETRIEVAL_KEY: {
            'status': 'success',
            'total_collections': 2,
            'failed_collections': 0,
            'available_collections': 2,
            'message': None,
        },
    }

    async def _empty_query_collection(*args, **kwargs):
        return payload

    monkeypatch.setattr(retrieval_router, 'query_collection', _empty_query_collection)

    response = await retrieval_router.query_collection_handler(_FakeRequest(), _form(), _user())

    assert response['documents'] == [[]]
    assert response[RETRIEVAL_KEY]['status'] == 'success'

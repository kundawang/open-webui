"""Chat-flow tests for retrieval-failure handling.

These tests verify that the distinction between "zero hits" and "all indexes
unavailable" is enforced at the chat boundary with a *simulated model call*:

  - total failure  -> the model function is never invoked, a 503 is raised and
                      a ``retrieval_failed`` status event reaches the user;
  - partial failure -> successful sources are kept, a warning event is emitted
                      and the model would still be called with real evidence;
  - success/empty  -> no guard triggers, the model receives the message.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from open_webui.retrieval.utils import (
    RETRIEVAL_STATUS_EMPTY,
    RETRIEVAL_STATUS_FAILED,
    RETRIEVAL_STATUS_PARTIAL,
    RETRIEVAL_STATUS_SUCCESS,
    RetrievalFailureError,
)
from open_webui.utils.middleware import (
    chat_completion_files_handler,
    enforce_retrieval_failure_guard,
)


class _RecordingEmitter:
    def __init__(self):
        self.events = []

    async def __call__(self, event):
        self.events.append(event)

    @property
    def actions(self):
        return [event['data'].get('action') for event in self.events]


class _FakeState:
    def __init__(self, embedding_function=None, reranking_function=None):
        self.EMBEDDING_FUNCTION = embedding_function
        self.RERANKING_FUNCTION = reranking_function


class _FakeApp:
    def __init__(self, state):
        self.state = state


class _FakeRequest:
    def __init__(self, state):
        self.app = _FakeApp(state)


def _user():
    from open_webui.models.users import UserModel

    now = 1_700_000_000
    return UserModel(
        id='user-1',
        name='Test User',
        email='tester@example.com',
        username='tester',
        role='user',
        profile_image_url='/static/favicon.png',
        created_at=now,
        updated_at=now,
        last_active_at=now,
    )


def _body(files):
    return {
        'model': 'test-model',
        'messages': [{'role': 'user', 'content': 'answer from the knowledge base'}],
        'metadata': {'files': files},
    }


def _knowledge_item(collection_id):
    return {'type': 'collection', 'id': collection_id, 'name': collection_id}


# ---------------------------------------------------------------------------
# Guard unit tests — the mechanism that blocks the model call
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_guard_raises_503_and_emits_failure_event():
    emitter = _RecordingEmitter()
    report = {
        'status': RETRIEVAL_STATUS_FAILED,
        'message': 'Knowledge base retrieval failed: all selected knowledge sources are currently unavailable.',
        'total_collections': 2,
        'failed_collections': 2,
        'available_collections': 0,
    }

    with pytest.raises(HTTPException) as exc_info:
        await enforce_retrieval_failure_guard(report, emitter)

    assert exc_info.value.status_code == 503
    assert 'retrieval_failed' in emitter.actions
    # The emitted event must not leak internal collection names.
    description = emitter.events[0]['data']['description']
    assert 'kb-' not in description


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'report',
    [
        None,
        {'status': RETRIEVAL_STATUS_SUCCESS},
        {'status': RETRIEVAL_STATUS_PARTIAL},
        {'status': RETRIEVAL_STATUS_EMPTY},
    ],
)
async def test_guard_allows_non_failed_reports(report):
    emitter = _RecordingEmitter()
    # Must return without raising so model generation can proceed.
    await enforce_retrieval_failure_guard(report, emitter)
    assert emitter.events == []


# ---------------------------------------------------------------------------
# Simulated end-to-end model invocation
# ---------------------------------------------------------------------------


async def _simulated_chat_run(monkeypatch, files, retrieval_outcome):
    """Drive chat_completion_files_handler + the guard against a mock model.

    ``retrieval_outcome`` is either a RetrievalFailureError or the
    (sources, report) tuple that get_sources_from_items would return.
    Returns a dict describing whether the model was called and what the
    guard did.
    """
    from open_webui.utils import middleware as middleware_mod

    model_calls = {'count': 0, 'payload': None}

    async def _mock_model_call(form_data):
        model_calls['count'] += 1
        model_calls['payload'] = form_data
        return {'id': 'chatcmpl-1', 'choices': [{'message': {'content': 'generated answer'}}]}

    async def _fake_get_sources_from_items(**kwargs):
        if isinstance(retrieval_outcome, BaseException):
            raise retrieval_outcome
        return retrieval_outcome

    monkeypatch.setattr(middleware_mod, 'get_sources_from_items', _fake_get_sources_from_items)

    async def _fake_config_get_many(*keys, **kwargs):
        return {key: None for key in keys}

    monkeypatch.setattr(middleware_mod.Config, 'get_many', staticmethod(_fake_config_get_many))

    async def _fake_generate_queries(*args, **kwargs):
        return {'choices': [{'message': {'content': '{"queries": ["test query"]}'}}]}

    monkeypatch.setattr(middleware_mod, 'generate_queries', _fake_generate_queries)

    async def _embedding(query, prefix, user=None):
        return [[0.1, 0.2, 0.3] for _ in query]

    request = _FakeRequest(_FakeState(embedding_function=_embedding))
    body = _body(files)
    emitter = _RecordingEmitter()
    extra_params = {'__event_emitter__': emitter}

    form_data, flags = await chat_completion_files_handler(request, body, extra_params, _user())
    report = flags.get('retrieval_report')
    sources = flags.get('sources')

    guard_error = None
    try:
        await enforce_retrieval_failure_guard(report, emitter)
        # Guard passed -> simulate the downstream model invocation.
        await _mock_model_call(form_data)
    except HTTPException as e:
        guard_error = e

    return {
        'model_calls': model_calls,
        'sources': sources,
        'report': report,
        'guard_error': guard_error,
        'events': emitter.events,
        'actions': emitter.actions,
    }


@pytest.mark.asyncio
async def test_total_failure_blocks_model_invocation(monkeypatch):
    files = [_knowledge_item('kb-alpha'), _knowledge_item('kb-beta')]
    outcome = RetrievalFailureError(
        'Knowledge base retrieval failed: all selected knowledge sources are currently unavailable.'
    )

    result = await _simulated_chat_run(monkeypatch, files, outcome)

    # The model must never be called when every index is unavailable.
    assert result['model_calls']['count'] == 0
    assert result['guard_error'] is not None
    assert result['guard_error'].status_code == 503
    assert result['sources'] == []
    assert 'retrieval_failed' in result['actions']
    # No collection identifier reaches the user-facing event.
    for event in result['events']:
        assert 'kb-alpha' not in str(event)
        assert 'kb-beta' not in str(event)


@pytest.mark.asyncio
async def test_partial_failure_keeps_sources_and_allows_model(monkeypatch):
    files = [_knowledge_item('kb-alpha'), _knowledge_item('kb-beta')]
    sources = [
        {
            'source': {'id': 'kb-alpha', 'name': 'Alpha KB', 'type': 'collection'},
            'document': ['evidence from the healthy collection'],
            'metadata': [{'file_id': 'f-1', 'name': 'a.txt', 'source': 'a.txt'}],
            'distances': [0.91],
        }
    ]
    report = {
        'status': RETRIEVAL_STATUS_PARTIAL,
        'message': (
            'Some knowledge sources were unavailable while retrieving information. '
            'The answer is based only on the sources that could be searched.'
        ),
        'total_collections': 2,
        'failed_collections': 1,
        'available_collections': 1,
    }

    result = await _simulated_chat_run(monkeypatch, files, (sources, report))

    # Evidence from the healthy collection is preserved and the model runs.
    assert result['model_calls']['count'] == 1
    assert result['guard_error'] is None
    assert len(result['sources']) == 1
    assert result['sources'][0]['document'] == ['evidence from the healthy collection']
    assert 'retrieval_partial' in result['actions']
    # The partial warning must not name the failed collection.
    partial_event = next(event for event in result['events'] if event['data'].get('action') == 'retrieval_partial')
    assert 'kb-beta' not in str(partial_event)
    assert partial_event['data']['failed_count'] == 1
    assert partial_event['data']['total_count'] == 2


@pytest.mark.asyncio
async def test_zero_hits_runs_model_without_failure_event(monkeypatch):
    files = [_knowledge_item('kb-alpha')]
    # A successful query that simply matched no documents.
    report = {
        'status': RETRIEVAL_STATUS_SUCCESS,
        'message': None,
        'total_collections': 1,
        'failed_collections': 0,
        'available_collections': 1,
    }

    result = await _simulated_chat_run(monkeypatch, files, ([], report))

    assert result['model_calls']['count'] == 1
    assert result['guard_error'] is None
    assert 'retrieval_failed' not in result['actions']
    assert 'retrieval_partial' not in result['actions']

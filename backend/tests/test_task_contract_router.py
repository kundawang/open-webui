"""Router-level orchestration for the optional task output contract.

These tests exercise ``generate_task_completion_with_contract`` with a fake
completion dispatcher: they verify that capable connections receive an
explicit JSON schema, that a provider rejecting ``response_format`` triggers
exactly one retry without the schema (the text path), and that non-capable
connections never send the contract. The real upstream/network and database
are not involved.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from starlette.responses import JSONResponse

try:
    from open_webui.routers import tasks as tasks_router
except ImportError as exc:  # pragma: no cover - full backend deps required
    pytest.skip(f'open_webui router dependencies unavailable: {exc}', allow_module_level=True)

FIXTURE_DIR = Path(__file__).resolve().parents[2] / 'test' / 'fixtures' / 'task_contract'


class FakeRequest:
    """Minimal request stand-in; the helper only forwards it."""


def _error_response(fixture_body: dict) -> JSONResponse:
    return JSONResponse(status_code=400, content=fixture_body)


def test_task_config_exposes_contract_toggle():
    assert tasks_router.TASK_CONFIG_KEYS['ENABLE_TASK_STRUCTURED_OUTPUT'] == 'task.structured_output.enable'
    field = tasks_router.TaskConfigForm.model_fields['ENABLE_TASK_STRUCTURED_OUTPUT']
    assert field.default is True


def test_capable_connection_sends_schema_and_retries_without_it(monkeypatch, tmp_path):
    error_body = json.loads((FIXTURE_DIR / 'title_unsupported_provider_400.json').read_text(encoding='utf-8'))
    calls: list[dict] = []

    async def fake_generate_chat_completion(request, form_data, user):
        calls.append(form_data)
        if len(calls) == 1:
            return _error_response(error_body)
        return {'choices': [{'message': {'content': json.dumps({'title': 'Recovered Title'})}}]}

    monkeypatch.setattr(tasks_router, 'generate_chat_completion', fake_generate_chat_completion)

    models = {'task-model': {'id': 'task-model', 'owned_by': 'ollama', 'connection_type': 'local'}}
    result = asyncio.run(
        tasks_router.generate_task_completion_with_contract(
            FakeRequest(),
            {'model': 'task-model', 'messages': [{'role': 'user', 'content': 'hi'}], 'stream': False},
            user=object(),
            task='title',
            task_model_id='task-model',
            models=models,
            contract_enabled=True,
        )
    )

    assert len(calls) == 2  # schema attempt + one text-path retry
    first_format = calls[0].get('response_format')
    assert first_format is not None
    assert first_format['type'] == 'json_schema'
    assert first_format['json_schema']['name'] == 'open_webui_title_generation'
    assert 'response_format' not in calls[1]
    assert result['choices'][0]['message']['content'] == json.dumps({'title': 'Recovered Title'})


def test_successful_schema_response_is_not_retried(monkeypatch):
    calls: list[dict] = []

    async def fake_generate_chat_completion(request, form_data, user):
        calls.append(form_data)
        return {'choices': [{'message': {'content': '{"follow_ups": ["Next step?"]}'}}]}

    monkeypatch.setattr(tasks_router, 'generate_chat_completion', fake_generate_chat_completion)

    models = {'task-model': {'id': 'task-model', 'owned_by': 'ollama'}}
    result = asyncio.run(
        tasks_router.generate_task_completion_with_contract(
            FakeRequest(),
            {'model': 'task-model', 'messages': [], 'stream': False},
            user=object(),
            task='follow_ups',
            task_model_id='task-model',
            models=models,
            contract_enabled=True,
        )
    )

    assert len(calls) == 1
    assert calls[0]['response_format']['json_schema']['schema']['properties']['follow_ups']
    assert result['choices'][0]['message']['content']


def test_unsupported_connection_skips_schema_and_uses_text_path(monkeypatch):
    calls: list[dict] = []

    async def fake_generate_chat_completion(request, form_data, user):
        calls.append(form_data)
        return {'choices': [{'message': {'content': '{"title": "Plain Text Path"}'}}]}

    monkeypatch.setattr(tasks_router, 'generate_chat_completion', fake_generate_chat_completion)

    # Unknown external OpenAI-compatible connection with no capability signal.
    models = {'task-model': {'id': 'task-model', 'owned_by': 'openai', 'connection_type': 'external'}}
    result = asyncio.run(
        tasks_router.generate_task_completion_with_contract(
            FakeRequest(),
            {'model': 'task-model', 'messages': [], 'stream': False},
            user=object(),
            task='title',
            task_model_id='task-model',
            models=models,
            contract_enabled=True,
        )
    )

    assert len(calls) == 1
    assert 'response_format' not in calls[0]
    assert result['choices'][0]['message']['content'] == '{"title": "Plain Text Path"}'


def test_disabled_toggle_never_attaches_schema(monkeypatch):
    calls: list[dict] = []

    async def fake_generate_chat_completion(request, form_data, user):
        calls.append(form_data)
        return {'choices': [{'message': {'content': '{}'}}]}

    monkeypatch.setattr(tasks_router, 'generate_chat_completion', fake_generate_chat_completion)

    models = {'task-model': {'owned_by': 'ollama'}}
    asyncio.run(
        tasks_router.generate_task_completion_with_contract(
            FakeRequest(),
            {'model': 'task-model', 'messages': []},
            user=object(),
            task='title',
            task_model_id='task-model',
            models=models,
            contract_enabled=False,
        )
    )
    assert calls and 'response_format' not in calls[0]


def test_generic_400_from_schema_request_also_retries_text_path(monkeypatch):
    """A provider that rejects the schema with wording outside the marker list
    (e.g. an older Ollama rejecting an object ``format``) still gets one
    schema-free retry."""
    calls: list[dict] = []

    async def fake_generate_chat_completion(request, form_data, user):
        calls.append(form_data)
        if len(calls) == 1:
            return JSONResponse(status_code=400, content={'error': 'invalid format: expected a string'})
        return {'choices': [{'message': {'content': json.dumps({'follow_ups': ['After retry?']})}}]}

    monkeypatch.setattr(tasks_router, 'generate_chat_completion', fake_generate_chat_completion)

    models = {'task-model': {'id': 'task-model', 'owned_by': 'ollama'}}
    result = asyncio.run(
        tasks_router.generate_task_completion_with_contract(
            FakeRequest(),
            {'model': 'task-model', 'messages': [], 'stream': False},
            user=object(),
            task='follow_ups',
            task_model_id='task-model',
            models=models,
            contract_enabled=True,
        )
    )

    assert len(calls) == 2
    assert 'response_format' in calls[0]
    assert 'response_format' not in calls[1]
    assert json.loads(result['choices'][0]['message']['content']) == {'follow_ups': ['After retry?']}


def test_5xx_from_schema_request_is_not_retried(monkeypatch):
    calls: list[dict] = []

    async def fake_generate_chat_completion(request, form_data, user):
        calls.append(form_data)
        return JSONResponse(status_code=503, content={'error': 'upstream unavailable'})

    monkeypatch.setattr(tasks_router, 'generate_chat_completion', fake_generate_chat_completion)

    models = {'task-model': {'owned_by': 'ollama'}}
    result = asyncio.run(
        tasks_router.generate_task_completion_with_contract(
            FakeRequest(),
            {'model': 'task-model', 'messages': []},
            user=object(),
            task='title',
            task_model_id='task-model',
            models=models,
            contract_enabled=True,
        )
    )

    assert len(calls) == 1
    assert getattr(result, 'status_code', None) == 503

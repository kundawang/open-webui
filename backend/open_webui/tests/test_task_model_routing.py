"""End-to-end routing through the tasks router.

Uses three fake models and two users to prove, against the real FastAPI
router (no task logic reimplemented here):

* an old installation that only persisted the legacy global task model keeps
  routing exactly as before — the new per-task keys are optional additions;
* title, retrieval-query and web-search-query requests land on the models the
  admin configured for each task, carrying the right audit/cost task label;
* a user denied a configured model never causes a request to that model: the
  call falls back through the documented chain, so another user's provider
  credentials can never ride along;
* the admin config endpoint rejects unknown model ids.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from open_webui.config import (
    DEFAULT_QUERY_GENERATION_PROMPT_TEMPLATE,
    DEFAULT_TITLE_GENERATION_PROMPT_TEMPLATE,
)
from open_webui.routers import tasks as tasks_module
from open_webui.utils.auth import get_admin_user, get_verified_user

# --- Fakes ------------------------------------------------------------------

TITLE_KEY = 'task.model.title'
RETRIEVAL_KEY = 'task.model.retrieval_query'
SEARCH_KEY = 'task.model.search_query'


class FakeUser:
    def __init__(self, id: str, role: str = 'user'):
        self.id = id
        self.role = role
        self.email = f'{id}@example.test'
        self.name = id


ADMIN = FakeUser('admin-id', role='admin')
ALICE = FakeUser('alice-id', role='user')
BOB = FakeUser('bob-id', role='user')

# Three fake models. bob-tether is Bob's own connection, which Alice cannot
# use; its entry even carries Bob's (fake) provider key, to prove a denied
# model is never dispatched to.
MODELS = {
    'fake-chat': {
        'id': 'fake-chat',
        'name': 'Fake Chat',
        'connection_type': 'local',
        'owner_id': None,
        'info': {'meta': {}, 'params': {}},
    },
    'fake-title': {
        'id': 'fake-title',
        'name': 'Fake Title',
        'connection_type': 'external',
        'owner_id': None,
        'info': {'meta': {}, 'params': {}},
    },
    'fake-query': {
        'id': 'fake-query',
        'name': 'Fake Query',
        'connection_type': 'external',
        'owner_id': None,
        'info': {'meta': {}, 'params': {}},
    },
    'bob-tether': {
        'id': 'bob-tether',
        'name': 'Bob Tether',
        'connection_type': 'local',
        'owner_id': BOB.id,
        'api_key': 'bob-secret-provider-key',
        'info': {'meta': {}, 'params': {}},
    },
}

DENIED: set[tuple[str, str]] = set()
CAPTURED_CALLS: list[dict] = []


async def fake_access_check(user, model, model_info=None, db=None):
    if (user.id, model['id']) in DENIED:
        raise Exception('Model not found')


async def fake_add_tether_model(request, user, model_id, models=None):
    # Per-user pool: Bob's tether model only becomes usable through Bob's own
    # credentials; the admin's global pool still lists its id, so for other
    # users it fails the access check rather than being unknown.
    pool = dict(MODELS)
    tether = pool.get('bob-tether')
    if tether and tether['owner_id'] != user.id and user.role != 'admin':
        pool['bob-tether'] = {**tether, 'base_url': None, 'api_key': None}
    return pool


async def fake_pipeline_inlet_filter(request, payload, user, models):
    return payload


async def fake_generate_chat_completion(request, form_data, user, **kwargs):
    CAPTURED_CALLS.append({'user': user.id, **form_data})
    return {
        'id': 'chatcmpl-fake',
        'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': '{"ok": true}'}}],
        'usage': {'prompt_tokens': 11, 'completion_tokens': 7, 'total_tokens': 18},
    }


class FakeConfig:
    """In-memory stand-in for the per-row Config table, seeded per test."""

    # Keys present in Config.DEFAULTS on every install; rows a pre-upgrade
    # database would not have are intentionally excluded.
    DEFAULTS = {
        'task.title.prompt_template': DEFAULT_TITLE_GENERATION_PROMPT_TEMPLATE,
        'task.query.prompt_template': DEFAULT_QUERY_GENERATION_PROMPT_TEMPLATE,
        'task.model.params': {},
        'task.model.default': '',
        'task.model.external': '',
    }

    def __init__(self, seed: dict | None = None):
        self.store = dict(seed or {})

    async def get(self, key: str, default=None):
        if key in self.store:
            return self.store[key]
        if key in self.DEFAULTS:
            return self.DEFAULTS[key]
        return default

    async def get_many(self, *keys: str) -> dict:
        result = {}
        for key in keys:
            if key in self.store:
                result[key] = self.store[key]
            elif key in self.DEFAULTS:
                result[key] = self.DEFAULTS[key]
        return result

    async def upsert(self, updates: dict, *, db=None) -> None:
        self.store.update(updates)


@pytest.fixture
def env(monkeypatch):
    DENIED.clear()
    CAPTURED_CALLS.clear()

    current_user = {'value': ALICE}

    async def verified_user():
        return current_user['value']

    async def admin_user():
        return ADMIN

    fake_config = FakeConfig(
        {
            'task.title.enable': True,
            'task.query.search.enable': True,
            'task.query.retrieval.enable': True,
        }
    )

    monkeypatch.setattr(tasks_module, 'Config', fake_config)
    monkeypatch.setattr(tasks_module, 'check_model_access', fake_access_check)
    monkeypatch.setattr(tasks_module, 'add_tether_model', fake_add_tether_model)
    monkeypatch.setattr(tasks_module, 'process_pipeline_inlet_filter', fake_pipeline_inlet_filter)
    monkeypatch.setattr(tasks_module, 'generate_chat_completion', fake_generate_chat_completion)

    app = FastAPI()
    app.include_router(tasks_module.router, prefix='/api/v1/tasks')
    app.state.MODELS = dict(MODELS)
    app.dependency_overrides[get_verified_user] = verified_user
    app.dependency_overrides[get_admin_user] = admin_user

    client = TestClient(app)
    return {
        'client': client,
        'config': fake_config,
        'set_user': lambda user: current_user.__setitem__('value', user),
    }


def full_form(**overrides) -> dict:
    form = {
        'TASK_MODEL': '',
        'TASK_MODEL_EXTERNAL': '',
        'TASK_MODEL_PARAMS': {},
        'TITLE_TASK_MODEL': '',
        'RETRIEVAL_QUERY_TASK_MODEL': '',
        'SEARCH_QUERY_TASK_MODEL': '',
        'ENABLE_TITLE_GENERATION': True,
        'TITLE_GENERATION_PROMPT_TEMPLATE': '',
        'IMAGE_PROMPT_GENERATION_PROMPT_TEMPLATE': '',
        'ENABLE_AUTOCOMPLETE_GENERATION': True,
        'AUTOCOMPLETE_GENERATION_INPUT_MAX_LENGTH': -1,
        'AUTOCOMPLETE_GENERATION_PROMPT_TEMPLATE': '',
        'TAGS_GENERATION_PROMPT_TEMPLATE': '',
        'FOLLOW_UP_GENERATION_PROMPT_TEMPLATE': '',
        'ENABLE_FOLLOW_UP_GENERATION': True,
        'ENABLE_TAGS_GENERATION': True,
        'ENABLE_SEARCH_QUERY_GENERATION': True,
        'ENABLE_RETRIEVAL_QUERY_GENERATION': True,
        'QUERY_GENERATION_PROMPT_TEMPLATE': '',
        'TOOLS_FUNCTION_CALLING_PROMPT_TEMPLATE': '',
        'ENABLE_VOICE_MODE_PROMPT': True,
        'VOICE_MODE_PROMPT_TEMPLATE': '',
    }
    form.update(overrides)
    return form


# --- Old-config upgrade -----------------------------------------------------


def test_legacy_install_without_per_task_rows_keeps_global_routing(env):
    # Simulate a pre-upgrade database: only the legacy global rows exist.
    env['config'].store['task.model.default'] = 'fake-title'

    response = env['client'].post(
        '/api/v1/tasks/title/completions',
        json={'model': 'fake-chat', 'messages': [{'role': 'user', 'content': 'hello'}]},
    )
    assert response.status_code == 200
    assert CAPTURED_CALLS[-1]['model'] == 'fake-title'

    # The new per-task row does not exist yet in a pre-upgrade database, so
    # the legacy global row remains the single source of truth.
    config_view = env['client'].get('/api/v1/tasks/config').json()
    assert 'TITLE_TASK_MODEL' not in config_view
    assert config_view['TASK_MODEL'] == 'fake-title'


def test_saving_per_task_model_upgrades_routing_without_touching_legacy(env):
    env['config'].store['task.model.default'] = 'fake-title'

    # The admin UI round-trips the existing values and only changes one field.
    response = env['client'].post(
        '/api/v1/tasks/config/update',
        json=full_form(TASK_MODEL='fake-title', TITLE_TASK_MODEL='fake-query'),
    )
    assert response.status_code == 200
    assert response.json()['TITLE_TASK_MODEL'] == 'fake-query'
    # Legacy global row stays untouched, so every other task keeps its behavior.
    assert env['config'].store['task.model.default'] == 'fake-title'

    response = env['client'].post(
        '/api/v1/tasks/title/completions',
        json={'model': 'fake-chat', 'messages': [{'role': 'user', 'content': 'hello'}]},
    )
    assert response.status_code == 200
    assert CAPTURED_CALLS[-1]['model'] == 'fake-query'


def test_admin_cannot_save_an_unregistered_model(env):
    response = env['client'].post(
        '/api/v1/tasks/config/update',
        json=full_form(RETRIEVAL_QUERY_TASK_MODEL='does-not-exist'),
    )
    assert response.status_code == 400
    assert 'task.model.retrieval_query' not in env['config'].store


# --- Actual routing and cost/audit labels ----------------------------------


def test_three_tasks_route_to_their_own_models_with_cost_labels(env):
    env['client'].post(
        '/api/v1/tasks/config/update',
        json=full_form(
            TITLE_TASK_MODEL='fake-title',
            RETRIEVAL_QUERY_TASK_MODEL='fake-query',
            SEARCH_QUERY_TASK_MODEL='fake-chat',
        ),
    )

    env['client'].post(
        '/api/v1/tasks/title/completions',
        json={'model': 'fake-chat', 'messages': [{'role': 'user', 'content': 'title me'}]},
    )
    title_call = CAPTURED_CALLS[-1]
    assert title_call['model'] == 'fake-title'
    assert title_call['metadata']['task'] == 'title_generation'
    assert title_call['metadata']['task_model_fallbacks'] == []

    env['client'].post(
        '/api/v1/tasks/queries/completions',
        json={
            'model': 'fake-chat',
            'type': 'retrieval',
            'messages': [{'role': 'user', 'content': 'find docs'}],
        },
    )
    retrieval_call = CAPTURED_CALLS[-1]
    assert retrieval_call['model'] == 'fake-query'
    assert retrieval_call['metadata']['task'] == 'query_generation'

    env['client'].post(
        '/api/v1/tasks/queries/completions',
        json={
            'model': 'fake-chat',
            'type': 'web_search',
            'messages': [{'role': 'user', 'content': 'search web'}],
        },
    )
    search_call = CAPTURED_CALLS[-1]
    assert search_call['model'] == 'fake-chat'
    assert search_call['metadata']['task'] == 'query_generation'


def test_user_without_access_falls_back_and_never_invokes_denied_model(env):
    # Admin pins the title task and the global fallback to models Alice cannot
    # use; bob-tether even embeds Bob's own provider key.
    env['client'].post(
        '/api/v1/tasks/config/update',
        json=full_form(
            TASK_MODEL='fake-query',
            TITLE_TASK_MODEL='bob-tether',
        ),
    )
    DENIED.add((ALICE.id, 'bob-tether'))
    DENIED.add((ALICE.id, 'fake-query'))

    response = env['client'].post(
        '/api/v1/tasks/title/completions',
        json={'model': 'fake-chat', 'messages': [{'role': 'user', 'content': 'hello'}]},
    )
    assert response.status_code == 200

    call = CAPTURED_CALLS[-1]
    # The only model that actually gets called is one Alice can use.
    assert call['model'] == 'fake-chat'
    assert call['user'] == ALICE.id
    assert 'bob-secret-provider-key' not in str(call)
    assert [entry['reason'] for entry in call['metadata']['task_model_fallbacks']] == [
        'access_denied',
        'access_denied',
    ]
    denied_ids = {entry['model_id'] for entry in call['metadata']['task_model_fallbacks']}
    assert denied_ids == {'bob-tether', 'fake-query'}
    assert all(entry['model'] != 'bob-tether' for entry in CAPTURED_CALLS)


def test_same_config_routes_differently_for_two_users(env):
    env['client'].post(
        '/api/v1/tasks/config/update',
        json=full_form(TITLE_TASK_MODEL='bob-tether'),
    )
    # Bob's own connection is usable by him; Alice's grant lookup rejects it.
    DENIED.add((ALICE.id, 'bob-tether'))

    # Bob can use his own tether model.
    env['set_user'](BOB)
    response = env['client'].post(
        '/api/v1/tasks/title/completions',
        json={'model': 'fake-chat', 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    assert response.status_code == 200
    assert CAPTURED_CALLS[-1]['model'] == 'bob-tether'

    env['set_user'](ALICE)
    response = env['client'].post(
        '/api/v1/tasks/title/completions',
        json={'model': 'fake-chat', 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    assert response.status_code == 200
    alice_call = CAPTURED_CALLS[-1]
    # The model is registered but Alice has no grant: denied, then chat model.
    assert alice_call['model'] == 'fake-chat'
    assert alice_call['metadata']['task_model_fallbacks'] == [
        {'model_id': 'bob-tether', 'reason': 'access_denied'}
    ]
    assert all(entry['model'] != 'bob-tether' for entry in CAPTURED_CALLS if entry['user'] == ALICE.id)


def test_deleted_override_model_falls_back_with_explicit_reason(env):
    env['config'].store[TITLE_KEY] = 'ghost-model'
    env['config'].store['task.model.default'] = 'fake-title'

    response = env['client'].post(
        '/api/v1/tasks/title/completions',
        json={'model': 'fake-chat', 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    assert response.status_code == 200
    call = CAPTURED_CALLS[-1]
    assert call['model'] == 'fake-title'
    assert call['metadata']['task_model_fallbacks'] == [
        {'model_id': 'ghost-model', 'reason': 'model_unavailable'}
    ]

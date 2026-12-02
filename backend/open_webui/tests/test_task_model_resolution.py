"""Per-task model resolution: routing order, access validation and fallbacks.

These tests use three fake models and two users to exercise the exact rules:

* a configured per-task override wins over the legacy global task model;
* unconfigured per-task rows inherit the legacy global default;
* the global default itself falls back to the current chat model;
* every candidate is checked against the *caller's* access before use, so a
  model the caller cannot reach is skipped rather than invoked with someone
  else's provider credentials;
* every skipped candidate is reported with an explicit reason for auditing.
"""

from __future__ import annotations

import pytest

from open_webui.utils.task import (
    TASK_MODEL_CONFIG_KEYS,
    get_task_model_id,
    resolve_task_model_id,
)

TITLE_KEY = TASK_MODEL_CONFIG_KEYS['title']
RETRIEVAL_KEY = TASK_MODEL_CONFIG_KEYS['retrieval_query']
SEARCH_KEY = TASK_MODEL_CONFIG_KEYS['search_query']


class FakeUser:
    def __init__(self, id: str, role: str = 'user'):
        self.id = id
        self.role = role

    @property
    def email(self):
        return f'{self.id}@example.test'


# The three fake models: one local chat model and two external task models.
MODELS = {
    'fake-chat': {'id': 'fake-chat', 'connection_type': 'local', 'owner_id': None},
    'fake-title': {'id': 'fake-title', 'connection_type': 'external', 'owner_id': None},
    'fake-query': {'id': 'fake-query', 'connection_type': 'external', 'owner_id': None},
}

ADMIN = FakeUser('admin-id', role='admin')
ALICE = FakeUser('alice-id', role='user')
BOB = FakeUser('bob-id', role='user')

# Access matrix: which (user, model_id) pairs the access checker rejects.
DENIED: set[tuple[str, str]] = set()


async def fake_access_check(user, model, model_info=None, db=None):
    if (user.id, model['id']) in DENIED:
        raise Exception('Model not found')


@pytest.fixture(autouse=True)
def reset_denials():
    DENIED.clear()
    yield
    DENIED.clear()


def base_config(**overrides) -> dict:
    config = {
        'task.model.default': '',
        'task.model.external': '',
        TITLE_KEY: '',
        RETRIEVAL_KEY: '',
        SEARCH_KEY: '',
    }
    config.update(overrides)
    return config


# ---------------------------------------------------------------------------
# Legacy behavior stays intact when no per-task override is configured
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unconfigured_task_inherits_legacy_global_local_model():
    # Old installation: only the legacy global task model is set. A local chat
    # must route to the local global task model, exactly as before the change.
    config = base_config(**{'task.model.default': 'fake-title'})
    model_id, fallbacks = await resolve_task_model_id(
        'title', 'fake-chat', config, MODELS, ALICE, fake_access_check
    )
    assert model_id == 'fake-title'
    assert fallbacks == []

    # The legacy helper must keep producing the same answer on its own.
    assert get_task_model_id('fake-chat', 'fake-title', '', MODELS) == 'fake-title'


@pytest.mark.asyncio
async def test_unconfigured_task_inherits_legacy_global_external_model():
    config = base_config(**{'task.model.external': 'fake-query'})
    external_chat = {'id': 'fake-query', 'connection_type': 'external', 'owner_id': None}
    model_id, fallbacks = await resolve_task_model_id(
        'search_query', 'fake-query', config, {'fake-query': external_chat}, ALICE, fake_access_check
    )
    assert model_id == 'fake-query'
    assert fallbacks == []


@pytest.mark.asyncio
async def test_no_global_config_falls_back_to_current_chat_model():
    # Nothing configured anywhere: follow the active conversation model.
    config = base_config()
    model_id, fallbacks = await resolve_task_model_id(
        'title', 'fake-chat', config, MODELS, ALICE, fake_access_check
    )
    assert model_id == 'fake-chat'
    assert fallbacks == []


# ---------------------------------------------------------------------------
# Per-task overrides
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_title_override_wins_over_legacy_global_model():
    config = base_config(**{
        'task.model.default': 'fake-query',
        TITLE_KEY: 'fake-title',
    })
    model_id, fallbacks = await resolve_task_model_id(
        'title', 'fake-chat', config, MODELS, ALICE, fake_access_check
    )
    assert model_id == 'fake-title'
    assert fallbacks == []


@pytest.mark.asyncio
async def test_retrieval_and_search_overrides_route_independently():
    config = base_config(**{
        RETRIEVAL_KEY: 'fake-title',
        SEARCH_KEY: 'fake-query',
    })
    retrieval_id, _ = await resolve_task_model_id(
        'retrieval_query', 'fake-chat', config, MODELS, ALICE, fake_access_check
    )
    search_id, _ = await resolve_task_model_id(
        'search_query', 'fake-chat', config, MODELS, ALICE, fake_access_check
    )
    assert retrieval_id == 'fake-title'
    assert search_id == 'fake-query'


@pytest.mark.asyncio
async def test_other_task_type_does_not_pick_up_unrelated_override():
    # Tags/follow-ups have no per-task config of their own and must ignore the
    # title override, keeping global routing.
    config = base_config(**{
        'task.model.default': 'fake-query',
        TITLE_KEY: 'fake-title',
    })
    model_id, _ = await resolve_task_model_id(
        'tags', 'fake-chat', config, MODELS, ALICE, fake_access_check
    )
    assert model_id == 'fake-query'


# ---------------------------------------------------------------------------
# Explicit fallback rules when a model is invalid or inaccessible
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invalid_override_falls_back_to_global_then_chat_model():
    config = base_config(**{
        'task.model.default': 'fake-title',
        TITLE_KEY: 'ghost-model',
    })
    model_id, fallbacks = await resolve_task_model_id(
        'title', 'fake-chat', config, MODELS, ALICE, fake_access_check
    )
    # Override skipped (not registered), global task model takes over.
    assert model_id == 'fake-title'
    assert fallbacks == [{'model_id': 'ghost-model', 'reason': 'model_unavailable'}]


@pytest.mark.asyncio
async def test_invalid_override_and_global_fall_back_to_chat_model():
    config = base_config(**{
        'task.model.default': 'ghost-global',
        TITLE_KEY: 'ghost-model',
    })
    model_id, fallbacks = await resolve_task_model_id(
        'title', 'fake-chat', config, MODELS, ALICE, fake_access_check
    )
    assert model_id == 'fake-chat'
    assert [entry['reason'] for entry in fallbacks] == ['model_unavailable', 'model_unavailable']
    assert [entry['model_id'] for entry in fallbacks] == ['ghost-model', 'ghost-global']


@pytest.mark.asyncio
async def test_access_denied_skips_override_without_invoking_it():
    # Alice cannot use the admin-configured title model. It must be skipped and
    # the request must fall through to a model she can use.
    DENIED.add((ALICE.id, 'fake-title'))
    config = base_config(**{
        'task.model.default': 'fake-query',
        TITLE_KEY: 'fake-title',
    })
    model_id, fallbacks = await resolve_task_model_id(
        'title', 'fake-chat', config, MODELS, ALICE, fake_access_check
    )
    assert model_id == 'fake-query'
    assert fallbacks == [{'model_id': 'fake-title', 'reason': 'access_denied'}]


@pytest.mark.asyncio
async def test_two_users_get_independent_access_decisions():
    # Same admin config, two users with different grants: Alice is denied the
    # override and falls back; Bob keeps the override. The model pool itself is
    # per-request and only contains what each user's session can resolve.
    DENIED.add((ALICE.id, 'fake-title'))
    config = base_config(**{TITLE_KEY: 'fake-title'})

    alice_id, alice_fallbacks = await resolve_task_model_id(
        'title', 'fake-chat', config, MODELS, ALICE, fake_access_check
    )
    bob_id, bob_fallbacks = await resolve_task_model_id(
        'title', 'fake-chat', config, MODELS, BOB, fake_access_check
    )

    assert alice_id == 'fake-chat'
    assert alice_fallbacks == [{'model_id': 'fake-title', 'reason': 'access_denied'}]
    assert bob_id == 'fake-title'
    assert bob_fallbacks == []


@pytest.mark.asyncio
async def test_admin_bypasses_the_preflight_access_check():
    # Admins still pass through the check callable contract; the callable here
    # only denies regular users.
    DENIED.add((ALICE.id, 'fake-title'))
    config = base_config(**{TITLE_KEY: 'fake-title'})
    model_id, fallbacks = await resolve_task_model_id(
        'title', 'fake-chat', config, MODELS, ADMIN, fake_access_check
    )
    assert model_id == 'fake-title'
    assert fallbacks == []


@pytest.mark.asyncio
async def test_all_candidates_unusable_returns_chat_model_with_reasons():
    # Every candidate denied: the resolver never picks an inaccessible model
    # and returns the current chat model (already validated by the caller),
    # recording every reason. Endpoint guards then reject the actual call.
    DENIED.update({
        (ALICE.id, 'fake-title'),
        (ALICE.id, 'fake-query'),
        (ALICE.id, 'fake-chat'),
    })
    config = base_config(**{
        'task.model.default': 'fake-query',
        TITLE_KEY: 'fake-title',
    })
    model_id, fallbacks = await resolve_task_model_id(
        'title', 'fake-chat', config, MODELS, ALICE, fake_access_check
    )
    # Legacy guarantee: the active chat model is the ultimate fallback id.
    assert model_id == 'fake-chat'
    assert [entry['reason'] for entry in fallbacks] == [
        'access_denied',
        'access_denied',
        'access_denied',
    ]


@pytest.mark.asyncio
async def test_agent_chat_model_is_never_selected():
    agent_models = {
        'agent:helper': {'id': 'agent:helper', 'connection_type': 'external'},
        'fake-title': MODELS['fake-title'],
    }
    # An agent chat can never serve the task itself: an agent-typed override
    # is skipped and the resolution falls through to a global task model.
    config = base_config(**{
        'task.model.external': 'fake-title',
        TITLE_KEY: 'agent:helper',
    })
    model_id, fallbacks = await resolve_task_model_id(
        'title', 'agent:helper', config, agent_models, ALICE, fake_access_check
    )
    assert model_id == 'fake-title'
    assert fallbacks == [{'model_id': 'agent:helper', 'reason': 'agent_model_unavailable'}]

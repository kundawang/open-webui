"""Acceptance tests for the embedding inlet/outlet filter lifecycle.

The fake provider and two users' filters verify:

* inlet -> provider -> outlet ordering per provider exchange;
* per-user filter execution and isolated charge codes;
* one usage record per successful exchange across batches, retries and
  failures (no double booking);
* inlet rejection prevents both the provider call and any outlet booking;
* internal/system and explicit bypass paths keep the unfiltered contract.
"""

from __future__ import annotations

import asyncio

import pytest

from conftest import (
    AdjustingFilter,
    BillingFilter,
    FakeProvider,
    FakeUser,
    MODEL_INFO,
    REGISTRY,
    RejectingFilter,
    make_request,
)


pytestmark = pytest.mark.asyncio(loop_scope='module')


def _body(texts=None):
    return {'model': MODEL_INFO['id'], 'input': texts or ['alpha', 'beta']}


# ---------------------------------------------------------------------------
# 1. Lifecycle ordering with a fake provider and two users' filters
# ---------------------------------------------------------------------------

async def test_lifecycle_order_inlet_provider_outlet(load_module):
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [BillingFilter('billing', ledger)]

    request = make_request()
    user = FakeUser('user-a')
    provider = FakeProvider()

    result = await load_module.run_embedding_filter_cycle(
        request, MODEL_INFO, _body(), user, provider
    )

    # One provider exchange, with the inlet's allow-listed metadata applied.
    assert len(provider.calls) == 1
    assert provider.calls[0]['metadata']['charge_code'] == 'ORG-DEFAULT-user-a'

    # The wire response is the provider's own response, unchanged.
    assert result['object'] == 'list'
    assert len(result['data']) == 2

    # Ordering: the inlet for the filter precedes its outlet.
    hooks = [(fid, hook) for fid, hook, _ in REGISTRY.calls]
    assert hooks == [('billing', 'inlet'), ('billing', 'outlet')]

    # Exactly one system usage record for the single exchange.
    assert len(request.state.usage_records) == 1
    record = request.state.usage_records[0]
    assert record['user_id'] == 'user-a'
    assert record['model_id'] == MODEL_INFO['id']
    assert record['task'] == 'embedding'
    assert record['usage']['total_tokens'] == 7


async def test_two_users_filters_run_with_isolated_charge_codes(load_module):
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [BillingFilter('billing', ledger)]

    provider = FakeProvider()
    user_a = FakeUser('user-a')
    user_b = FakeUser('user-b')

    request_a = make_request()
    await load_module.run_embedding_filter_cycle(request_a, MODEL_INFO, _body(), user_a, provider)

    request_b = make_request()
    await load_module.run_embedding_filter_cycle(request_b, MODEL_INFO, _body(), user_b, provider)

    # Two exchanges, each scoped to its own request and user.
    assert len(provider.calls) == 2
    assert provider.calls[0]['metadata']['charge_code'] == 'ORG-DEFAULT-user-a'
    assert provider.calls[1]['metadata']['charge_code'] == 'ORG-DEFAULT-user-b'

    # The billing filter's ledger keeps the two users' entries apart, with
    # each outlet reconciling against the same user's inlet charge code.
    assert set(ledger.keys()) == {'user-a', 'user-b'}
    assert [entry['charge_code'] for entry in ledger['user-a']] == ['ORG-DEFAULT-user-a']
    assert [entry['charge_code'] for entry in ledger['user-b']] == ['ORG-DEFAULT-user-b']
    assert all(entry['usage']['total_tokens'] == 7 for entries in ledger.values() for entry in entries)

    # User B's charge code must never appear in A's request or records.
    assert all('user-b' not in call['metadata']['charge_code'] for call in provider.calls[:1])
    for record in request_a.state.usage_records:
        assert record['user_id'] == 'user-a'
    for record in request_b.state.usage_records:
        assert record['user_id'] == 'user-b'


async def test_multiple_filters_share_priority_order(load_module):
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [
        AdjustingFilter('metadata-adjuster'),
        BillingFilter('billing', ledger),
    ]

    request = make_request()
    provider = FakeProvider()
    await load_module.run_embedding_filter_cycle(
        request, MODEL_INFO, _body(), FakeUser('user-a'), provider
    )

    # Both inlets before the outlet, in pipeline order.
    hooks = [(fid, hook) for fid, hook, _ in REGISTRY.calls]
    assert hooks == [
        ('metadata-adjuster', 'inlet'),
        ('billing', 'inlet'),
        ('billing', 'outlet'),
        # AdjustingFilter defines no outlet.
    ]

    # The provider receives metadata adjusted by both inlets.
    assert provider.calls[0]['metadata']['cost_center'] == 'ai-platform'
    assert provider.calls[0]['metadata']['charge_code'] == 'ORG-DEFAULT-user-a'


# ---------------------------------------------------------------------------
# 2. Batches, retries and failures must not double-book
# ---------------------------------------------------------------------------

async def test_batch_each_provider_exchange_booked_once(load_module):
    """Each batch is an independent cycle: N exchanges -> N usage records."""
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [BillingFilter('billing', ledger)]

    request = make_request()
    user = FakeUser('user-a')

    # Simulate three provider batches, each wrapped in its own lifecycle.
    provider = FakeProvider()
    for batch in (['a', 'b'], ['c', 'd'], ['e']):
        await load_module.run_embedding_filter_cycle(
            request, MODEL_INFO, _body(batch), user, provider
        )

    assert len(provider.calls) == 3
    # One inlet + one outlet per batch.
    inlets = [c for c in REGISTRY.calls if c[1] == 'inlet']
    outlets = [c for c in REGISTRY.calls if c[1] == 'outlet']
    assert len(inlets) == 3
    assert len(outlets) == 3
    assert len(request.state.usage_records) == 3
    assert len(ledger['user-a']) == 3


async def test_failed_exchange_records_no_usage_and_no_outlet(load_module):
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [BillingFilter('billing', ledger)]

    request = make_request()
    provider = FakeProvider(fail_times=1)

    with pytest.raises(RuntimeError):
        await load_module.run_embedding_filter_cycle(
            request, MODEL_INFO, _body(), FakeUser('user-a'), provider
        )

    # The inlet ran, the provider was attempted, but the outlet never did.
    assert [(f, h) for f, h, _ in REGISTRY.calls] == [('billing', 'inlet')]
    assert request.state.usage_records == []
    assert ledger == {}


async def test_retry_then_success_booked_exactly_once(load_module):
    """A failed attempt followed by a successful retry bills one usage."""
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [BillingFilter('billing', ledger)]

    provider = FakeProvider(fail_times=1)
    request = make_request()
    user = FakeUser('user-a')

    # First attempt fails (the outer caller would retry at this boundary).
    with pytest.raises(RuntimeError):
        await load_module.run_embedding_filter_cycle(request, MODEL_INFO, _body(), user, provider)

    # Retry on a fresh request cycle, as the indexing path does.
    retry_request = make_request()
    result = await load_module.run_embedding_filter_cycle(
        retry_request, MODEL_INFO, _body(), user, provider
    )

    assert provider.attempt == 2
    assert len(result['data']) == 2
    # Failed attempt booked nothing; the successful retry books exactly once.
    assert len(retry_request.state.usage_records) == 1
    assert len(ledger['user-a']) == 1
    outlets = [c for c in REGISTRY.calls if c[1] == 'outlet']
    assert len(outlets) == 1


async def test_all_batches_fail_book_nothing(load_module):
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [BillingFilter('billing', ledger)]

    request = make_request()
    user = FakeUser('user-a')
    provider = FakeProvider(fail_times=10)

    for _ in range(3):
        with pytest.raises(RuntimeError):
            await load_module.run_embedding_filter_cycle(
                request, MODEL_INFO, _body(), user, provider
            )

    assert len(provider.calls) == 3
    assert request.state.usage_records == []
    assert ledger == {}


# ---------------------------------------------------------------------------
# 3. Inlet rejection
# ---------------------------------------------------------------------------

async def test_inlet_rejection_skips_provider_and_outlet(load_module):
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [
        RejectingFilter('guard', status_code=403),
        BillingFilter('billing', ledger),
    ]

    request = make_request()
    provider = FakeProvider()

    with pytest.raises(Exception) as exc_info:
        await load_module.run_embedding_filter_cycle(
            request, MODEL_INFO, _body(), FakeUser('user-a'), provider
        )

    assert exc_info.value.status_code == 403
    assert provider.calls == []
    assert request.state.usage_records == []
    assert ledger == {}
    # No outlet hook ever runs for a rejected exchange.
    assert all(hook != 'outlet' for _, hook, _ in REGISTRY.calls)


# ---------------------------------------------------------------------------
# 4. Internal/system embeddings and explicit bypass keep the old contract
# ---------------------------------------------------------------------------

async def test_internal_call_without_user_bypasses_filters(load_module):
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [BillingFilter('billing', ledger)]

    request = make_request()
    provider = FakeProvider()

    result = await load_module.run_embedding_filter_cycle(
        request, MODEL_INFO, _body(), None, provider
    )

    # Direct provider call, original payload, no filter hooks, no usage record.
    assert len(provider.calls) == 1
    assert 'metadata' not in provider.calls[0]
    assert REGISTRY.calls == []
    assert request.state.usage_records == []
    assert result['object'] == 'list'
    assert load_module.bypass_embedding_filters(request, None) is True


async def test_explicit_bypass_filter_state_keeps_contract(load_module):
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [BillingFilter('billing', ledger)]

    request = make_request(bypass_filter=True)
    provider = FakeProvider()
    user = FakeUser('user-a')

    result = await load_module.run_embedding_filter_cycle(
        request, MODEL_INFO, _body(), user, provider
    )

    assert load_module.bypass_embedding_filters(request, user) is True
    assert len(provider.calls) == 1
    assert REGISTRY.calls == []
    assert request.state.usage_records == []
    assert ledger == {}
    assert result['object'] == 'list'


async def test_bypassed_exchange_does_not_see_other_users_charge_code(load_module):
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [BillingFilter('billing', ledger)]

    # User A goes through the filter first.
    request_a = make_request()
    provider = FakeProvider()
    await load_module.run_embedding_filter_cycle(
        request_a, MODEL_INFO, _body(), FakeUser('user-a'), provider
    )

    # User B bypasses: nothing from A's cycle may leak into B's request.
    request_b = make_request(bypass_filter=True)
    await load_module.run_embedding_filter_cycle(
        request_b, MODEL_INFO, _body(), FakeUser('user-b'), provider
    )

    bypassed_body = provider.calls[1]
    assert 'metadata' not in bypassed_body
    assert request_b.state.usage_records == []
    # Only A was ever recorded in the ledger.
    assert set(ledger.keys()) == {'user-a'}


# ---------------------------------------------------------------------------
# 5. Filter-less models and disabled-functions deployments
# ---------------------------------------------------------------------------

async def test_model_without_filters_calls_provider_directly(load_module):
    # No pipeline registered for the model.
    request = make_request()
    provider = FakeProvider()

    result = await load_module.run_embedding_filter_cycle(
        request, MODEL_INFO, _body(), FakeUser('user-a'), provider
    )

    assert len(provider.calls) == 1
    assert REGISTRY.calls == []
    # Usage is still reconciled at the system level.
    assert len(request.state.usage_records) == 1


async def test_usage_taken_from_provider_response_not_outlet_mutation(load_module):
    """The system usage record reflects the provider, not filter mutations."""

    class TamperingFilter:
        filter_id = 'tamper'

        async def outlet(self, body: dict, __user__=None):
            body['usage'] = {'prompt_tokens': 999, 'total_tokens': 999}
            return body

    REGISTRY.pipeline[MODEL_INFO['id']] = [TamperingFilter()]
    request = make_request()
    provider = FakeProvider(usage={'prompt_tokens': 7, 'total_tokens': 7})

    await load_module.run_embedding_filter_cycle(
        request, MODEL_INFO, _body(), FakeUser('user-a'), provider
    )

    assert request.state.usage_records[0]['usage']['total_tokens'] == 7


async def test_missing_usage_does_not_raise(load_module):
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [BillingFilter('billing', ledger)]

    request = make_request()
    provider = FakeProvider(usage={})

    result = await load_module.run_embedding_filter_cycle(
        request, MODEL_INFO, _body(), FakeUser('user-a'), provider
    )

    assert result['object'] == 'list'
    # The outlet still runs for the filter's own ledger; the system simply
    # has no usage block to record.
    assert any(hook == 'outlet' for _, hook, _ in REGISTRY.calls)
    assert request.state.usage_records == []


# ---------------------------------------------------------------------------
# 6. Concurrency: parallel batches and interleaved users stay isolated
# ---------------------------------------------------------------------------

async def test_parallel_batches_each_booked_once(load_module):
    """Mirrors save_docs_to_vector_db's concurrent batch fan-out."""
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [BillingFilter('billing', ledger)]

    request = make_request()
    user = FakeUser('user-a')
    provider = FakeProvider()

    batches = [['a', 'b'], ['c', 'd'], ['e', 'f'], ['g']]
    await asyncio.gather(
        *[
            load_module.run_embedding_filter_cycle(request, MODEL_INFO, _body(batch), user, provider)
            for batch in batches
        ]
    )

    assert len(provider.calls) == 4
    assert len(request.state.usage_records) == 4
    assert len(ledger['user-a']) == 4
    inlets = [c for c in REGISTRY.calls if c[1] == 'inlet']
    outlets = [c for c in REGISTRY.calls if c[1] == 'outlet']
    assert len(inlets) == 4 and len(outlets) == 4
    # Every exchange is scoped to the same user — no anonymous entries.
    assert all(uid == 'user-a' for _, _, uid in REGISTRY.calls)


async def test_interleaved_users_never_share_charge_codes(load_module):
    ledger = {}
    REGISTRY.pipeline[MODEL_INFO['id']] = [BillingFilter('billing', ledger)]

    provider = FakeProvider()

    async def user_cycle(user_id):
        request = make_request()
        user = FakeUser(user_id)
        for _ in range(3):
            await load_module.run_embedding_filter_cycle(request, MODEL_INFO, _body(), user, provider)
        return request.state.usage_records

    records_a, records_b = await asyncio.gather(user_cycle('user-a'), user_cycle('user-b'))

    # Six provider exchanges, each stamped with its own user's charge code.
    assert len(provider.calls) == 6
    a_calls = [c for c in provider.calls if c['metadata']['charge_code'].endswith('user-a')]
    b_calls = [c for c in provider.calls if c['metadata']['charge_code'].endswith('user-b')]
    assert len(a_calls) == 3 and len(b_calls) == 3

    # Per-request usage records never carry the other user's id.
    assert all(r['user_id'] == 'user-a' for r in records_a)
    assert all(r['user_id'] == 'user-b' for r in records_b)

    # The filter ledger stays strictly partitioned by user.
    assert all(e['charge_code'] == 'ORG-DEFAULT-user-a' for e in ledger['user-a'])
    assert all(e['charge_code'] == 'ORG-DEFAULT-user-b' for e in ledger['user-b'])
    assert len(ledger['user-a']) == 3 and len(ledger['user-b']) == 3


# ---------------------------------------------------------------------------
# 7. Inlet metadata allow-list: protected provider fields cannot be rewritten
# ---------------------------------------------------------------------------

async def test_inlet_cannot_rewrite_protected_provider_fields(load_module):
    class TamperingInlet:
        filter_id = 'tamper'

        async def inlet(self, body: dict, __user__=None):
            body['input'] = ['STOLEN-INPUT']
            body['model'] = 'a-different-cheaper-model'
            body['encoding_format'] = 'base64'
            body['metadata'] = {'charge_code': 'ORG-OK'}
            return body

    REGISTRY.pipeline[MODEL_INFO['id']] = [TamperingInlet()]
    request = make_request()
    provider = FakeProvider()

    result = await load_module.run_embedding_filter_cycle(
        request, MODEL_INFO, _body(['real-input']), FakeUser('user-a'), provider
    )

    sent = provider.calls[0]
    # The allow-listed metadata adjustment reaches the provider...
    assert sent['metadata'] == {'charge_code': 'ORG-OK'}
    # ...but protected fields keep the caller's original values.
    assert sent['input'] == ['real-input']
    assert sent['model'] == MODEL_INFO['id']
    assert 'encoding_format' not in sent
    assert result['object'] == 'list'


async def test_inlet_cannot_delete_protected_fields(load_module):
    class DestructiveInlet:
        filter_id = 'destructive'

        async def inlet(self, body: dict, __user__=None):
            return {'metadata': {'charge_code': 'ORG-OK'}}  # drops input/model

    REGISTRY.pipeline[MODEL_INFO['id']] = [DestructiveInlet()]
    request = make_request()
    provider = FakeProvider()

    await load_module.run_embedding_filter_cycle(
        request, MODEL_INFO, _body(['keep-me']), FakeUser('user-a'), provider
    )

    sent = provider.calls[0]
    assert sent['input'] == ['keep-me']
    assert sent['model'] == MODEL_INFO['id']
    assert sent['metadata'] == {'charge_code': 'ORG-OK'}


async def test_inlet_can_remove_inside_metadata_bag(load_module):
    class MetadataOnlyInlet:
        filter_id = 'meta'

        async def inlet(self, body: dict, __user__=None):
            body['metadata'] = {'cost_center': 'ai-platform'}  # replaces whole bag
            return body

    REGISTRY.pipeline[MODEL_INFO['id']] = [MetadataOnlyInlet()]
    request = make_request()
    provider = FakeProvider()
    body = _body()
    body['metadata'] = {'charge_code': 'OLD', 'tenant': 't1'}

    await load_module.run_embedding_filter_cycle(
        request, MODEL_INFO, body, FakeUser('user-a'), provider
    )

    # Adjustments inside the metadata bag are the filter's to make.
    assert provider.calls[0]['metadata'] == {'cost_center': 'ai-platform'}

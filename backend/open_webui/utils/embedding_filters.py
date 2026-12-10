"""Inlet/outlet filter lifecycle for user-initiated embedding requests.

Chat completions run an organization's billing filters through the
inlet/outlet lifecycle implemented in ``open_webui.utils.middleware``.
Embedding requests sent to OpenAI-compatible endpoints never entered that
lifecycle, so the same filters only ever saw chat traffic and could not
reconcile embedding costs.

This module gives embedding requests the same authorized lifecycle:

* the inlet runs before the provider exchange and may reject the request or
  adjust an allow-listed set of request metadata;
* the provider exchange runs exactly once with the (possibly adjusted) body;
* the outlet runs once after the successful exchange so the filter can record
  a single usage entry.

One lifecycle wraps exactly one provider exchange. Batches therefore get one
inlet/outlet pair per HTTP request, a failed attempt never reaches the outlet,
and a retry that eventually succeeds is accounted for once instead of twice.

Internal/system embeddings (no authenticated user) and call paths that
explicitly bypass filters (``request.state.bypass_filter``) keep their
original contract: the provider is called directly, with no filter in the
loop and no extra usage record.
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Awaitable, Callable

from fastapi import Request

log = logging.getLogger(__name__)

# A provider callable takes the (possibly filter-adjusted) request body and
# returns the parsed provider response.
ProviderCall = Callable[[dict], Awaitable[dict]]


def _load_dependencies():
    # Imported lazily so this module can be exercised in isolation with
    # lightweight stand-ins instead of the full application dependency tree.
    from open_webui.env import ENABLE_FUNCTIONS
    from open_webui.utils.audit import log_model_usage
    from open_webui.utils.filter import (
        get_filter_context,
        process_filter_functions,
        resolve_filter_pipeline,
    )

    return ENABLE_FUNCTIONS, get_filter_context, process_filter_functions, resolve_filter_pipeline, log_model_usage


def bypass_embedding_filters(request: Request, user: Any) -> bool:
    """Whether the embedding call must keep its original, unfiltered contract.

    Two paths bypass the lifecycle:

    * internal/system embeddings, which have no authenticated user;
    * explicit bypasses, signalled through ``request.state.bypass_filter``
      (the same convention the chat path uses for internal recursion).
    """
    if user is None:
        return True

    state = getattr(request, 'state', None)
    if getattr(state, 'bypass_filter', False):
        return True

    return False


def _sanitize_inlet_body(original_body: dict, adjusted_body: Any) -> dict:
    """Restrict inlet adjustments to the allow-listed request metadata.

    A billing/authorization filter may shape what it is authorized to: the
    ``metadata`` bag (charge codes, cost centers, request tags). Everything
    else on the OpenAI-style request — ``input``, ``model``, encoding
    options — is protected provider data and cannot be added, removed or
    rewritten by a filter. The original body's keys always survive, with
    only ``metadata`` replaced by the filter-adjusted value.
    """
    if not isinstance(adjusted_body, dict):
        return original_body

    sanitized = dict(original_body)
    if 'metadata' in adjusted_body:
        sanitized['metadata'] = adjusted_body['metadata']
    return sanitized


def _build_extra_params(request: Request, user: Any, model_info: dict) -> dict:
    # Same parameter convention as the chat lifecycle in utils.middleware, so
    # existing filters written for chat work against embedding payloads.
    user_data = user.model_dump() if hasattr(user, 'model_dump') else dict(user)
    return {
        '__user__': user_data,
        '__request__': request,
        '__model__': model_info,
        '__metadata__': getattr(getattr(request, 'state', None), 'metadata', {}) or {},
    }


async def get_embedding_filter_functions(request: Request, model_info: dict) -> list:
    """Resolve the filter pipeline authorized for the embedding model."""
    ENABLE_FUNCTIONS, _, _, resolve_filter_pipeline, _ = _load_dependencies()
    if not ENABLE_FUNCTIONS:
        return []

    _, filter_functions = await resolve_filter_pipeline(request, model_info, None)
    return filter_functions


async def run_embedding_inlet(
    request: Request,
    model_info: dict,
    body: dict,
    user: Any,
) -> dict:
    """Run inlet filters before the provider exchange.

    A filter may raise to reject the request (the provider is never called)
    or return an adjusted body, e.g. with an allow-listed metadata field
    rewritten. The adjusted body is what gets sent upstream.
    """
    ENABLE_FUNCTIONS, get_filter_context, process_filter_functions, _, _ = _load_dependencies()
    if not ENABLE_FUNCTIONS:
        return body

    filter_functions = await get_embedding_filter_functions(request, model_info)
    if not filter_functions:
        return body

    # Filters may mutate the body in place; keep a pristine snapshot so the
    # allow-list sanitizer can always restore the caller's protected fields.
    original_body = copy.deepcopy(body)

    adjusted_body, _ = await process_filter_functions(
        request=request,
        filter_context=get_filter_context(request),
        filter_functions=filter_functions,
        filter_type='inlet',
        form_data=body,
        extra_params=_build_extra_params(request, user, model_info),
    )
    # Inlet filters may only touch the allow-listed metadata; protected
    # provider fields such as input/model are reverted to the request's.
    return _sanitize_inlet_body(original_body, adjusted_body)


async def run_embedding_outlet(
    request: Request,
    model_info: dict,
    request_body: dict,
    response_data: dict,
    user: Any,
) -> dict:
    """Run outlet filters after a successful provider exchange.

    Filters receive the OpenAI-style embedding response together with its
    usage block and the request body that was actually sent. This is the
    single point at which a billing filter records the charge for the
    exchange.
    """
    ENABLE_FUNCTIONS, get_filter_context, process_filter_functions, _, _ = _load_dependencies()
    if not ENABLE_FUNCTIONS:
        return response_data

    filter_functions = await get_embedding_filter_functions(request, model_info)
    if not filter_functions:
        return response_data

    outlet_data = {
        'object': 'embedding.outlet',
        'model': response_data.get('model') or request_body.get('model'),
        'input': request_body.get('input'),
        # The request body as actually sent, including metadata the inlet
        # adjusted, so the outlet can reconcile against the same charge code.
        'metadata': request_body.get('metadata'),
        'request': request_body,
        'usage': response_data.get('usage'),
        'data': response_data.get('data'),
        # Full provider response for filters that need vendor-specific fields.
        'response': response_data,
    }

    outlet_result, _ = await process_filter_functions(
        request=request,
        filter_context=get_filter_context(request),
        filter_functions=filter_functions,
        filter_type='outlet',
        form_data=outlet_data,
        extra_params=_build_extra_params(request, user, model_info),
    )
    return outlet_result


async def run_embedding_filter_cycle(
    request: Request,
    model_info: dict,
    body: dict,
    user: Any,
    provider_call: ProviderCall,
) -> Any:
    """Wrap one provider exchange in the authorized inlet/outlet lifecycle.

    ``provider_call`` receives the (possibly filter-adjusted) body and returns
    the parsed provider response.

    Accounting guarantees:

    * the inlet runs before the provider and can reject the exchange, in
      which case the provider and outlet are never invoked;
    * the outlet runs exactly once, and only after the provider exchange
      succeeds, so a batch, retry or failure can never be recorded twice;
    * the usage entry is taken from the provider's own response before the
      outlet runs, so filter mutations cannot suppress the system record.

    Bypassed and internal calls go straight to the provider with no filters
    and no additional usage record, preserving their original contract.
    """
    if bypass_embedding_filters(request, user):
        return await provider_call(body)

    _, _, _, _, log_model_usage = _load_dependencies()

    adjusted_body = await run_embedding_inlet(request, model_info, body, user)
    response_data = await provider_call(adjusted_body)

    # Streaming/error responses are not embedding result objects: there is no
    # usage to reconcile, so leave the provider's original contract untouched.
    if not isinstance(response_data, dict):
        return response_data

    # Capture the provider-reported usage before the outlet can mutate it.
    usage = response_data.get('usage')
    model_id = adjusted_body.get('model') or model_info.get('id')

    await run_embedding_outlet(request, model_info, adjusted_body, response_data, user)
    log_model_usage(request, user, model_id, usage, task='embedding')

    # The provider's own response remains the wire contract; the outlet is an
    # observation/accounting hook, not a response-rewriting one.
    return response_data

"""End-to-end tests for custom-tool argument validation.

The same fixed tool functions are driven through the production wrapper
``get_async_tool_function_and_apply_extra_params`` so these tests prove what
the real function object receives (validated model instances, not dicts) and
that validation failures never invoke the function.
"""

from __future__ import annotations

import asyncio

import pytest
from conftest import tool_parameters, tools_module
from open_webui.utils.tool_parameters import (
    ToolParameterValidationError,
)
from pydantic import BaseModel

get_async_tool_function_and_apply_extra_params = tools_module.get_async_tool_function_and_apply_extra_params
validate_tool_kwargs = tool_parameters.validate_tool_kwargs
build_tool_parameters_model = tool_parameters.build_tool_parameters_model
coerce_primitive_kwargs = tool_parameters.coerce_primitive_kwargs


# --------------------------------------------------------------------------
# Fixed tool functions and their parameter models
# --------------------------------------------------------------------------


class Address(BaseModel):
    city: str
    zip_code: str | None = None


class Recipient(BaseModel):
    name: str
    age: int | None = None
    address: Address
    aliases: list[str] = []


def process_order(
    order_id: int,
    recipient: Recipient,
    note: str | None = None,
    tags: list[str] | None = None,
    priority: int = 5,
    __user__: dict | None = None,
):
    """Process an order.

    :param order_id: the order identifier
    :param recipient: the recipient details
    """
    return {
        'order_id': order_id,
        'order_id_type': type(order_id).__name__,
        'recipient': recipient,
        'recipient_type': type(recipient).__name__,
        'address_type': type(recipient.address).__name__,
        'note': note,
        'tags': tags,
        'priority': priority,
        'user': __user__,
    }


def primitive_tool(count: int, label: str, ratio: float = 1.0, __user__: dict | None = None):
    return {
        'count': count,
        'count_type': type(count).__name__,
        'label': label,
        'label_type': type(label).__name__,
        'ratio': ratio,
        'user': __user__,
    }


def passthrough_tool(**kwargs):
    return dict(kwargs)


SERVER_USER = {'id': 'server-user-1', 'role': 'admin', 'valves': {}}


def run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------
# Valid calls: the function receives proper model instances
# --------------------------------------------------------------------------


def test_nested_model_dict_becomes_validated_instance():
    wrapped = run(get_async_tool_function_and_apply_extra_params(process_order, {'__user__': SERVER_USER}))
    result = run(
        wrapped(
            order_id='101',  # lenient numeric string -> int
            recipient={
                'name': 'Ada',
                'age': '36',
                'address': {'city': 'Berlin', 'zip_code': '10115'},
                'aliases': ['a', 'b'],
            },
        )
    )

    assert result['order_id'] == 101
    assert result['order_id_type'] == 'int'
    assert isinstance(result['recipient'], Recipient)
    assert result['recipient_type'] == 'Recipient'
    assert isinstance(result['recipient'].address, Address)
    assert result['address_type'] == 'Address'
    assert result['recipient'].address.city == 'Berlin'
    assert result['recipient'].address.zip_code == '10115'
    assert result['recipient'].age == 36
    assert result['recipient'].aliases == ['a', 'b']
    # Defaults are applied by validation.
    assert result['priority'] == 5
    assert result['note'] is None
    assert result['tags'] is None
    # Server-injected context is untouched and never exposed to the model.
    assert result['user'] == SERVER_USER


def test_optional_fields_lists_and_defaults():
    wrapped = run(get_async_tool_function_and_apply_extra_params(process_order, {'__user__': dict(SERVER_USER)}))
    result = run(
        wrapped(
            order_id=7,
            recipient={'name': 'Grace', 'address': {'city': 'London'}},
            note='fragile',
            tags=['x'],
            priority=1,
        )
    )
    recipient = result['recipient']
    assert isinstance(recipient, Recipient)
    assert recipient.age is None
    assert recipient.aliases == []
    assert isinstance(recipient.address, Address)
    assert recipient.address.zip_code is None
    assert result['note'] == 'fragile'
    assert result['tags'] == ['x']
    assert result['priority'] == 1


def test_primitive_lenient_coercion_preserved():
    wrapped = run(get_async_tool_function_and_apply_extra_params(primitive_tool, {'__user__': dict(SERVER_USER)}))
    # int -> str for str params; numeric string -> int for int params.
    result = run(wrapped(count='12', label=42, ratio=3))
    assert result['count'] == 12 and result['count_type'] == 'int'
    assert result['label'] == '42' and result['label_type'] == 'str'
    assert result['ratio'] == 3.0
    assert result['user'] == SERVER_USER


def test_kwargs_only_proxy_passes_arguments_through():
    wrapped = run(get_async_tool_function_and_apply_extra_params(passthrough_tool, {}))
    payload = {'anything': {'nested': [1, 2, 3]}, 'count': '5'}
    assert run(wrapped(**payload)) == payload


def test_legacy_non_optional_none_default_tolerates_explicit_none():
    # Custom tools often write ``filters: dict = None`` without Optional.
    def legacy_tool(query: str, filters: dict = None, __user__: dict | None = None):
        return {'query': query, 'filters': filters, 'user': __user__}

    wrapped = run(get_async_tool_function_and_apply_extra_params(legacy_tool, {'__user__': dict(SERVER_USER)}))
    omitted = run(wrapped(query='q'))
    explicit = run(wrapped(query='q', filters=None))
    assert omitted['filters'] is None and explicit['filters'] is None
    # A real value still goes through as the declared type.
    assert run(wrapped(query='q', filters={'k': 'v'}))['filters'] == {'k': 'v'}
    # A required field receiving None is still rejected.
    with pytest.raises(ToolParameterValidationError):
        run(wrapped(query=None))


def test_optional_explicit_none_reaches_function_as_none():
    wrapped = run(get_async_tool_function_and_apply_extra_params(process_order, {'__user__': dict(SERVER_USER)}))
    result = run(
        wrapped(
            order_id=1,
            recipient={'name': 'A', 'address': {'city': 'Paris'}},
            note=None,
            tags=None,
        )
    )
    assert result['note'] is None and result['tags'] is None


def test_validation_error_message_is_diagnosable():
    wrapped = run(get_async_tool_function_and_apply_extra_params(process_order, {'__user__': dict(SERVER_USER)}))
    with pytest.raises(ToolParameterValidationError) as exc_info:
        run(wrapped(order_id='bad', recipient={'name': 'A', 'address': {'city': 'Paris'}}))
    message = exc_info.value.message
    assert message.startswith('Error:')
    assert 'order_id' in message
    assert all('url' not in err for err in exc_info.value.errors)  # no pydantic docs URLs leaked


def test_validation_error_serializes_to_model_facing_payload():
    # Mirrors how execute_tool_call maps the exception into a tool result.
    wrapped = run(get_async_tool_function_and_apply_extra_params(process_order, {'__user__': dict(SERVER_USER)}))
    try:
        run(wrapped(order_id='bad', recipient={'name': 'A', 'address': {'city': 'Paris'}}))
    except ToolParameterValidationError as exc:
        payload = exc.to_tool_error()
    else:
        pytest.fail('expected validation failure')

    assert isinstance(payload, dict)
    assert isinstance(payload['error'], str) and payload['error'].startswith('Error:')
    assert payload['details'] and all('loc' in detail and 'msg' in detail for detail in payload['details'])
    # The same shape middleware treats as a failed tool result.
    assert isinstance(payload.get('error'), str) and payload['error'].strip()


# --------------------------------------------------------------------------
# Invalid calls: the function must never execute
# --------------------------------------------------------------------------


def test_validation_failure_does_not_invoke_function():
    import functools

    invoked = False

    @functools.wraps(process_order)
    def spy_process_order(*args, **kwargs):
        nonlocal invoked
        invoked = True
        raise AssertionError('function must not be called')

    wrapped = run(get_async_tool_function_and_apply_extra_params(spy_process_order, {'__user__': dict(SERVER_USER)}))

    with pytest.raises(ToolParameterValidationError) as exc_info:
        run(
            wrapped(
                order_id='not-a-number',
                recipient={'name': 'Ada', 'address': {'city': 123}},
            )
        )

    error = exc_info.value
    locations = {tuple(err['loc']) for err in error.errors}
    assert ('order_id',) in locations
    assert ('recipient', 'address', 'city') in locations
    assert 'process_order' in error.message
    assert invoked is False


def test_missing_required_field_rejected_without_invocation():
    import functools

    invoked = False

    @functools.wraps(process_order)
    def spy_process_order(*args, **kwargs):
        nonlocal invoked
        invoked = True
        return process_order(*args, **kwargs)

    wrapped = run(get_async_tool_function_and_apply_extra_params(spy_process_order, {'__user__': dict(SERVER_USER)}))
    with pytest.raises(ToolParameterValidationError) as exc_info:
        run(wrapped(order_id=1, recipient={'name': 'Ada'}))  # address missing
    assert ('recipient', 'address') in {tuple(err['loc']) for err in exc_info.value.errors}
    assert invoked is False


def test_forged_internal_parameter_is_rejected():
    wrapped = run(get_async_tool_function_and_apply_extra_params(process_order, {'__user__': dict(SERVER_USER)}))
    forged = {'id': 'attacker', 'role': 'admin'}
    with pytest.raises(ToolParameterValidationError) as exc_info:
        run(
            wrapped(
                order_id=1,
                recipient={'name': 'Ada', 'address': {'city': 'Rome'}},
                __user__=forged,
            )
        )
    assert ('__user__',) in {tuple(err['loc']) for err in exc_info.value.errors}
    assert 'extra' in exc_info.value.errors[0]['type'] or 'forbidden' in exc_info.value.message

    # And the server-injected value remains intact on a valid call.
    ok = run(wrapped(order_id=1, recipient={'name': 'Ada', 'address': {'city': 'Rome'}}))
    assert ok['user'] == SERVER_USER


def test_unknown_extra_argument_is_rejected():
    wrapped = run(get_async_tool_function_and_apply_extra_params(primitive_tool, {'__user__': dict(SERVER_USER)}))
    with pytest.raises(ToolParameterValidationError) as exc_info:
        run(wrapped(count=1, label='x', unexpected=True))
    assert ('unexpected',) in {tuple(err['loc']) for err in exc_info.value.errors}


def test_wrong_list_element_type_rejected():
    wrapped = run(get_async_tool_function_and_apply_extra_params(process_order, {'__user__': dict(SERVER_USER)}))
    with pytest.raises(ToolParameterValidationError) as exc_info:
        run(
            wrapped(
                order_id=1,
                recipient={'name': 'Ada', 'address': {'city': 'Rome'}, 'aliases': ['ok', 9]},
            )
        )
    assert ('recipient', 'aliases', 1) in {tuple(err['loc']) for err in exc_info.value.errors}


# --------------------------------------------------------------------------
# Unit-level checks of the model builder and coercion
# --------------------------------------------------------------------------


def test_builder_excludes_frozen_params_and_forbids_extra():
    import inspect

    sig = inspect.signature(process_order)
    from typing import get_type_hints

    hints = get_type_hints(process_order)
    model = build_tool_parameters_model(process_order, sig, hints, {'__user__'})
    assert '__user__' not in model.model_fields
    assert set(model.model_fields) == {'order_id', 'recipient', 'note', 'tags', 'priority'}
    assert model.model_config['extra'] == 'forbid'


def test_builder_returns_none_for_kwargs_only():
    import inspect
    from typing import get_type_hints

    sig = inspect.signature(passthrough_tool)
    assert build_tool_parameters_model(passthrough_tool, sig, get_type_hints(passthrough_tool), set()) is None


def test_validate_tool_kwargs_returns_model_instances():
    import inspect
    from typing import get_type_hints

    sig = inspect.signature(process_order)
    hints = get_type_hints(process_order)
    model = build_tool_parameters_model(process_order, sig, hints, {'__user__'})
    validated = validate_tool_kwargs(
        {
            'order_id': '3',
            'recipient': {'name': 'A', 'address': {'city': 'Paris'}},
        },
        model,
        sig,
        hints,
        'process_order',
    )
    assert isinstance(validated['recipient'], Recipient)
    assert isinstance(validated['recipient'].address, Address)
    assert validated['order_id'] == 3
    assert validated['priority'] == 5
    assert '__user__' not in validated


def test_coerce_primitive_kwargs_ignores_unknown_and_none():
    import inspect
    from typing import get_type_hints

    sig = inspect.signature(primitive_tool)
    hints = get_type_hints(primitive_tool)
    out = coerce_primitive_kwargs({'count': None, 'label': 9, 'ghost': 1}, sig, hints)
    assert out['count'] is None
    assert out['label'] == '9'
    assert out['ghost'] == 1  # untouched, later rejected by the strict model

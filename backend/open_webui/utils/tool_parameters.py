"""Validation of model-supplied arguments for custom Python tools.

Custom tools expose a Pydantic parameter model (generated from their
signature) to the LLM, but the model only returns a plain JSON dict. This
module turns that dict back into validated Pydantic instances before the
underlying function is invoked, so a function annotated with ``BaseModel``
subclasses receives actual model instances rather than raw dicts.

It deliberately has no dependency on the rest of the application so it can
be unit-tested in isolation.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, get_args

from pydantic import BaseModel, ConfigDict, ValidationError, create_model


class ToolParameterValidationError(Exception):
    """Raised when model-supplied tool arguments fail validation.

    The function is never invoked when this is raised. ``errors`` carries the
    structured Pydantic validation errors so they can be fed back to the
    model as a diagnosable tool error.
    """

    def __init__(self, message: str, errors: list[dict]):
        super().__init__(message)
        self.message = message
        self.errors = errors

    def to_tool_error(self) -> dict:
        """Serialize as the tool-error payload returned to the model."""
        return {'error': self.message, 'details': self.errors}


def _int_or_optional_int(annotation: Any, args: set[Any]) -> bool:
    return annotation is int or args == {int, type(None)}


def _str_or_optional_str(annotation: Any, args: set[Any]) -> bool:
    return annotation is str or args == {str, type(None)}


def coerce_primitive_kwargs(kwargs: dict, sig: inspect.Signature, type_hints: dict) -> dict:
    """Preserve the historical lenient coercion for top-level primitives.

    - numeric strings are accepted for ``int`` / ``Optional[int]``
    - ``int``/``float`` are accepted for ``str`` / ``Optional[str]``

    Nested model fields and list elements are left to Pydantic's own
    coercion.
    """
    for name, value in list(kwargs.items()):
        if name not in sig.parameters or value is None:
            continue

        annotation = type_hints.get(name, sig.parameters[name].annotation)
        args = set(get_args(annotation))
        if isinstance(value, str) and _int_or_optional_int(annotation, args):
            # Leave unparseable strings to Pydantic so the failure surfaces
            # as a structured, field-level validation error.
            try:
                kwargs[name] = int(value)
            except ValueError:
                pass
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and _str_or_optional_str(annotation, args):
            kwargs[name] = str(value)
    return kwargs


def build_tool_parameters_model(
    function: Callable,
    sig: inspect.Signature,
    type_hints: dict,
    frozen_params: set[str],
) -> type[BaseModel] | None:
    """Build the strict validation model for a tool's exposed parameters.

    ``frozen_params`` are the server-injected internal parameters
    (``__user__`` etc.): they are excluded from the model because the model
    never sees them. The model forbids extra fields, which both rejects
    unknown arguments and prevents the model from smuggling forged internal
    parameters through to the function.

    Returns ``None`` for functions without declared named parameters
    (e.g. ``**kwargs``-only tool-server proxies), whose arguments must be
    passed through untouched.
    """
    exposed_parameters = [p for name, p in sig.parameters.items() if name not in frozen_params]
    if not exposed_parameters or all(p.kind is inspect.Parameter.VAR_KEYWORD for p in exposed_parameters):
        return None

    # Imported lazily: open_webui.utils.tools imports this module at module
    # level, so a top-level import here would be circular.
    from open_webui.utils.tools import convert_function_to_pydantic_model

    exposed_sig = inspect.Signature(parameters=exposed_parameters, return_annotation=sig.return_annotation)
    model = convert_function_to_pydantic_model(function, (exposed_sig, type_hints))
    return _forbid_extra(model)


def _forbid_extra(model: type[BaseModel]) -> type[BaseModel]:
    """Return a subclass of ``model`` that rejects undeclared fields."""
    return create_model(
        model.__name__,
        __base__=model,
        __config__=ConfigDict(extra='forbid'),
    )


_MISSING = object()


def _drop_redundant_none(kwargs: dict, model: type[BaseModel]) -> dict:
    """Honor the historical tolerance for ``field: T = None`` signatures.

    Tools commonly declare ``filters: dict = None`` without ``Optional``.
    The old coercion path let explicit ``None`` through and the function
    simply used its default. Pydantic would reject that as a type error, so
    drop an explicit ``None`` only when the field is optional *and* its
    default is itself ``None`` — the observable result for the function is
    identical. Required fields and non-None defaults keep strict semantics.
    """
    for name, field in model.model_fields.items():
        if kwargs.get(name, _MISSING) is None and not field.is_required() and field.default is None:
            kwargs.pop(name, None)
    return kwargs


def validate_tool_kwargs(
    kwargs: dict,
    model: type[BaseModel],
    sig: inspect.Signature,
    type_hints: dict,
    function_name: str,
) -> dict:
    """Validate and convert model-supplied arguments.

    Returns a kwargs dict whose values are validated Python/Pydantic
    instances, ready to be passed to the underlying function. Raises
    ``ToolParameterValidationError`` without touching the function on
    failure.
    """
    coerced = _drop_redundant_none(coerce_primitive_kwargs(dict(kwargs), sig, type_hints), model)
    try:
        validated = model.model_validate(coerced)
    except ValidationError as exc:
        errors = exc.errors(include_url=False)

        def location(error: dict) -> str:
            return '/'.join(str(part) for part in error.get('loc', ()) or ('<root>',))

        details = '; '.join(f'{location(error)}: {error.get("msg", "invalid value")}' for error in errors)
        raise ToolParameterValidationError(
            f'Error: invalid arguments for tool {function_name!r}: {details}. '
            'Fix the arguments according to the tool schema and retry.',
            errors,
        )
    # Construct explicitly so only declared, validated fields are forwarded.
    return {name: getattr(validated, name) for name in model.model_fields}

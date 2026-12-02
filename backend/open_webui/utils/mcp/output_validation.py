"""Validation of MCP ``structuredContent`` against a tool's declared outputSchema.

An MCP tool may advertise a JSON Schema (``Tool.outputSchema``, serialized as
``outputSchema``) describing its structured result.  The MCP connection layer
validates the structured result against that schema *before* the result is
turned into model context, so a server that returns a missing required field or
a wrong type cannot feed an invalid object into the model's reasoning.

Diagnostics are deliberately value-free: they name the tool and the offending
JSON path(s) plus the failed constraint, but never include the rejected
instance values.  Tool results may carry secrets (tokens, credentials, PII) and
the validation message is what the model reads to recover, so echoing instance
data would leak sensitive values into the model context (and logs).

The raw MCP result itself is never modified here; MCP Apps keep receiving it
through ``MCPAppResult.embed['result']`` for their own UI.
"""

from __future__ import annotations

import ast
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry

log = logging.getLogger(__name__)

# Cap schema-derived fragments (enum/const/pattern) so a hostile or enormous
# schema cannot produce an unbounded diagnostic.
_MAX_SCHEMA_FRAGMENT = 120
# Keep the formatted error readable; every issue is still retained on the
# exception object for programmatic consumers.
_MAX_LISTED_ISSUES = 10

_IDENTIFIER_PART = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
_QUOTED_NAME = re.compile(r"'((?:[^'\\]|\\.)*)'")


@dataclass(frozen=True)
class OutputSchemaIssue:
    """One sanitized output-schema violation.

    Attributes:
        path: JSON-path-like location (``$`` for the root,
            ``$.user.addresses[0].city`` for nested values).
        rule: The JSON Schema keyword/validator that failed (e.g. ``required``,
            ``type``).
        message: A safe, diagnostic description that never contains the
            rejected instance value.
    """

    path: str
    rule: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {'path': self.path, 'rule': self.rule, 'message': self.message}


class MCPOutputSchemaError(Exception):
    """Raised when an MCP tool's structuredContent violates its outputSchema."""

    def __init__(
        self,
        tool_name: str,
        issues: list[OutputSchemaIssue | dict[str, str]],
        server_name: str = '',
    ):
        self.tool_name = tool_name
        self.server_name = server_name
        self.issues: list[OutputSchemaIssue] = [
            issue
            if isinstance(issue, OutputSchemaIssue)
            else OutputSchemaIssue(
                path=str(issue.get('path', '$')),
                rule=str(issue.get('rule', 'schema')),
                message=str(issue.get('message', 'schema validation failed')),
            )
            for issue in issues
        ]

        label = f'{server_name}/{tool_name}' if server_name else tool_name
        noun = 'issue' if len(self.issues) == 1 else 'issues'
        lines = [
            f"Error: MCP tool '{label}' returned structured content that does not match its "
            f'declared outputSchema ({len(self.issues)} validation {noun}). The invalid '
            'structured result was withheld from the model context; correct the tool output '
            'or retry the call with data that satisfies the schema:'
        ]
        for issue in self.issues[:_MAX_LISTED_ISSUES]:
            lines.append(f'- {issue.path} [{issue.rule}]: {issue.message}')
        if len(self.issues) > _MAX_LISTED_ISSUES:
            lines.append(f'- ... and {len(self.issues) - _MAX_LISTED_ISSUES} more issue(s)')
        super().__init__('\n'.join(lines))


def format_json_path(path: Any) -> str:
    """Render a jsonschema ``absolute_path`` deque as a JSON-path-like string."""
    if not path:
        return '$'
    rendered = '$'
    for part in path:
        if isinstance(part, int):
            rendered += f'[{part}]'
        elif _IDENTIFIER_PART.match(str(part)):
            rendered += f'.{part}'
        else:
            rendered += f'[{json.dumps(str(part), ensure_ascii=False)}]'
    return rendered


def safe_type_name(value: Any) -> str:
    """Map a runtime value to its JSON Schema type name (no value rendered)."""
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, int):
        return 'integer'
    if isinstance(value, float):
        return 'number'
    if isinstance(value, str):
        return 'string'
    if isinstance(value, list):
        return 'array'
    if isinstance(value, dict):
        return 'object'
    return type(value).__name__


def _compact_schema_value(value: Any, limit: int = _MAX_SCHEMA_FRAGMENT) -> str:
    """Render a schema-declared constraint value without echoing instance data."""
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        text = repr(value)
    if len(text) > limit:
        text = text[: limit - 1] + '…'
    return text


def _schema_type_label(validator_value: Any) -> str:
    if isinstance(validator_value, list):
        return ' or '.join(str(item) for item in validator_value)
    return str(validator_value)


def _quoted_names(message: str) -> list[str]:
    """Extract quoted field names from a jsonschema message.

    Only schema/property names appear in the messages we parse here (required
    and additional-property errors); the rejected *values* are never read.
    """
    names: list[str] = []
    for raw in _QUOTED_NAME.findall(message or ''):
        try:
            names.append(ast.literal_eval(f"'{raw}'"))
        except (ValueError, SyntaxError):
            names.append(raw)
    return names


def _required_diagnostic(error: Any, path: str) -> tuple[str, str]:
    """Diagnostic for a ``required`` failure, anchoring the path at the missing field."""
    absolute_path = tuple(getattr(error, 'absolute_path', ()))
    names = _quoted_names(getattr(error, 'message', '') or '')
    if names:
        missing_name = names[0]
        return format_json_path((*absolute_path, missing_name)), f'missing required field: {missing_name}'

    instance = getattr(error, 'instance', None)
    validator_value = getattr(error, 'validator_value', None)
    missing = [
        str(key)
        for key in validator_value
        if isinstance(instance, dict) and isinstance(validator_value, list) and key not in instance
    ]
    message = 'missing required field(s): ' + ', '.join(missing) if missing else 'required field is missing'
    return path, message


def _type_message(error: Any) -> str:
    return (
        f'expected type {_schema_type_label(getattr(error, "validator_value", None))}, '
        f'got {safe_type_name(getattr(error, "instance", None))}'
    )


def _enum_message(error: Any) -> str:
    return 'value is not allowed by the schema enum: ' + _compact_schema_value(getattr(error, 'validator_value', None))


def _const_message(error: Any) -> str:
    return 'value must equal the schema constant ' + _compact_schema_value(getattr(error, 'validator_value', None))


def _numeric_constraint_message(error: Any) -> str:
    rule = str(getattr(error, 'validator', 'constraint'))
    return f'value violates the {rule} constraint ({_compact_schema_value(getattr(error, "validator_value", None))})'


def _length_constraint_message(error: Any) -> str:
    rule = str(getattr(error, 'validator', 'length'))
    return f'length violates {rule} ({getattr(error, "validator_value", None)})'


def _pattern_message(error: Any) -> str:
    return 'string does not match the required pattern ' + _compact_schema_value(
        getattr(error, 'validator_value', None)
    )


def _unique_items_message(_error: Any) -> str:
    return 'array items must be unique'


def _property_count_message(error: Any) -> str:
    rule = str(getattr(error, 'validator', 'count'))
    return f'object property count violates {rule} ({getattr(error, "validator_value", None)})'


def _additional_properties_message(error: Any) -> str:
    names = _quoted_names(getattr(error, 'message', '') or '')
    return (
        'unexpected additional field(s) not declared in properties: ' + ', '.join(names)
        if names
        else 'additional properties are not allowed'
    )


def _unevaluated_properties_message(error: Any) -> str:
    names = _quoted_names(getattr(error, 'message', '') or '')
    return (
        'field(s) not evaluated by the schema: ' + ', '.join(names)
        if names
        else 'properties are not allowed by the schema'
    )


def _format_message(error: Any) -> str:
    return f"value does not match format '{getattr(error, 'validator_value', None)}'"


def _schema_composition_message(error: Any) -> str:
    # Container errors embed the instance in their default message; leaf errors
    # from iter_errors carry the concrete constraint diagnostics.
    rule = str(getattr(error, 'validator', 'schema'))
    return f'value does not satisfy the {rule} schema constraint'


def _not_message(_error: Any) -> str:
    return 'value must not match the negated schema'


def _dependency_message(error: Any) -> str:
    names = _quoted_names(getattr(error, 'message', '') or '')
    return 'conditional required field(s) missing: ' + ', '.join(names) if names else 'dependency constraint failed'


# Rule -> value-free message builder. Unknown rules fall back to a generic
# constraint message rather than forwarding jsonschema's default text, which
# may render repr(instance) and leak sensitive tool output.
_RULE_MESSAGES: dict[str, Any] = {
    'type': _type_message,
    'enum': _enum_message,
    'const': _const_message,
    'minimum': _numeric_constraint_message,
    'maximum': _numeric_constraint_message,
    'exclusiveMinimum': _numeric_constraint_message,
    'exclusiveMaximum': _numeric_constraint_message,
    'multipleOf': _numeric_constraint_message,
    'minLength': _length_constraint_message,
    'maxLength': _length_constraint_message,
    'minItems': _length_constraint_message,
    'maxItems': _length_constraint_message,
    'pattern': _pattern_message,
    'uniqueItems': _unique_items_message,
    'minProperties': _property_count_message,
    'maxProperties': _property_count_message,
    'additionalProperties': _additional_properties_message,
    'unevaluatedProperties': _unevaluated_properties_message,
    'format': _format_message,
    'anyOf': _schema_composition_message,
    'oneOf': _schema_composition_message,
    'allOf': _schema_composition_message,
    'not': _not_message,
    'dependentRequired': _dependency_message,
    'dependencies': _dependency_message,
}


def _describe_error(error: Any) -> OutputSchemaIssue:
    """Convert one jsonschema ValidationError into a value-free issue."""
    path = format_json_path(getattr(error, 'absolute_path', ()))
    rule = str(getattr(error, 'validator', None) or 'schema')

    if rule == 'required':
        path, message = _required_diagnostic(error, path)
    else:
        builder = _RULE_MESSAGES.get(rule)
        message = builder(error) if builder is not None else f"value violates schema constraint '{rule}'"

    return OutputSchemaIssue(path=path, rule=rule, message=message)


def collect_output_schema_issues(schema: Any, value: Any) -> list[OutputSchemaIssue]:
    """Validate ``value`` against a JSON Schema and return safe issues.

    Returns an empty list when the value conforms.  A schema that cannot be
    compiled or evaluated (e.g. an unresolvable external ``$ref`` — server
    supplied references are never fetched) is reported as a single
    ``invalid_schema`` issue rather than raising into the connection layer.
    """
    if not isinstance(schema, dict):
        return [
            OutputSchemaIssue(
                path='$',
                rule='invalid_schema',
                message='tool outputSchema must be a JSON Schema object',
            )
        ]

    try:
        # An empty registry keeps server-supplied $ref URLs from being fetched;
        # internal $defs references still resolve inside the root schema.
        validator = Draft202012Validator(
            schema,
            format_checker=FormatChecker(),
            registry=Registry(),
        )
        errors = list(validator.iter_errors(value))
    except Exception as exc:  # SchemaError / RefResolutionError / ...
        log.warning(
            'MCP outputSchema could not be evaluated (%s): %s',
            type(exc).__name__,
            str(exc)[:200],
        )
        return [
            OutputSchemaIssue(
                path='$',
                rule='invalid_schema',
                message=f'outputSchema is invalid or unresolvable ({type(exc).__name__})',
            )
        ]

    issues: list[OutputSchemaIssue] = []
    seen: set[tuple[str, str, str]] = set()
    for error in errors:
        issue = _describe_error(error)
        key = (issue.path, issue.rule, issue.message)
        if key in seen:
            continue
        seen.add(key)
        issues.append(issue)
    return issues


def validate_structured_output(
    tool_name: str,
    schema: Any,
    value: Any,
    server_name: str = '',
) -> None:
    """Raise :class:`MCPOutputSchemaError` when ``value`` fails ``schema``."""
    issues = collect_output_schema_issues(schema, value)
    if issues:
        raise MCPOutputSchemaError(tool_name, issues, server_name=server_name)


# Compatibility alias for callers that refer to the check by its action.
MCPOutputValidationError = MCPOutputSchemaError

"""Optional structured-output contract for title and follow-up generation.

Background title/follow-up tasks have always asked the model for a JSON
envelope in the prompt and recovered it with first-``{``/last-``}`` extraction.
Smaller task models sometimes answer with prose, markdown fences or a
malformed envelope, which made the legacy parsers discard the whole result;
for titles, an unvalidated ``title`` field could even be the raw JSON block
itself and show up verbatim in the chat title.

This module adds an *optional* contract on top of that text path:

* :func:`build_response_format` emits an OpenAI-style
  ``response_format={"type": "json_schema", ...}`` for connections that
  advertise structured-output support. The existing payload converter turns
  that shape into Ollama's root ``format`` JSON schema;
* :func:`parse_title_output` and :func:`parse_follow_ups_output` validate every
  decoded value by **type**, **length** and **count** and return only
  UI-safe strings (or ``None``/``[]``);
* the legacy tolerant text extraction (surrounding prose, code fences,
  single-quoted/Python-literal JSON, bare arrays) is preserved as the fallback
  for connections that do not support the contract;
* :func:`response_should_fallback_without_contract` decides when a schema
  request is rejected (an explicit schema error or any provider 400/422), so
  the task router can retry once without ``response_format`` on the text path.

The module intentionally depends only on the Python standard library so the
contract can be unit-tested against recorded responses without the full
backend dependency tree.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

# ---------------------------------------------------------------------------
# Validation bounds. These match the limits already enforced by the legacy
# follow-up parser (each suggestion <= 400 chars, at most 5) and the short-title
# guidance used by the default title prompt / UI fallbacks.
# ---------------------------------------------------------------------------

TITLE_TASK = 'title'
FOLLOW_UPS_TASK = 'follow_ups'
TASK_NAMES = (TITLE_TASK, FOLLOW_UPS_TASK)

TITLE_MIN_LENGTH = 1
TITLE_MAX_LENGTH = 100

FOLLOW_UP_MIN_COUNT = 1
FOLLOW_UP_MAX_COUNT = 5
FOLLOW_UP_ITEM_MIN_LENGTH = 1
FOLLOW_UP_ITEM_MAX_LENGTH = 400

# Capability signals accepted from a model's
# ``info.meta.capabilities`` mapping or a connection's ``api_config``.
STRUCTURED_OUTPUT_CAPABILITY_KEYS = (
    'structured_output',
    'structured_outputs',
    'json_schema',
    'response_format_json_schema',
)

# Markers used to recognise a provider rejecting the schema request. The
# parameter name and a rejection phrase must both appear so unrelated 400s
# (e.g. a bad message) do not trigger a second generation.
_UNSUPPORTED_ERROR_PHRASES = (
    'not support',
    'unsupported',
    'unknown parameter',
    'unrecognized',
    'unexpected parameter',
    'invalid parameter',
    'invalid value',
    'does not support',
    "doesn't support",
    'not allowed',
)
_STRUCTURED_PARAM_MARKERS = ('response_format', 'json_schema', 'structured output', 'structured-output')

_WHITESPACE_RE = re.compile(r'\s+')
_WRAPPING_QUOTES = (('"', '"'), ('“', '”'), ("'", "'"), ('‘', '’'), ('「', '」'))


# ---------------------------------------------------------------------------
# JSON schema contract
# ---------------------------------------------------------------------------

TITLE_JSON_SCHEMA: dict[str, Any] = {
    'type': 'object',
    'properties': {
        'title': {
            'type': 'string',
            'minLength': TITLE_MIN_LENGTH,
            'maxLength': TITLE_MAX_LENGTH,
        }
    },
    'required': ['title'],
    'additionalProperties': False,
}

FOLLOW_UPS_JSON_SCHEMA: dict[str, Any] = {
    'type': 'object',
    'properties': {
        'follow_ups': {
            'type': 'array',
            'items': {
                'type': 'string',
                'minLength': FOLLOW_UP_ITEM_MIN_LENGTH,
                'maxLength': FOLLOW_UP_ITEM_MAX_LENGTH,
            },
            'minItems': FOLLOW_UP_MIN_COUNT,
            'maxItems': FOLLOW_UP_MAX_COUNT,
        }
    },
    'required': ['follow_ups'],
    'additionalProperties': False,
}

_TASK_CONTRACTS: dict[str, dict[str, Any]] = {
    TITLE_TASK: {
        'name': 'open_webui_title_generation',
        'output_key': 'title',
        'schema': TITLE_JSON_SCHEMA,
    },
    FOLLOW_UPS_TASK: {
        'name': 'open_webui_follow_up_generation',
        'output_key': 'follow_ups',
        'schema': FOLLOW_UPS_JSON_SCHEMA,
    },
}


def get_task_contract(task: str) -> dict[str, Any] | None:
    """Return the contract descriptor for ``task``, or ``None`` if unknown."""
    return _TASK_CONTRACTS.get(task)


def task_json_schema(task: str) -> dict[str, Any] | None:
    """The raw JSON Schema (also accepted directly as Ollama's ``format``)."""
    contract = get_task_contract(task)
    return dict(contract['schema']) if contract else None


def build_response_format(task: str) -> dict[str, Any] | None:
    """Build the OpenAI Chat Completions ``response_format`` value for ``task``.

    Returns ``None`` for tasks without a contract. The shape is understood by
    OpenAI-compatible providers and converted to Ollama's ``format`` schema by
    :func:`open_webui.utils.payload.convert_chat_completions_payload_to_ollama`.
    """
    contract = get_task_contract(task)
    if contract is None:
        return None
    return {
        'type': 'json_schema',
        'json_schema': {
            'name': contract['name'],
            'schema': dict(contract['schema']),
            'strict': True,
        },
    }


# ---------------------------------------------------------------------------
# Capability detection
# ---------------------------------------------------------------------------


def _capability_override(capabilities: Any) -> bool | None:
    """Read an explicit structured-output capability flag.

    Returns ``True``/``False`` when a known flag is present (the most specific
    signal wins), otherwise ``None`` to let provider defaults decide.
    """
    if not isinstance(capabilities, dict):
        return None
    for key in STRUCTURED_OUTPUT_CAPABILITY_KEYS:
        if key in capabilities:
            value = capabilities[key]
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.strip().lower() in ('1', 'true', 'yes', 'on', 'supported')
            if isinstance(value, (int, float)):
                return bool(value)
    return None


def _config_capability_flag(api_config: Any) -> bool | None:
    if not isinstance(api_config, dict):
        return None
    for key in STRUCTURED_OUTPUT_CAPABILITY_KEYS:
        if key in api_config:
            value = api_config[key]
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.strip().lower() in ('1', 'true', 'yes', 'on', 'supported')
            if isinstance(value, (int, float)):
                return bool(value)
    # Connection presets may name the provider family.
    provider = str(api_config.get('provider') or '').strip().lower()
    if provider in ('ollama', 'openai', 'azure', 'azure_openai', 'azure-openai'):
        return True
    return None


def connection_supports_structured_output(
    model: dict[str, Any] | None = None,
    *,
    api_config: dict[str, Any] | None = None,
    base_url: str | None = None,
) -> bool:
    """Decide whether the connection serving ``model`` should receive a schema.

    Resolution order (first explicit signal wins):

    1. Per-model ``info.meta.capabilities.structured_output*`` override, set
       by an admin via model defaults/metadata;
    2. Per-connection ``api_config`` flag or known provider preset;
    3. Provider-family defaults: native Ollama and official OpenAI/Azure
       endpoints support JSON Schema structured outputs;
    4. Conservative ``False`` — the request then uses the existing text path.

    A false positive is still safe: callers retry without ``response_format``
    when the provider rejects it, and the validating parsers handle prose.
    """
    model = model if isinstance(model, dict) else {}
    meta = (model.get('info') or {}).get('meta') if isinstance(model.get('info'), dict) else None

    override = _capability_override(meta.get('capabilities') if isinstance(meta, dict) else None)
    if override is not None:
        return override

    config = api_config if isinstance(api_config, dict) else model.get('api_config')
    config_flag = _config_capability_flag(config)
    if config_flag is not None:
        return config_flag

    url = str(base_url or model.get('base_url') or '').lower()
    owned_by = str(model.get('owned_by') or '').strip().lower()
    provider = str(model.get('provider') or (config or {}).get('provider') or '').strip().lower()

    if owned_by == 'ollama' or provider == 'ollama':
        return True
    if provider in ('openai', 'azure', 'azure_openai', 'azure-openai'):
        return True
    if 'api.openai.com' in url or '.openai.azure.com' in url:
        return True
    return False


def structured_contract_enabled(config_value: Any, *, env_default: bool = True) -> bool:
    """Interpret the ``task.structured_output.enable`` config value.

    Missing/``None`` falls back to the environment default (``True``), so
    deployments with only the old config rows keep the new contract available
    whenever the connection supports it.
    """
    if config_value is None:
        return env_default
    if isinstance(config_value, bool):
        return config_value
    if isinstance(config_value, (int, float)):
        return bool(config_value)
    text = str(config_value).strip().lower()
    if text in ('', 'default', 'auto'):
        return env_default
    return text in ('1', 'true', 'yes', 'on', 'enabled')


def task_contract_response_format(
    task: str,
    model: dict[str, Any] | None = None,
    *,
    enabled: Any = True,
    env_default: bool = True,
    api_config: dict[str, Any] | None = None,
    base_url: str | None = None,
) -> dict[str, Any] | None:
    """Return the ``response_format`` to attach to a task request, or ``None``.

    Combines the global switch, the task contract and the connection capability
    gate. This is the single decision point used by the task endpoints.
    """
    if not structured_contract_enabled(enabled, env_default=env_default):
        return None
    response_format = build_response_format(task)
    if response_format is None:
        return None
    if not connection_supports_structured_output(model, api_config=api_config, base_url=base_url):
        return None
    return response_format


# ---------------------------------------------------------------------------
# Tolerant extraction and validation
# ---------------------------------------------------------------------------


def _loads_lenient(text: str) -> Any:
    """Parse JSON, falling back to Python-literal syntax (single quotes etc.)."""
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None


def extract_json_payload(content: Any) -> Any:
    """Extract the first JSON object/array embedded in model output.

    Handles raw JSON, markdown fences and prose around the payload (the legacy
    ``first-``/``last-`` brace slicing), plus single-quoted variants. Returns
    ``None`` when no parseable payload is present.
    """
    if isinstance(content, (dict, list)):
        return content
    if not isinstance(content, str):
        return None

    candidates: list[str] = []
    brace_start, brace_end = content.find('{'), content.rfind('}')
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(content[brace_start : brace_end + 1])
    bracket_start, bracket_end = content.find('['), content.rfind(']')
    if bracket_start != -1 and bracket_end > bracket_start:
        candidates.append(content[bracket_start : bracket_end + 1])

    for candidate in candidates:
        parsed = _loads_lenient(candidate)
        if isinstance(parsed, (dict, list)):
            return parsed
    return None


def looks_like_json_block(value: str) -> bool:
    """True when ``value`` is itself a JSON object/array block.

    Used to guarantee a nested/envelope string can never be presented as a
    chat title or suggestion.
    """
    if not isinstance(value, str):
        return False
    text = value.strip()
    if len(text) < 2 or text[0] not in '{[' or text[-1] not in '}]':
        return False
    return isinstance(_loads_lenient(text), (dict, list))


def _strip_wrapping_quotes(title: str) -> str:
    for opening, closing in _WRAPPING_QUOTES:
        if len(title) >= 2 and title[0] == opening and title[-1] == closing:
            return title[1:-1].strip()
    return title


def normalize_title(value: Any, *, max_length: int = TITLE_MAX_LENGTH) -> str | None:
    """Validate and clean a single title value.

    Returns the cleaned title when it is a non-empty string within the length
    bound and is not itself a raw JSON block; otherwise ``None``.
    """
    # ``bool`` is a subclass of ``int``, but it is never a valid title.
    if isinstance(value, bool) or not isinstance(value, str):
        return None
    title = _WHITESPACE_RE.sub(' ', value).strip()
    title = _strip_wrapping_quotes(title)
    if not title or len(title) < TITLE_MIN_LENGTH:
        return None
    if len(title) > max_length:
        return None
    if looks_like_json_block(title):
        return None
    return title


def parse_title_output(content: Any) -> str | None:
    """Parse a title generation response into a UI-safe title.

    Accepts the documented envelope (``{"title": "..."}``) embedded in prose or
    fences. Structural/type/length failures and nested raw JSON blocks yield
    ``None`` so callers can apply their safe title fallback (existing title or
    first user message) instead of displaying raw model/JSON text.
    """
    payload = extract_json_payload(content)
    if not isinstance(payload, dict):
        return None
    return normalize_title(payload.get('title'))


def normalize_follow_ups(value: Any, *, max_count: int = FOLLOW_UP_MAX_COUNT) -> list[str]:
    """Validate and clean a follow-up list by type, per-item length and count.

    Non-string items are dropped (not coerced), blank/over-long/JSON-block
    items are dropped, duplicates are removed after stripping, and the result
    is capped at ``max_count``.
    """
    if isinstance(value, bool) or not isinstance(value, list):
        return []

    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        if isinstance(item, bool) or not isinstance(item, str):
            continue
        suggestion = item.strip()
        if len(suggestion) < FOLLOW_UP_ITEM_MIN_LENGTH:
            continue
        if len(suggestion) > FOLLOW_UP_ITEM_MAX_LENGTH:
            continue
        if looks_like_json_block(suggestion):
            continue
        if suggestion in seen:
            continue
        seen.add(suggestion)
        result.append(suggestion)
        if len(result) >= max_count:
            break
    return result


def parse_follow_ups_output(content: Any, max_count: int = FOLLOW_UP_MAX_COUNT) -> list[str]:
    """Parse a follow-up generation response into UI-ready suggestion strings.

    Handles ``{"follow_ups": [...]}`` (the contract envelope), a bare JSON
    array of strings, and envelopes surrounded by prose/fences. Any failure
    returns ``[]`` — the UI simply renders no suggestion chips rather than a
    broken or raw-JSON result.
    """
    payload = extract_json_payload(content)
    if isinstance(payload, dict):
        suggestions = payload.get('follow_ups')
    elif isinstance(payload, list):
        suggestions = payload
    else:
        return []
    return normalize_follow_ups(suggestions, max_count=max_count)


# ---------------------------------------------------------------------------
# Provider rejection handling (connections that do not support the contract)
# ---------------------------------------------------------------------------


def is_unsupported_structured_output_error(status: Any, body: Any) -> bool:
    """Detect a provider error saying ``response_format``/JSON schema is unsupported.

    ``body`` may be a parsed JSON object, a string or a Starlette response-like
    object is handled by :func:`response_is_unsupported_contract_error`.
    """
    try:
        status_code = int(status)
    except (TypeError, ValueError):
        return False
    if status_code not in (400, 404, 422):
        return False

    if isinstance(body, (dict, list)):
        try:
            text = json.dumps(body, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(body)
    elif isinstance(body, bytes):
        text = body.decode('utf-8', errors='replace')
    else:
        text = str(body or '')

    lowered = text.lower()
    if not any(marker in lowered for marker in _STRUCTURED_PARAM_MARKERS):
        return False
    return any(phrase in lowered for phrase in _UNSUPPORTED_ERROR_PHRASES)


def response_is_unsupported_contract_error(response: Any) -> bool:
    """Inspect a returned upstream response for a schema-capability rejection.

    Handles :class:`starlette.responses.JSONResponse`/``Response`` objects
    (the OpenAI/Ollama routers return error responses directly) and plain dicts
    carrying an ``error``/``detail`` body.
    """
    # Starlette Response exposes status_code and a rendered body.
    status_code = getattr(response, 'status_code', None)
    body = getattr(response, 'body', None)
    if status_code is not None and body is not None:
        if isinstance(body, bytes):
            try:
                parsed = json.loads(body.decode('utf-8'))
            except (ValueError, UnicodeDecodeError):
                parsed = body.decode('utf-8', errors='replace')
        else:
            parsed = body
        return is_unsupported_structured_output_error(status_code, parsed)

    if isinstance(response, dict):
        error = response.get('error')
        detail = response.get('detail')
        candidate = error if error is not None else detail
        if isinstance(candidate, dict):
            status = candidate.get('status_code') or candidate.get('code') or 400
            return is_unsupported_structured_output_error(status, candidate)
        if isinstance(candidate, str):
            return is_unsupported_structured_output_error(400, candidate)
    return False


def response_should_fallback_without_contract(response: Any) -> bool:
    """Decide whether a schema-attached task call should retry on the text path.

    The precise case is a provider message naming ``response_format`` /
    JSON schema as unsupported. We also treat any provider ``400``/``422``
    error response as a contract rejection: the schema is the only request
    addition, and a single schema-free retry is the safe fallback for servers
    (for example older Ollama builds) that reject the schema with wording the
    marker detector does not recognise.
    """
    if response_is_unsupported_contract_error(response):
        return True
    status_code = getattr(response, 'status_code', None)
    try:
        return int(status_code) in (400, 422)
    except (TypeError, ValueError):
        return False


def without_response_format(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``payload`` with the structured contract removed."""
    return {key: value for key, value in payload.items() if key != 'response_format'}

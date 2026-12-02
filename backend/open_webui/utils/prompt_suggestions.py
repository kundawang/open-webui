"""Opening-question (starter prompt) suggestions for custom assistants.

The feature is deliberately split into small, testable pieces:

* :func:`build_suggestion_messages` builds the only prompt sent to the task
  model — the author's current system instructions plus a small, capped
  context envelope (name/description/locale). No chat history, other models'
  prompts or settings ever leave the editor.
* :func:`parse_suggestions` turns a fixed/structured model response into at
  most ``MAX_SUGGESTIONS`` normalized items.
* :func:`dedupe_suggestions` removes semantic duplicates (normalized text).
* :func:`redact_credentials` masks obvious credential echoes, including
  secret spans that originated in the instructions themselves.
* preview tokens (:func:`issue_preview_token` / :func:`read_preview_token`)
  bind a preview to the assistant revision it was generated from, so an old
  preview can never be confirmed after another author edits the instructions
  or the caller loses write access.

The model call itself goes through :func:`call_task_model_completion`, which
is the single patch seam for acceptance scenarios that use a fixed model
response.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import unicodedata
from typing import Any, Awaitable, Callable

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from open_webui.env import WEBUI_SECRET_KEY

log = logging.getLogger(__name__)

#: Hard cap on suggestions returned by one preview / accepted by one confirm.
MAX_SUGGESTIONS = 5

#: The instruction sent to the model is capped (data minimization + cost).
MAX_INSTRUCTION_CHARS = 12_000
#: Each free-form context field is capped individually.
MAX_CONTEXT_FIELD_CHARS = 500
MAX_CONTEXT_TOTAL_CHARS = 2_000
#: Per-suggestion content/title length caps for stored data.
MAX_CONTENT_CHARS = 500
MAX_TITLE_CHARS = 120

#: Preview tokens remain valid for at most this long. The authoritative
#: freshness guard is the bound model revision/hash, not this expiry.
PREVIEW_TOKEN_MAX_AGE = 24 * 60 * 60
PREVIEW_TOKEN_SALT = 'open-webui-model-suggestion-preview-v1'

REDACTION_PLACEHOLDER = '[REDACTED_CREDENTIAL]'


class SuggestionError(ValueError):
    """Base class for suggestion-preview failures."""


class SuggestionModelError(SuggestionError):
    """The configured task model failed or returned unusable output."""


class SuggestionPreviewError(SuggestionError):
    """A preview token is missing, malformed, expired or mismatched."""


# ---------------------------------------------------------------------------
# Credential redaction
# ---------------------------------------------------------------------------

# Order matters: longer/more specific patterns first.
_CREDENTIAL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----', re.DOTALL),
    # JWT (three base64url segments)
    re.compile(r'eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}'),
    # Provider API keys / tokens
    re.compile(r'sk-ant-[A-Za-z0-9_-]{12,}'),
    re.compile(r'sk-(?:proj-)?[A-Za-z0-9][A-Za-z0-9_-]{10,}'),
    re.compile(r'ghp_[A-Za-z0-9]{20,}'),
    re.compile(r'github_pat_[A-Za-z0-9_]{20,}'),
    re.compile(r'xox[baprs]-[A-Za-z0-9-]{10,}'),
    re.compile(r'AKIA[0-9A-Z]{16}'),
    re.compile(r'AIza[0-9A-Za-z_-]{20,}'),
    # Authorization: Bearer <token>
    re.compile(r'(?i)bearer\s+[A-Za-z0-9._\-]{16,}'),
    # key/value style secrets: api_key=..., "password": "...", token: ...
    re.compile(
        r'(?i)(?<![A-Za-z0-9_])'
        r'(api[_\-]?key|apikey|secret|client[_\-]?secret|access[_\-]?token|'
        r'refresh[_\-]?token|auth[_\-]?token|authorization|password|passwd|pwd|token)'
        r'(\s*[:=]\s*)(["\']?)([^\s"\',;}\])]{6,})\3'
    ),
]

#: Group index of the secret *value* in the key/value pattern above.
_KV_VALUE_GROUP = 4

_SECRET_LITERAL_MIN_LEN = 6


def _credential_spans(text: str) -> list[str]:
    """Return every obvious credential substring found in ``text``."""
    spans: list[str] = []
    trailing_punct = ' \t\r\n.,!?;:。，！？；：)\\]}"\''
    for pattern in _CREDENTIAL_PATTERNS:
        for match in pattern.finditer(text or ''):
            if pattern.groups >= _KV_VALUE_GROUP and match.lastindex and match.lastindex >= _KV_VALUE_GROUP:
                value = match.group(_KV_VALUE_GROUP)
                if value and len(value) >= _SECRET_LITERAL_MIN_LEN:
                    # Sentence punctuation is not part of the secret value.
                    spans.append(value.strip(trailing_punct))
            else:
                spans.append(match.group(0).strip(trailing_punct))
    return spans


def extract_secret_values(*texts: str | None) -> set[str]:
    """Collect secret-like literal values that may be echoed by the model.

    This is used to mask echoes of credentials that appeared in the author's
    own instructions/context even when they do not match a fixed provider
    key format (e.g. ``password=hunter2``).
    """
    values: set[str] = set()
    for text in texts:
        if not text:
            continue
        for span in _credential_spans(text):
            span = span.strip()
            if len(span) >= _SECRET_LITERAL_MIN_LEN:
                values.add(span)
    return values


def redact_credentials(text: str, known_secret_values: set[str] | list[str] | None = None) -> tuple[str, int]:
    """Mask obvious credentials in ``text``.

    Returns ``(redacted_text, redaction_count)``. ``known_secret_values`` are
    literal secrets sourced from the instructions/context and are masked
    wherever they are echoed.
    """
    if not isinstance(text, str) or not text:
        return text or '', 0

    redaction_count = 0
    result = text

    def _replace_pattern(match: re.Match[str]) -> str:
        nonlocal redaction_count
        redaction_count += 1
        if match.re.groups >= _KV_VALUE_GROUP and match.lastindex and match.lastindex >= _KV_VALUE_GROUP:
            # Preserve the key/separator/quote, mask only the value.
            return f'{match.group(1)}{match.group(2)}{match.group(3)}{REDACTION_PLACEHOLDER}{match.group(3)}'
        return REDACTION_PLACEHOLDER

    for pattern in _CREDENTIAL_PATTERNS:
        result = pattern.sub(_replace_pattern, result)

    # Mask exact echoes of secrets that originated in the input instructions.
    for secret in sorted(set(known_secret_values or []), key=len, reverse=True):
        if not secret or len(secret) < _SECRET_LITERAL_MIN_LEN:
            continue
        if secret in result:
            result = result.replace(secret, REDACTION_PLACEHOLDER)
            redaction_count += 1
        else:
            # Case-insensitive echo (keep the replacement stable).
            case_pattern = re.compile(re.escape(secret), re.IGNORECASE)
            if case_pattern.search(result):
                result = case_pattern.sub(REDACTION_PLACEHOLDER, result)
                redaction_count += 1

    return result, redaction_count


# ---------------------------------------------------------------------------
# Normalization / dedupe / parsing
# ---------------------------------------------------------------------------

def normalize_content_key(content: str) -> str:
    """Stable dedupe key: NFKC, trimmed, whitespace-collapsed, case-folded."""
    normalized = unicodedata.normalize('NFKC', content or '')
    normalized = re.sub(r'\s+', ' ', normalized).strip().casefold()
    return normalized


def _normalize_title(title: Any) -> list[str]:
    if isinstance(title, str):
        return [title.strip()[:MAX_TITLE_CHARS], '']
    if isinstance(title, (list, tuple)):
        parts = [str(part).strip()[:MAX_TITLE_CHARS] for part in title if part is not None]
        return [parts[0] if parts else '', parts[1] if len(parts) > 1 else '']
    if isinstance(title, dict):
        first = title.get('title') or title.get('label') or title.get('heading') or ''
        second = (
            title.get('subtitle')
            or title.get('detail')
            or title.get('description')
            or ''
        )
        return [str(first).strip()[:MAX_TITLE_CHARS], str(second).strip()[:MAX_TITLE_CHARS]]
    return ['', '']


def coerce_suggestion_item(raw: Any, secret_values: set[str] | None = None) -> dict[str, Any] | None:
    """Coerce one model-produced item into ``{content, title: [str, str]}``."""
    if isinstance(raw, str):
        content = raw.strip()
        title = ['', '']
    elif isinstance(raw, dict):
        content = (
            raw.get('content')
            or raw.get('prompt')
            or raw.get('question')
            or raw.get('opening_question')
            or raw.get('starter_prompt')
            or raw.get('text')
            or raw.get('query')
        )
        if not isinstance(content, str):
            return None
        content = content.strip()
        title = _normalize_title(raw.get('title') or raw.get('label') or raw.get('heading'))
        # Some structured responses nest the display text under ``title``.
        if not content and isinstance(raw.get('title'), str):
            content = raw['title'].strip()
    else:
        return None

    if not content:
        return None

    content = content[:MAX_CONTENT_CHARS]
    if secret_values:
        content, _ = redact_credentials(content, secret_values)
        title = [redact_credentials(part, secret_values)[0] for part in title]

    return {'content': content.strip(), 'title': title}


def dedupe_suggestions(
    items: list[dict[str, Any]],
    limit: int = MAX_SUGGESTIONS,
) -> list[dict[str, Any]]:
    """Deduplicate normalized items preserving first-seen order and cap."""
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        content = item.get('content')
        if not isinstance(content, str) or not content.strip():
            continue
        key = normalize_content_key(content)
        if not key or key in seen:
            continue
        seen.add(key)
        result.append({'content': content.strip(), 'title': _normalize_title(item.get('title'))})
        if len(result) >= limit:
            break
    return result


def parse_json_structured(raw: str) -> Any:
    """Parse a model string that may contain fences or surrounding prose."""
    text = (raw or '').strip()
    if not text:
        raise SuggestionModelError('Model returned an empty response.')

    # Strip ```json ... ``` fences.
    fenced = re.fullmatch(r'```(?:[a-zA-Z0-9_-]+)?\s*(.*?)\s*```', text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass

    # Locate the first balanced JSON array/object via raw_decode.
    for opener in ('[', '{'):
        start = text.find(opener)
        if start < 0:
            continue
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
            return value
        except (json.JSONDecodeError, ValueError):
            continue

    raise SuggestionModelError('Model response did not contain structured suggestion JSON.')


def extract_model_text(response: Any) -> str:
    """Extract the text content from an OpenAI-style completion response."""
    if response is None:
        return ''
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        # Our own JSON error envelopes / raw strings are handled by callers.
        choices = response.get('choices')
        if isinstance(choices, list) and choices:
            choice = choices[0] if isinstance(choices[0], dict) else {}
            message = choice.get('message')
            if isinstance(message, dict):
                content = message.get('content')
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts = []
                    for part in content:
                        if isinstance(part, dict) and part.get('type') in (None, 'text'):
                            text = part.get('text')
                            if isinstance(text, str):
                                parts.append(text)
                    return '\n'.join(parts)
            if isinstance(choice.get('text'), str):
                return choice['text']
        if isinstance(response.get('content'), str):
            return response['content']
        return json.dumps(response, ensure_ascii=False)
    # Duck-typed SDK response objects.
    choices = getattr(response, 'choices', None)
    if choices:
        first = choices[0]
        message = getattr(first, 'message', None)
        content = getattr(message, 'content', None) if message is not None else None
        if isinstance(content, str):
            return content
    return str(response)


_STRUCTURED_LIST_KEYS = (
    'suggestions',
    'opening_questions',
    'openingQuestions',
    'starter_prompts',
    'starterPrompts',
    'questions',
    'prompts',
    'items',
    'data',
)


def parse_suggestions(
    raw: Any,
    *,
    limit: int = MAX_SUGGESTIONS,
    secret_values: set[str] | None = None,
) -> list[dict[str, str | list[str]]]:
    """Parse, sanitize, dedupe and cap structured suggestions.

    Accepts a raw model string, an OpenAI completion dict, a JSON-decoded
    list, or a ``{"suggestions": [...]}`` object.
    """
    value = raw
    if isinstance(raw, dict) and ('choices' in raw or 'message' in raw):
        value = extract_model_text(raw)
    if isinstance(value, str):
        value = parse_json_structured(value)

    candidates: list[Any]
    if isinstance(value, list):
        candidates = value
    elif isinstance(value, dict):
        list_value = None
        for key in _STRUCTURED_LIST_KEYS:
            if isinstance(value.get(key), list):
                list_value = value[key]
                break
        if list_value is not None:
            candidates = list_value
        elif any(
            isinstance(value.get(key), str)
            for key in ('content', 'prompt', 'question', 'text', 'query', 'opening_question')
        ):
            candidates = [value]
        else:
            raise SuggestionModelError('Structured response has no suggestion list.')
    else:
        raise SuggestionModelError('Structured response must be a list or object.')

    items: list[dict[str, Any]] = []
    for candidate in candidates:
        item = coerce_suggestion_item(candidate, secret_values=secret_values)
        if item is not None:
            items.append(item)

    return dedupe_suggestions(items, limit=max(1, min(int(limit), MAX_SUGGESTIONS)))


def normalize_stored_suggestions(existing: Any) -> list[dict[str, Any]]:
    """Normalize persisted ``meta.suggestion_prompts`` to the canonical shape."""
    if not isinstance(existing, list):
        return []
    normalized: list[dict[str, Any]] = []
    for raw_item in existing:
        item = coerce_suggestion_item(raw_item)
        if item is not None:
            normalized.append(item)
    return normalized


def merge_suggestions(
    existing: Any,
    additions: list[dict[str, Any]],
) -> list[dict[str, str | list[str]]]:
    """Merge selected additions into stored suggestions, deduping by content."""
    merged = normalize_stored_suggestions(existing)
    seen = {normalize_content_key(item['content']) for item in merged}
    for addition in additions:
        item = coerce_suggestion_item(addition)
        if item is None:
            continue
        key = normalize_content_key(item['content'])
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(item)
    return merged


# ---------------------------------------------------------------------------
# Prompt construction (data minimization)
# ---------------------------------------------------------------------------

SUGGESTION_TASK_SYSTEM = (
    'You are a writing assistant for a custom AI assistant builder. '
    'You craft short, clickable opening questions (starter prompts) that help '
    'a visitor start a conversation with the assistant. '
    'Use only the provided system instructions and limited context; never use '
    'outside knowledge about the owner. Output strictly structured JSON and '
    'never include secrets, keys, tokens, passwords, or credential values.'
)


def _cap(text: str, limit: int) -> str:
    text = text or ''
    return text if len(text) <= limit else text[:limit].rstrip() + '…'


def build_suggestion_messages(
    instruction: str,
    context: dict[str, Any] | None = None,
    count: int = MAX_SUGGESTIONS,
    locale: str | None = None,
) -> list[dict[str, str]]:
    """Build the minimal message list sent to the configured task model."""
    context = context or {}
    context_lines: list[str] = []
    name = context.get('name')
    description = context.get('description')
    ctx_locale = context.get('locale') or locale
    if isinstance(name, str) and name.strip():
        context_lines.append(f'- Assistant name: {_cap(name.strip(), MAX_CONTEXT_FIELD_CHARS)}')
    if isinstance(description, str) and description.strip():
        context_lines.append(
            f'- Assistant description: {_cap(description.strip(), MAX_CONTEXT_FIELD_CHARS)}'
        )
    if isinstance(ctx_locale, str) and ctx_locale.strip():
        context_lines.append(f'- Suggested language/locale: {_cap(ctx_locale.strip(), 20)}')
    context_block = '\n'.join(context_lines) if context_lines else '- (no additional context)'

    count = max(1, min(int(count or MAX_SUGGESTIONS), MAX_SUGGESTIONS))
    language_hint = (
        'Match the language of the system instructions.'
        if not (isinstance(ctx_locale, str) and ctx_locale.strip())
        else f'Write the questions in locale {ctx_locale.strip()} when practical.'
    )

    user_content = f"""Produce exactly {count} opening questions for the assistant described below.

Requirements:
1. Each question must be self-contained, natural, and answerable from the assistant's instructions.
2. Keep each question concise (at most {MAX_CONTENT_CHARS // 4} characters); vary the intents.
3. {language_hint}
4. Never repeat, paraphrase, or echo any credential, API key, token, password, or secret found in the instructions.
5. Return ONLY a JSON object with this exact shape and no markdown fences or prose:
{{"suggestions":[{{"title":"short clickable label (optional)","subtitle":"short detail (optional)","content":"the full opening question"}}]}}
If a title is not useful, use an empty string for title and subtitle.

Assistant system instructions (the sole source of the assistant's behavior):
<<<
{_cap(instruction or '', MAX_INSTRUCTION_CHARS)}
>>>

Limited context (metadata only):
{_cap(context_block, MAX_CONTEXT_TOTAL_CHARS)}
"""
    return [
        {'role': 'system', 'content': SUGGESTION_TASK_SYSTEM},
        {'role': 'user', 'content': user_content},
    ]


# ---------------------------------------------------------------------------
# Preview tokens (revision binding)
# ---------------------------------------------------------------------------

def instruction_hash(text: str | None) -> str:
    return hashlib.sha256((text or '').encode('utf-8')).hexdigest()


_serializer: URLSafeTimedSerializer | None = None


def _preview_serializer() -> URLSafeTimedSerializer:
    global _serializer
    if _serializer is None:
        secret = WEBUI_SECRET_KEY or os.getenv('WEBUI_SECRET_KEY') or ''
        if not secret:
            # Deterministic fallback keeps in-process acceptance scenarios
            # working when the platform env did not set a secret; production
            # always provides WEBUI_SECRET_KEY.
            secret = 'open-webui-suggestion-preview-insecure-fallback'
        _serializer = URLSafeTimedSerializer(secret_key=secret, salt=PREVIEW_TOKEN_SALT)
    return _serializer


def issue_preview_token(
    *,
    model_id: str | None,
    instruction: str,
    stored_instruction: str | None,
    version_id: str | None,
) -> str:
    """Sign a preview token binding the suggestions to one revision."""
    payload = {
        'mid': model_id,
        'ver': version_id,
        'h': instruction_hash(instruction),
        'hs': instruction_hash(stored_instruction or ''),
    }
    return _preview_serializer().dumps(payload)


def read_preview_token(token: str) -> dict[str, Any]:
    """Validate and decode a preview token; raises :class:`SuggestionPreviewError`."""
    if not isinstance(token, str) or not token.strip():
        raise SuggestionPreviewError('Missing preview token.')
    try:
        payload = _preview_serializer().loads(token, max_age=PREVIEW_TOKEN_MAX_AGE)
    except SignatureExpired as exc:
        raise SuggestionPreviewError('This preview has expired. Generate a new preview.') from exc
    except BadSignature as exc:
        raise SuggestionPreviewError('Invalid preview token.') from exc
    if not isinstance(payload, dict) or 'mid' not in payload:
        raise SuggestionPreviewError('Invalid preview token payload.')
    return payload


# ---------------------------------------------------------------------------
# Task-model invocation seam + orchestration
# ---------------------------------------------------------------------------

ModelCaller = Callable[..., Awaitable[Any]]


async def call_task_model_completion(
    *,
    messages: list[dict[str, str]],
    model_id: str,
    request: Any = None,
    user: Any = None,
    task_model_params: dict[str, Any] | None = None,
) -> str:
    """Default production caller: invoke the configured task model.

    This is the single patch seam for acceptance tests that supply a fixed
    model response (monkeypatch
    ``open_webui.utils.prompt_suggestions.call_task_model_completion``).
    """
    from open_webui.utils.chat import generate_chat_completion

    payload: dict[str, Any] = {
        'model': model_id,
        'messages': messages,
        'stream': False,
        'metadata': {
            'task': 'model_suggestion_generation',
            'task_body': {'feature': 'opening_questions'},
        },
    }
    if isinstance(task_model_params, dict):
        for key in ('temperature', 'top_p', 'max_tokens', 'frequency_penalty', 'presence_penalty'):
            if key in task_model_params and task_model_params[key] is not None:
                payload[key] = task_model_params[key]

    response = await generate_chat_completion(request, form_data=payload, user=user)
    return extract_model_text(response)


async def generate_opening_suggestions(
    *,
    instruction: str,
    context: dict[str, Any] | None = None,
    count: int = MAX_SUGGESTIONS,
    model_id: str | None = None,
    request: Any = None,
    user: Any = None,
    task_model_params: dict[str, Any] | None = None,
    caller: ModelCaller | None = None,
) -> list[dict[str, str | list[str]]]:
    """Generate, parse, dedupe and redact opening-question suggestions.

    Never persists anything. Raises :class:`SuggestionModelError` when the
    model fails or its output cannot be parsed into suggestions.
    """
    instruction = (instruction or '').strip()
    if not instruction:
        raise SuggestionPreviewError('The assistant system instructions are empty.')

    count = max(1, min(int(count or MAX_SUGGESTIONS), MAX_SUGGESTIONS))
    secret_values = extract_secret_values(instruction, (context or {}).get('description'))
    messages = build_suggestion_messages(instruction, context, count)

    invoke = caller or call_task_model_completion
    try:
        raw = await invoke(
            messages=messages,
            model_id=model_id or '',
            request=request,
            user=user,
            task_model_params=task_model_params,
        )
    except SuggestionError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface as a controlled failure
        log.warning('opening-question suggestion model call failed: %s', exc, exc_info=True)
        raise SuggestionModelError('The configured task model failed to generate suggestions.') from exc

    return parse_suggestions(raw, limit=count, secret_values=secret_values)


def sanitize_selected(
    selected: Any,
    *,
    secret_values: set[str] | None = None,
    limit: int = MAX_SUGGESTIONS,
) -> list[dict[str, Any]]:
    """Normalize/redact/dedupe the items the author explicitly selected."""
    if not isinstance(selected, list):
        raise SuggestionPreviewError('Selection must be a list of suggestions.')
    items: list[dict[str, Any]] = []
    for raw in selected:
        item = coerce_suggestion_item(raw, secret_values=secret_values)
        if item is not None:
            items.append(item)
    result = dedupe_suggestions(items, limit=max(1, min(int(limit), MAX_SUGGESTIONS)))
    if not result:
        raise SuggestionPreviewError('No valid suggestions were selected.')
    return result

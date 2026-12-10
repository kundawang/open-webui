"""Recorded-response verification for the title/follow-up structured contract.

The recordings live in ``test/fixtures/task_contract/`` (manifest + raw HTTP
bodies) and cover the three response classes called out in the task:

* **compliant** — schema-enforced or default JSON envelopes;
* **malformed** — prose/fences around JSON, single-quoted JSON, wrong types,
  over-length values, count overflow, nested raw JSON blocks;
* **unsupported** — provider 400 rejecting ``response_format`` and plain prose
  answers from connections without the capability.

For every recording the tests assert the UI-usable result the parsers derive:
a clean title (or ``None`` so the caller applies its safe fallback), and a
sanitized suggestion list (never a raw JSON block, never a crash).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from open_webui.utils.task_contract import (
    FOLLOW_UP_ITEM_MAX_LENGTH,
    FOLLOW_UP_MAX_COUNT,
    TITLE_MAX_LENGTH,
    build_response_format,
    connection_supports_structured_output,
    is_unsupported_structured_output_error,
    normalize_follow_ups,
    normalize_title,
    parse_follow_ups_output,
    parse_title_output,
    response_is_unsupported_contract_error,
    response_should_fallback_without_contract,
    structured_contract_enabled,
    task_contract_response_format,
    without_response_format,
)
from starlette.responses import JSONResponse

FIXTURE_DIR = Path(__file__).resolve().parents[2] / 'test' / 'fixtures' / 'task_contract'
MANIFEST = json.loads((FIXTURE_DIR / 'manifest.json').read_text(encoding='utf-8'))
CASES = {case['id']: case for case in MANIFEST['cases']}


def load_body(case: dict) -> dict:
    return json.loads((FIXTURE_DIR / case['file']).read_text(encoding='utf-8'))


def message_content(body: dict) -> str:
    return body['choices'][0]['message'].get('content') or ''


# ---------------------------------------------------------------------------
# Recorded cases: titles
# ---------------------------------------------------------------------------

TITLE_PARSER_CASES = [
    'title-compliant-json',
    'title-compliant-structured',
    'title-malformed-prose-fence',
    'title-malformed-single-quotes',
    'title-malformed-wrong-type',
    'title-malformed-nested-json-block',
    'title-malformed-too-long',
    'title-unsupported-plain-prose',
    'title-text-fallback-after-retry',
]


@pytest.mark.parametrize('case_id', TITLE_PARSER_CASES)
def test_recorded_title_responses(case_id: str):
    case = CASES[case_id]
    body = load_body(case)
    result = parse_title_output(message_content(body))
    assert result == case['expect']['title'], case_id
    if case['expect'].get('must_not_render_raw_json'):
        assert result is None
        assert not (result and result.strip().startswith('{'))


def test_nested_raw_json_block_is_never_a_title():
    """The headline regression: a JSON block embedded as the title value is rejected."""
    from open_webui.utils.task_contract import looks_like_json_block

    case = CASES['title-malformed-nested-json-block']
    body = load_body(case)
    content = message_content(body)
    assert parse_title_output(content) is None
    # The recording itself is an outer envelope whose title value is another
    # raw JSON block; the validator must recognise and reject that nesting.
    outer = json.loads(content)
    assert looks_like_json_block(outer['title']) is True
    assert outer['title'].startswith('{"title"')


def test_title_validation_dimensions():
    assert normalize_title('  A Real Title  ') == 'A Real Title'
    assert normalize_title('Line\nBreak\tHere') == 'Line Break Here'
    assert normalize_title('"Quoted Title"') == 'Quoted Title'
    assert normalize_title('') is None
    assert normalize_title('   ') is None
    assert normalize_title(123) is None
    assert normalize_title(True) is None
    assert normalize_title({'title': 'x'}) is None
    assert normalize_title(['x']) is None
    assert normalize_title('x' * (TITLE_MAX_LENGTH + 1)) is None
    assert normalize_title('x' * TITLE_MAX_LENGTH) == 'x' * TITLE_MAX_LENGTH
    assert normalize_title('{"title": "raw block"}') is None


# ---------------------------------------------------------------------------
# Recorded cases: follow-ups
# ---------------------------------------------------------------------------

FOLLOWUP_PARSER_CASES = [
    'followups-compliant-json',
    'followups-compliant-structured',
    'followups-malformed-prose-around-json',
    'followups-malformed-mixed-items',
    'followups-malformed-count-and-length',
    'followups-unsupported-prose-only',
    'followups-text-fallback-after-retry',
]


@pytest.mark.parametrize('case_id', FOLLOWUP_PARSER_CASES)
def test_recorded_follow_up_responses(case_id: str):
    case = CASES[case_id]
    body = load_body(case)
    result = parse_follow_ups_output(message_content(body))
    assert result == case['expect']['follow_ups'], case_id


def test_count_and_length_validation_on_recording():
    case = CASES['followups-malformed-count-and-length']
    result = parse_follow_ups_output(message_content(load_body(case)))
    assert len(result) <= FOLLOW_UP_MAX_COUNT
    assert all(isinstance(item, str) and len(item) <= FOLLOW_UP_ITEM_MAX_LENGTH for item in result)
    assert len(set(result)) == len(result)
    assert result == [
        'Short valid suggestion A',
        'Short valid suggestion B',
        'duplicate me',
        'Item three',
        'Item four',
    ]


def test_follow_up_validation_drops_invalid_items_without_discarding_all():
    # The original failure mode: one bad item killed the entire result.
    cleaned = normalize_follow_ups(['good', 1, None, True, '', 'x' * 401, '{"follow_ups": ["nested"]}', 'good', 'kept'])
    assert cleaned == ['good', 'kept']
    assert normalize_follow_ups('not-a-list') == []
    assert normalize_follow_ups([1, 2, 3]) == []
    assert parse_follow_ups_output('not json at all') == []


# ---------------------------------------------------------------------------
# Unsupported connections: provider rejection detection + retry decision
# ---------------------------------------------------------------------------

UNSUPPORTED_ERROR_CASES = ['title-unsupported-provider-400', 'followups-unsupported-provider-400']


@pytest.mark.parametrize('case_id', UNSUPPORTED_ERROR_CASES)
def test_recorded_provider_rejection_is_detected(case_id: str):
    case = CASES[case_id]
    body = load_body(case)
    assert case['http_status'] == 400
    assert is_unsupported_structured_output_error(case['http_status'], body) is True

    response = JSONResponse(status_code=case['http_status'], content=body)
    assert response_is_unsupported_contract_error(response) is True

    # The recorded retry target is a normal text-path envelope that parses.
    retry_id = next(c['id'] for c in MANIFEST['cases'] if c['file'] == case['expect']['retry_file'])
    retry_case = CASES[retry_id]
    retry_body = load_body(retry_case)
    retry_content = message_content(retry_body)
    if retry_case['task'] == 'title':
        assert parse_title_output(retry_content) == retry_case['expect']['title']
    else:
        assert parse_follow_ups_output(retry_content) == retry_case['expect']['follow_ups']


def test_generic_provider_errors_are_not_misclassified():
    assert is_unsupported_structured_output_error(400, {'error': {'message': 'Invalid messages array'}}) is False
    assert is_unsupported_structured_output_error(500, {'error': {'message': 'response_format boom'}}) is False
    assert is_unsupported_structured_output_error(200, {'ok': True}) is False
    assert response_is_unsupported_contract_error({'choices': []}) is False
    assert without_response_format({'model': 'm', 'response_format': {'type': 'json_schema'}, 'x': 1}) == {
        'model': 'm',
        'x': 1,
    }


def test_broad_fallback_decision_covers_generic_4xx_contract_rejection():
    # Precise marker detection stays strict...
    generic_400 = JSONResponse(status_code=400, content={'error': {'message': 'invalid format value'}})
    assert response_is_unsupported_contract_error(generic_400) is False
    # ...but the orchestrator retries once on any provider 400/422 while a
    # contract was attached (older Ollama-style format rejections included).
    assert response_should_fallback_without_contract(generic_400) is True
    assert response_should_fallback_without_contract(JSONResponse(status_code=422, content={'error': {}})) is True
    assert response_should_fallback_without_contract(JSONResponse(status_code=500, content={'error': {}})) is False
    assert response_should_fallback_without_contract({'choices': [{'message': {'content': '{}'}}]}) is False
    precise = JSONResponse(
        status_code=400,
        content={'error': {'message': "Unknown parameter: 'response_format'."}},
    )
    assert response_should_fallback_without_contract(precise) is True


# ---------------------------------------------------------------------------
# Contract request shape and capability gate
# ---------------------------------------------------------------------------


def test_schema_contract_shapes():
    title_rf = build_response_format('title')
    assert title_rf['type'] == 'json_schema'
    js = title_rf['json_schema']
    assert js['name'] == 'open_webui_title_generation'
    assert js['strict'] is True
    assert js['schema']['properties']['title']['type'] == 'string'
    assert js['schema']['required'] == ['title']
    assert js['schema']['additionalProperties'] is False

    fu_rf = build_response_format('follow_ups')
    fu_schema = fu_rf['json_schema']['schema']
    assert fu_schema['properties']['follow_ups']['items']['maxLength'] == 400
    assert fu_schema['properties']['follow_ups']['maxItems'] == 5
    assert build_response_format('tags') is None


def test_capability_gate():
    # Native families default to capable.
    assert connection_supports_structured_output({'owned_by': 'ollama'}) is True
    assert connection_supports_structured_output({'owned_by': 'openai', 'provider': 'openai'}) is True
    assert connection_supports_structured_output({'owned_by': 'openai'}, base_url='https://api.openai.com/v1') is True
    assert (
        connection_supports_structured_output({'owned_by': 'openai'}, base_url='https://my-proxy.example.com/v1')
        is False
    )
    # Unknown external connections stay on the text path unless explicitly flagged.
    assert connection_supports_structured_output({'owned_by': 'openai', 'connection_type': 'external'}) is False
    # Explicit per-model override wins over provider defaults.
    assert (
        connection_supports_structured_output(
            {'owned_by': 'ollama', 'info': {'meta': {'capabilities': {'structured_output': False}}}}
        )
        is False
    )
    assert connection_supports_structured_output({'owned_by': 'openai'}, api_config={'structured_output': True}) is True
    assert connection_supports_structured_output(None) is False


def test_global_switch_composes_with_capability_gate():
    model = {'owned_by': 'ollama'}
    assert task_contract_response_format('title', model, enabled=True) is not None
    assert task_contract_response_format('title', model, enabled=False) is None
    assert task_contract_response_format('title', model, enabled=None) is not None  # env default on
    assert task_contract_response_format('title', model, enabled='false') is None
    assert task_contract_response_format('follow_ups', {'owned_by': 'openai'}) is None  # not capable
    assert structured_contract_enabled(None) is True
    assert structured_contract_enabled(None, env_default=False) is False


def test_ollama_payload_conversion_uses_schema_as_format():
    """The existing OpenAI→Ollama converter maps the contract to root ``format``."""
    from open_webui.utils.payload import convert_chat_completions_payload_to_ollama

    rf = build_response_format('follow_ups')
    ollama_payload = convert_chat_completions_payload_to_ollama(
        {
            'model': 'task-model',
            'messages': [{'role': 'user', 'content': 'hi'}],
            'stream': False,
            'response_format': rf,
        }
    )
    assert ollama_payload['format'] == rf['json_schema']['schema']
    assert ollama_payload['model'] == 'task-model'


# ---------------------------------------------------------------------------
# Compatibility with the existing task.py entry points
# ---------------------------------------------------------------------------


def test_task_module_entry_points_delegate_to_contract():
    from open_webui.utils.task import parse_follow_ups, parse_title

    assert parse_title('{"title": "Via task module"}') == 'Via task module'
    assert parse_title('{"title": 9}') is None
    assert parse_follow_ups('{"follow_ups": ["a", 1, "b"]}') == ['a', 'b']
    # Old signature/default behaviour: non-string input is safe.
    assert parse_follow_ups(None) == []
    assert parse_follow_ups('{"follow_ups": ["1", "2", "3", "4", "5", "6"]}') == ['1', '2', '3', '4', '5']


def test_all_recordings_match_through_production_entry_points():
    """The exact functions middleware calls must yield the manifest's UI results."""
    from open_webui.utils.task import parse_follow_ups, parse_title

    for case in MANIFEST['cases']:
        if case['http_status'] != 200:
            continue
        content = message_content(load_body(case))
        if case['task'] == 'title':
            assert parse_title(content) == case['expect'].get('title'), case['id']
        else:
            assert parse_follow_ups(content) == case['expect'].get('follow_ups', []), case['id']

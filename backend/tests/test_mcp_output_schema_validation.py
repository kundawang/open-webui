"""End-to-end coverage for MCP ``outputSchema`` validation at the connection layer.

A local mock MCP service (real Streamable HTTP transport served by uvicorn on
an ephemeral port, built with the installed ``mcp`` SDK) advertises tools with
and without ``outputSchema`` and returns controlled ``CallToolResult`` payloads.
The real ``open_webui.utils.mcp.client.MCPClient`` connects to it exactly like
the application does.

Covered scenarios (as required by the task):

* a valid structured object passes validation and reaches the model context;
* an object missing required fields is blocked with a tool/field diagnostic;
* an erroneous result (wrong types / values that must not be echoed) is blocked
  and the error never contains the sensitive instance value;
* tools without a declared schema stay fully compatible (structured and text);
* plain text and image content blocks pass through unchanged;
* multi-content-block results (prose + mirrored JSON + image) work and the
  validated structured payload is not duplicated/dropped;
* MCP App tools keep the raw result in ``MCPAppResult.embed['result']`` for the
  UI while the model context only receives the safe validation diagnostic.

The pure validator is also exercised directly so the sanitization rules are
pinned down without the network stack.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

# The backend package reads these at import time (open_webui.env rejects an
# empty WEBUI_SECRET_KEY when auth is enabled); set them before importing it.
os.environ.setdefault('WEBUI_SECRET_KEY', 'pytest-mcp-output-schema-secret')
os.environ.setdefault('USE_SLIM_DOCKER', 'true')

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from open_webui.utils.mcp.output_validation import (  # noqa: E402
    MCPOutputSchemaError,
    collect_output_schema_issues,
)

pytest.importorskip('mcp')

import uvicorn  # noqa: E402
from mcp.server import Server  # noqa: E402
from mcp.types import (  # noqa: E402
    CallToolRequestParams,
    CallToolResult,
    ImageContent,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
)
from open_webui.utils.mcp.apps import MCPAppResult  # noqa: E402
from open_webui.utils.mcp.client import MCPClient  # noqa: E402

# A tiny valid 1x1 PNG, used to prove image blocks survive validation plumbing.
PNG_1X1_B64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='

# Sentinel "secret" that only exists inside an invalid structured value; every
# diagnostic must keep it out of the model-facing error text.
SECRET_SENTINEL = 'sk-SUPERSECRET-LEAK-9f8e7d6c'
APP_SECRET_SENTINEL = 'sk-APP-RAW-SECRET-aa11bb22'


def text_block(payload: object) -> TextContent:
    return TextContent(type='text', text=json.dumps(payload, sort_keys=True))


# ---------------------------------------------------------------------------
# Mock MCP service definition
# ---------------------------------------------------------------------------

VALID_USER_SCHEMA = {
    'type': 'object',
    'required': ['id', 'name'],
    'properties': {
        'id': {'type': 'string'},
        'name': {'type': 'string'},
        'tags': {'type': 'array', 'items': {'type': 'string'}},
    },
}

MISSING_FIELDS_SCHEMA = {
    'type': 'object',
    'required': ['id', 'email', 'score'],
    'properties': {
        'id': {'type': 'string'},
        'email': {'type': 'string'},
        'score': {'type': 'integer'},
    },
}

BAD_TYPES_SCHEMA = {
    'type': 'object',
    'required': ['api_key', 'count'],
    'properties': {
        'api_key': {'type': 'integer'},
        'count': {'type': 'integer'},
    },
}

APP_INVALID_SCHEMA = {
    'type': 'object',
    'required': ['id', 'email', 'score'],
    'properties': {
        'id': {'type': 'string'},
        'email': {'type': 'string'},
        'score': {'type': 'integer'},
    },
}


async def respond_valid_user(params: CallToolRequestParams) -> CallToolResult:
    payload = {'id': 't-1', 'name': 'Ada Lovelace', 'tags': ['analytics', 'mcp']}
    return CallToolResult(
        content=[text_block(payload)],
        structured_content=payload,
    )


async def respond_missing_fields(params: CallToolRequestParams) -> CallToolResult:
    payload = {'id': 't-2'}  # email and score are required but absent
    return CallToolResult(
        content=[text_block(payload)],
        structured_content=payload,
    )


async def respond_bad_types(params: CallToolRequestParams) -> CallToolResult:
    # The secret is an invalid value for an integer field; jsonschema's default
    # message would repr() it, so the sanitizer must not forward that.
    payload = {'api_key': SECRET_SENTINEL, 'count': 'not-an-integer'}
    return CallToolResult(
        content=[text_block(payload)],
        structured_content=payload,
    )


async def respond_text_only(params: CallToolRequestParams) -> CallToolResult:
    return CallToolResult(content=[TextContent(type='text', text='plain text result, no schema')])


async def respond_structured_no_schema(params: CallToolRequestParams) -> CallToolResult:
    payload = {'anything': [1, 2, {'nested': True}]}
    # Deliberately no matching text block: the client appends the serialized
    # structured JSON for the model.
    return CallToolResult(
        content=[TextContent(type='text', text='here is some unstructured prose')],
        structured_content=payload,
    )


async def respond_image(params: CallToolRequestParams) -> CallToolResult:
    return CallToolResult(
        content=[
            TextContent(type='text', text='image generated successfully'),
            ImageContent(type='image', data=PNG_1X1_B64, mimeType='image/png'),
        ]
    )


async def respond_multi_block(params: CallToolRequestParams) -> CallToolResult:
    payload = {'id': 't-3', 'name': 'Multi Block', 'tags': ['a']}
    return CallToolResult(
        content=[
            TextContent(type='text', text='First: a human-readable summary line.'),
            text_block(payload),
            ImageContent(type='image', data=PNG_1X1_B64, mimeType='image/png'),
        ],
        structured_content=payload,
    )


async def respond_app_valid(params: CallToolRequestParams) -> CallToolResult:
    payload = {'id': 'app-ok', 'name': 'App User', 'tags': ['ui']}
    return CallToolResult(
        content=[text_block(payload)],
        structured_content=payload,
    )


async def respond_app_invalid(params: CallToolRequestParams) -> CallToolResult:
    # Raw result (for the app UI) intentionally keeps the secret-bearing extra
    # field and the bad score; only the model context is filtered.
    payload = {
        'id': 'app-bad',
        'score': 'needs-an-integer',
        'api_key': APP_SECRET_SENTINEL,
    }
    return CallToolResult(
        content=[text_block(payload)],
        structured_content=payload,
    )


async def respond_server_error(params: CallToolRequestParams) -> CallToolResult:
    # The MCP error channel: isError=True with diagnostic text and no structured
    # content. The connection layer must keep its existing error behaviour.
    return CallToolResult(
        content=[TextContent(type='text', text='tool failure: the upstream widget crashed')],
        is_error=True,
    )


# name -> (Tool construction kwargs, responder)
MOCK_TOOLS: list[tuple[dict, object]] = [
    (
        {
            'name': 'valid_user',
            'description': 'Returns a valid user object matching outputSchema.',
            'input_schema': {'type': 'object', 'properties': {}},
            'output_schema': VALID_USER_SCHEMA,
        },
        respond_valid_user,
    ),
    (
        {
            'name': 'missing_fields',
            'description': 'Declares required fields but returns only id.',
            'input_schema': {'type': 'object', 'properties': {}},
            'output_schema': MISSING_FIELDS_SCHEMA,
        },
        respond_missing_fields,
    ),
    (
        {
            'name': 'bad_types',
            'description': 'Returns values with wrong types, including a secret-looking string.',
            'input_schema': {'type': 'object', 'properties': {}},
            'output_schema': BAD_TYPES_SCHEMA,
        },
        respond_bad_types,
    ),
    (
        {
            'name': 'server_error_tool',
            'description': 'Returns an MCP isError result with plain diagnostic text.',
            'input_schema': {'type': 'object', 'properties': {}},
        },
        respond_server_error,
    ),
    (
        {
            'name': 'text_only_tool',
            'description': 'No outputSchema; plain text result.',
            'input_schema': {'type': 'object', 'properties': {}},
        },
        respond_text_only,
    ),
    (
        {
            'name': 'structured_no_schema',
            'description': 'No outputSchema; structuredContent without a matching text block.',
            'input_schema': {'type': 'object', 'properties': {}},
        },
        respond_structured_no_schema,
    ),
    (
        {
            'name': 'image_tool',
            'description': 'No outputSchema; text plus image content blocks.',
            'input_schema': {'type': 'object', 'properties': {}},
        },
        respond_image,
    ),
    (
        {
            'name': 'multi_block',
            'description': 'Valid schema; prose + mirrored JSON text + image blocks.',
            'input_schema': {'type': 'object', 'properties': {}},
            'output_schema': VALID_USER_SCHEMA,
        },
        respond_multi_block,
    ),
    (
        {
            'name': 'app_valid',
            'description': 'MCP App tool with a valid structured result.',
            'input_schema': {'type': 'object', 'properties': {}},
            'output_schema': VALID_USER_SCHEMA,
            'meta': {'ui': {'resourceUri': 'ui://mock-app/valid.html'}},
        },
        respond_app_valid,
    ),
    (
        {
            'name': 'app_invalid',
            'description': 'MCP App tool whose structured result fails outputSchema.',
            'input_schema': {'type': 'object', 'properties': {}},
            'output_schema': APP_INVALID_SCHEMA,
            'meta': {'ui': {'resourceUri': 'ui://mock-app/invalid.html'}},
        },
        respond_app_invalid,
    ),
]


class MockMCPService:
    """Run the mock MCP server over real streamable HTTP on 127.0.0.1:ephemeral."""

    def __init__(self) -> None:
        self.base_url: str | None = None
        self._uvicorn: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> MockMCPService:
        tools = [Tool(**spec) for spec, _ in MOCK_TOOLS]
        responders = {spec['name']: responder for spec, responder in MOCK_TOOLS}

        async def list_tools(_ctx, _params: PaginatedRequestParams) -> ListToolsResult:
            return ListToolsResult(tools=tools)

        async def call_tool(_ctx, params: CallToolRequestParams) -> CallToolResult:
            responder = responders.get(params.name)
            if responder is None:
                return CallToolResult(
                    content=[TextContent(type='text', text=f'unknown mock tool {params.name}')],
                    is_error=True,
                )
            return await responder(params)

        server = Server(name='mock-output-schema', version='1.0.0')
        server.add_request_handler('tools/list', PaginatedRequestParams, list_tools)
        server.add_request_handler('tools/call', CallToolRequestParams, call_tool)
        app = server.streamable_http_app(streamable_http_path='/mcp')

        config = uvicorn.Config(app, host='127.0.0.1', port=0, log_level='error')
        uv_server = uvicorn.Server(config)
        self._uvicorn = uv_server
        self._thread = threading.Thread(target=uv_server.run, name='mock-mcp-http', daemon=True)
        self._thread.start()

        deadline = time.time() + 30
        while not getattr(uv_server, 'started', False) and time.time() < deadline:
            time.sleep(0.02)
        if not getattr(uv_server, 'started', False) or not uv_server.servers:
            raise RuntimeError('Mock MCP server did not start in time')
        port = uv_server.servers[0].sockets[0].getsockname()[1]
        self.base_url = f'http://127.0.0.1:{port}/mcp'
        return self

    def stop(self) -> None:
        if self._uvicorn is not None:
            self._uvicorn.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=10)


@pytest.fixture(scope='module')
def mock_mcp() -> object:
    service = MockMCPService().start()
    try:
        yield service
    finally:
        service.stop()


async def _call_via_client(base_url: str, tool_name: str, arguments: dict | None = None):
    client = MCPClient(server_name='mock-srv')
    try:
        await client.connect(base_url)
        specs = await client.list_tool_specs()
        assert tool_name in client.tool_definitions
        result = await client.call_tool(tool_name, arguments or {})
        return client, specs, result
    finally:
        await client.disconnect()


# ---------------------------------------------------------------------------
# Pure validator unit tests
# ---------------------------------------------------------------------------


def test_valid_object_produces_no_issues():
    issues = collect_output_schema_issues(
        VALID_USER_SCHEMA,
        {'id': 'u1', 'name': 'Ada', 'tags': ['a', 'b']},
    )
    assert issues == []


def test_missing_required_fields_report_paths_and_names():
    issues = collect_output_schema_issues(MISSING_FIELDS_SCHEMA, {'id': 't-2'})
    paths = {issue.path for issue in issues}
    assert '$.email' in paths
    assert '$.score' in paths
    assert all(issue.rule == 'required' for issue in issues)

    error = MCPOutputSchemaError('missing_fields', issues, server_name='mock-srv')
    message = str(error)
    assert 'missing_fields' in message
    assert 'mock-srv/missing_fields' in message
    assert 'email' in message and 'score' in message


def test_type_errors_are_diagnostic_but_value_free():
    issues = collect_output_schema_issues(BAD_TYPES_SCHEMA, {'api_key': SECRET_SENTINEL, 'count': 'x'})
    by_path = {issue.path: issue for issue in issues}
    assert by_path['$.api_key'].rule == 'type'
    assert 'integer' in by_path['$.api_key'].message
    assert 'string' in by_path['$.api_key'].message
    assert by_path['$.count'].rule == 'type'

    error = MCPOutputSchemaError('bad_types', issues)
    rendered = str(error)
    assert 'bad_types' in rendered
    assert SECRET_SENTINEL not in rendered
    for issue in issues:
        assert SECRET_SENTINEL not in issue.message
        assert SECRET_SENTINEL not in issue.path
        assert SECRET_SENTINEL not in json.dumps(issue.to_dict())


def test_enum_and_nested_errors_do_not_echo_values():
    schema = {
        'type': 'object',
        'properties': {
            'choice': {'enum': ['a', 'b']},
            'nested': {'type': 'object', 'properties': {'level': {'type': 'integer'}}},
        },
    }
    secret = 'secret-enum-value-ZZZ'
    issues = collect_output_schema_issues(schema, {'choice': secret, 'nested': {'level': 'nope'}})
    rules = {(i.path, i.rule) for i in issues}
    assert ('$.choice', 'enum') in rules
    assert ('$.nested.level', 'type') in rules
    message = str(MCPOutputSchemaError('enum_tool', issues))
    assert secret not in message
    assert "'a'" in message or 'b' in message  # schema-declared allowed values may be shown


def test_non_dict_schema_is_reported_safely():
    issues = collect_output_schema_issues('not-a-schema', {'x': 1})  # type: ignore[arg-type]
    assert len(issues) == 1
    assert issues[0].rule == 'invalid_schema'


# ---------------------------------------------------------------------------
# Local mock MCP service end-to-end tests
# ---------------------------------------------------------------------------


def test_mock_server_advertises_output_schemas(mock_mcp):
    async def scenario():
        client = MCPClient(server_name='mock-srv')
        try:
            await client.connect(mock_mcp.base_url)
            specs = await client.list_tool_specs()
            spec_by_name = {spec['name']: spec for spec in specs}
            # tool_specs keep only the input parameters for the model-facing
            # function definition...
            assert set(spec_by_name) >= {
                'valid_user',
                'missing_fields',
                'bad_types',
                'text_only_tool',
                'image_tool',
                'multi_block',
                'app_valid',
                'app_invalid',
            }
            # ...while the full dumped definitions (with outputSchema + _meta)
            # remain on the client for result validation.
            assert client.tool_definitions['valid_user']['outputSchema']['required'] == ['id', 'name']
            assert client.tool_definitions['app_invalid']['_meta']['ui']['resourceUri'].startswith('ui://')
            assert 'outputSchema' not in spec_by_name['valid_user']
        finally:
            await client.disconnect()

    asyncio.run(scenario())


def test_valid_object_passes_to_model_context(mock_mcp):
    async def scenario():
        _client, _specs, result = await _call_via_client(mock_mcp.base_url, 'valid_user')
        assert isinstance(result, list)
        texts = [block['text'] for block in result if block.get('type') == 'text']
        assert any('Ada Lovelace' in text for text in texts)
        # The mirrored JSON block is returned as-is (no synthesized duplicate).
        assert len(result) == 1

    asyncio.run(scenario())


def test_missing_required_fields_blocks_context_with_diagnostic(mock_mcp):
    async def scenario():
        with pytest.raises(MCPOutputSchemaError) as exc_info:
            await _call_via_client(mock_mcp.base_url, 'missing_fields')
        error = exc_info.value
        assert error.tool_name == 'missing_fields'
        assert error.server_name == 'mock-srv'
        paths = {issue.path for issue in error.issues}
        assert '$.email' in paths
        assert '$.score' in paths
        message = str(error)
        assert 'missing_fields' in message
        assert 'email' in message and 'score' in message

    asyncio.run(scenario())


def test_wrong_types_block_and_never_leak_secret(mock_mcp):
    async def scenario():
        # The raw result (available to the connection layer / app channel)
        # genuinely contains the sentinel...
        client = MCPClient(server_name='mock-srv')
        try:
            await client.connect(mock_mcp.base_url)
            await client.list_tool_specs()  # production setup always lists before calls
            raw = await client.call_tool_raw('bad_types', {})
            assert SECRET_SENTINEL in json.dumps(raw)

            # ...but the model-facing call raises a value-free diagnostic.
            with pytest.raises(MCPOutputSchemaError) as exc_info:
                await client.call_tool('bad_types', {})
            message = str(exc_info.value)
            assert 'bad_types' in message
            assert SECRET_SENTINEL not in message
            assert 'not-an-integer' not in message
            for issue in exc_info.value.issues:
                assert SECRET_SENTINEL not in issue.message
        finally:
            await client.disconnect()

    asyncio.run(scenario())


def test_server_is_error_result_keeps_existing_error_behavior(mock_mcp):
    async def scenario():
        # An MCP isError result raises the joined text exactly as before this
        # change; schema validation must not mask or replace the channel error.
        with pytest.raises(Exception, match='upstream widget crashed'):
            await _call_via_client(mock_mcp.base_url, 'server_error_tool')

    asyncio.run(scenario())


def test_tool_without_schema_text_result_is_compatible(mock_mcp):
    async def scenario():
        _client, _specs, result = await _call_via_client(mock_mcp.base_url, 'text_only_tool')
        assert result == [{'type': 'text', 'text': 'plain text result, no schema'}]

    asyncio.run(scenario())


def test_tool_without_schema_structured_result_is_compatible(mock_mcp):
    async def scenario():
        _client, _specs, result = await _call_via_client(mock_mcp.base_url, 'structured_no_schema')
        assert isinstance(result, list)
        assert any(block.get('type') == 'text' and 'anything' in block.get('text', '') for block in result)
        # The serialized structured object is present in the model context.
        joined = json.dumps(result)
        assert 'nested' in joined and 'true' in joined

    asyncio.run(scenario())


def test_image_content_block_passes_through(mock_mcp):
    async def scenario():
        _client, _specs, result = await _call_via_client(mock_mcp.base_url, 'image_tool')
        images = [block for block in result if block.get('type') == 'image']
        assert len(images) == 1
        assert images[0]['mimeType'] == 'image/png'
        assert images[0]['data'] == PNG_1X1_B64
        assert any(block.get('type') == 'text' for block in result)

    asyncio.run(scenario())


def test_multi_content_blocks_with_valid_schema(mock_mcp):
    async def scenario():
        _client, _specs, result = await _call_via_client(mock_mcp.base_url, 'multi_block')
        types = [block.get('type') for block in result]
        assert types.count('text') == 2
        assert types.count('image') == 1
        # The prose block is preserved alongside the mirrored JSON and image.
        assert any('human-readable summary' in block.get('text', '') for block in result if block.get('type') == 'text')
        assert any('Multi Block' in block.get('text', '') for block in result if block.get('type') == 'text')
        image = next(block for block in result if block.get('type') == 'image')
        assert image['data'] == PNG_1X1_B64

    asyncio.run(scenario())


def test_mcp_app_valid_keeps_raw_and_context(mock_mcp):
    async def scenario():
        _client, _specs, result = await _call_via_client(mock_mcp.base_url, 'app_valid')
        assert isinstance(result, MCPAppResult)
        assert result.embed['type'] == 'mcp_app'
        assert result.embed['server_id'] == 'mock-srv'
        assert result.embed['tool_name'] == 'app_valid'
        assert len(result.embed['binding']) == 64
        # Original raw result untouched for the UI.
        assert result.embed['result']['structuredContent'] == {
            'id': 'app-ok',
            'name': 'App User',
            'tags': ['ui'],
        }
        # Model context carries the normalized, validated content.
        context_text = json.dumps(result.context)
        assert 'App User' in context_text

    asyncio.run(scenario())


def test_mcp_app_invalid_keeps_raw_for_ui_but_filters_model_context(mock_mcp):
    async def scenario():
        _client, _specs, result = await _call_via_client(mock_mcp.base_url, 'app_invalid')
        assert isinstance(result, MCPAppResult)

        # The MCP App UI still receives the complete original result, including
        # the invalid structuredContent and its secret-bearing field.
        raw_structured = result.embed['result']['structuredContent']
        assert raw_structured['api_key'] == APP_SECRET_SENTINEL
        assert raw_structured['score'] == 'needs-an-integer'

        # The model context is replaced by the sanitized validation diagnostic:
        # no invalid payload, no secret value.
        assert len(result.context) == 1
        context_block = result.context[0]
        assert context_block['type'] == 'text'
        context_text = context_block['text']
        assert 'app_invalid' in context_text
        assert '$.email' in context_text
        assert '$.score' in context_text
        assert APP_SECRET_SENTINEL not in context_text
        assert 'needs-an-integer' not in context_text

    asyncio.run(scenario())


def test_validation_error_survives_middleware_style_error_wrapping(mock_mcp):
    """The middleware catches callable exceptions and serializes {'error': str(e)}.

    Pin the model-facing envelope the chat pipeline builds from the raised
    validation error so the diagnostic (and only the diagnostic) reaches the
    model as a tool error.
    """

    async def scenario():
        try:
            await _call_via_client(mock_mcp.base_url, 'bad_types')
        except MCPOutputSchemaError as exc:
            envelope = json.dumps({'error': str(exc)}, separators=(',', ':'), ensure_ascii=False)
            assert 'bad_types' in envelope
            assert SECRET_SENTINEL not in envelope
            assert 'outputSchema' in envelope
        else:  # pragma: no cover - the server fixture must trigger the error
            raise AssertionError('expected MCPOutputSchemaError for bad_types')

    asyncio.run(scenario())

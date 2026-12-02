"""Recorded-replay verification for BOOL switches in ComfyUI workflows.

The scenario (from the task): a ComfyUI edit workflow has a BOOL input
(``7``, a ``PrimitiveNode`` boolean titled "use_reference") that gates a
reference ``LoadImage`` branch (node ``5``). Open WebUI's node mapping now
declares ``type: 'bool'`` and threads the switch through the submission path.

These tests replay the *recorded* ComfyUI graph
(``fixtures/comfyui/reference_workflow.json``) and the *recorded* request
bodies (``request_{false,default,true}.json``) against a localhost mock
ComfyUI server and check the three things the task calls out:

1. the BOOL node in the outgoing ``/prompt`` body is a real JSON boolean with
   the right state -- including the string ``"false"`` (never truthy);
2. the number of ``/api/upload/image`` calls (0 for the closed branch, 1 when
   the reference branch runs; no placeholder upload);
3. the images ComfyUI returned (history ``SaveImage`` output -> ``/view``)
   come back through the submission path.

The existing text/image mappings and config normalization are covered as
regressions.
"""

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from aiohttp import web
from open_webui.utils.images.comfyui import (
    ComfyUIEditImageForm,
    ComfyUINodeInput,
    ComfyUIWorkflow,
    _apply_workflow_nodes,
    coerce_bool_switch,
    comfyui_edit_image,
)
from open_webui.utils.images.connections import _workflow_nodes, normalize_image_connection

TESTS_DIR = Path(__file__).parent
FIXTURES_DIR = TESTS_DIR / 'fixtures' / 'comfyui'

# 1x1 PNG, served by the mock /view and embedded in the recorded request bodies.
PNG_B64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='
PNG_BYTES = base64.b64decode(PNG_B64)

BOOL_NODE_ID = '7'
IMAGE_NODE_ID = '5'
PROMPT_NODE_ID = '6'
OUTPUT_NODE_ID = '11'


def load_fixture(name: str):
    return json.loads((FIXTURES_DIR / name).read_text(encoding='utf-8'))


def recorded_workflow_text() -> str:
    return (FIXTURES_DIR / 'reference_workflow.json').read_text(encoding='utf-8')


def edit_node_declarations() -> list[dict]:
    """The admin-declared node mapping for the recorded edit connection."""
    return [
        {'type': 'prompt', 'key': 'text', 'node_ids': [PROMPT_NODE_ID]},
        {'type': 'image', 'key': 'image', 'node_ids': [IMAGE_NODE_ID]},
        {'type': 'bool', 'key': 'value', 'node_ids': [BOOL_NODE_ID]},
    ]


class MockComfyServer:
    """Records ComfyUI HTTP/WS traffic and replays the recorded success history."""

    def __init__(self):
        self.runner: web.AppRunner | None = None
        self.site: web.TCPSite | None = None
        self.base_url = ''
        self.prompts: list[dict] = []
        self.prompt_id = ''
        self.upload_count = 0
        self.uploaded_filenames: list[str | None] = []
        self.view_hits = 0
        self.history_requests: list[str] = []

    async def start(self) -> 'MockComfyServer':
        app = web.Application()
        app.router.add_post('/prompt', self._handle_prompt)
        app.router.add_get('/ws', self._handle_ws)
        app.router.add_post('/api/upload/image', self._handle_upload)
        app.router.add_get('/history/{prompt_id}', self._handle_history)
        app.router.add_get('/view', self._handle_view)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, '127.0.0.1', 0)
        await self.site.start()
        port = self.site._server.sockets[0].getsockname()[1]  # type: ignore[attr-defined]
        self.base_url = f'http://127.0.0.1:{port}'
        return self

    async def stop(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()
            self.runner = None

    async def _handle_prompt(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.prompts.append(body)
        self.prompt_id = f'recorded-pid-{len(self.prompts)}'
        return web.json_response({'prompt_id': self.prompt_id, 'number': len(self.prompts), 'node_errors': {}})

    async def _handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        # ComfyUI broadcasts "execution finished" for our prompt.
        await ws.send_json({'type': 'executing', 'data': {'node': None, 'prompt_id': self.prompt_id}})
        await asyncio_sleep(0.05)
        await ws.close()
        return ws

    async def _handle_upload(self, request: web.Request) -> web.Response:
        reader = await request.multipart()
        image_filename = None
        async for part in reader:
            if part.name == 'image':
                image_filename = part.filename
                await part.read()
        self.upload_count += 1
        self.uploaded_filenames.append(image_filename)
        return web.json_response({'name': f'ref_upload_{self.upload_count}.png', 'subfolder': '', 'type': 'input'})

    async def _handle_history(self, request: web.Request) -> web.Response:
        pid = request.match_info['prompt_id']
        self.history_requests.append(pid)
        return web.json_response(
            {
                pid: {
                    'outputs': {
                        OUTPUT_NODE_ID: {
                            'images': [
                                {
                                    'filename': 'ComfyUI_bool_reference_00001_.png',
                                    'subfolder': '',
                                    'type': 'output',
                                }
                            ]
                        }
                    },
                    'status': {'status_str': 'success', 'completed': True, 'messages': []},
                }
            }
        )

    async def _handle_view(self, request: web.Request) -> web.Response:
        self.view_hits += 1
        return web.Response(body=PNG_BYTES, content_type='image/png')


# Small indirection so the WS handler stays import-friendly.
async def asyncio_sleep(delay: float) -> None:
    import asyncio

    await asyncio.sleep(delay)


@pytest_asyncio.fixture
async def mock_comfy():
    server = await MockComfyServer().start()
    try:
        yield server
    finally:
        await server.stop()


@pytest_asyncio.fixture(autouse=True)
async def _close_shared_session_pool():
    # The submission code uses the process-wide aiohttp session pool; close it
    # after each test so the loop / connector state does not leak.
    yield
    from open_webui.utils import session_pool

    await session_pool.close_session()


# ---------------------------------------------------------------------------
# Pure mapping / coercion unit tests (no server)
# ---------------------------------------------------------------------------


def test_coerce_bool_switch_is_strict_about_strings():
    assert coerce_bool_switch(True) is True
    assert coerce_bool_switch(False) is False
    assert coerce_bool_switch(None) is None
    assert coerce_bool_switch('') is None
    assert coerce_bool_switch('   ') is None
    # The core trap: Python truthiness would make bool("false") == True.
    assert coerce_bool_switch('false') is False
    assert coerce_bool_switch('FALSE') is False
    assert coerce_bool_switch('False') is False
    assert coerce_bool_switch('0') is False
    assert coerce_bool_switch('no') is False
    assert coerce_bool_switch('off') is False
    assert coerce_bool_switch('true') is True
    assert coerce_bool_switch('True') is True
    assert coerce_bool_switch('1') is True
    assert coerce_bool_switch('yes') is True
    assert coerce_bool_switch('on') is True
    assert coerce_bool_switch(0) is False
    assert coerce_bool_switch(1) is True
    with pytest.raises(ValueError):
        coerce_bool_switch('maybe')
    with pytest.raises(ValueError):
        coerce_bool_switch('truthy-ish')


@pytest.mark.parametrize(
    'bools,declared_value,expected',
    [
        # User explicitly says false, even as the recorded string "false".
        ({BOOL_NODE_ID: 'false'}, None, False),
        ({BOOL_NODE_ID: False}, None, False),
        # User explicitly says true.
        ({BOOL_NODE_ID: True}, None, True),
        ({'value': 'true'}, None, True),
        # Request omits the switch and the declaration sets a configured default.
        (None, 'false', False),
        (None, True, True),
        # Request omits and the declaration has no value -> graph default kept.
        (None, None, True),  # recorded graph node 7 ships with value=true
    ],
)
def test_apply_bool_node_handles_false_default_and_explicit_true(bools, declared_value, expected):
    graph = load_fixture('reference_workflow.json')
    nodes = [ComfyUINodeInput(type='bool', key='value', node_ids=[BOOL_NODE_ID], value=declared_value)]
    payload = ComfyUIEditImageForm(
        workflow=ComfyUIWorkflow(workflow=json.dumps(graph), nodes=nodes),
        image=[],
        prompt='p',
        bools=bools,
    )
    workflow = json.loads(json.dumps(graph))  # deep copy
    _apply_workflow_nodes(workflow, nodes, None, payload)
    written = workflow[BOOL_NODE_ID]['inputs']['value']
    assert written is expected
    assert isinstance(written, bool)


def test_apply_bool_node_writes_to_every_declared_node_id():
    graph = {
        '7': {'class_type': 'PrimitiveNode', 'inputs': {'value': True}},
        '77': {'class_type': 'PrimitiveNode', 'inputs': {'value': True}},
    }
    nodes = [ComfyUINodeInput(type='bool', key='value', node_ids=['7', '77'])]
    payload = ComfyUIEditImageForm(
        workflow=ComfyUIWorkflow(workflow='{}', nodes=nodes),
        image=[],
        prompt='p',
        bools={'7': False},
    )
    _apply_workflow_nodes(graph, nodes, None, payload)
    assert graph['7']['inputs']['value'] is False
    assert graph['77']['inputs']['value'] is False


def test_existing_text_and_image_mappings_still_apply_alongside_bool():
    graph = load_fixture('reference_workflow.json')
    nodes = [ComfyUINodeInput(**n) for n in edit_node_declarations()]
    payload = ComfyUIEditImageForm(
        workflow=ComfyUIWorkflow(workflow=recorded_workflow_text(), nodes=nodes),
        image=['uploaded-ref.png'],
        prompt='A brand new edit prompt',
        bools={BOOL_NODE_ID: True},
    )
    _apply_workflow_nodes(graph, nodes, 'recorded-checkpoint', payload)
    # Text mapping unchanged.
    assert graph[PROMPT_NODE_ID]['inputs']['text'] == 'A brand new edit prompt'
    # Image mapping binds the uploaded ComfyUI filename.
    assert graph[IMAGE_NODE_ID]['inputs']['image'] == 'uploaded-ref.png'
    # Bool mapping is a real boolean.
    assert graph[BOOL_NODE_ID]['inputs']['value'] is True
    # Model mapping path is untouched (this declaration has no model row here).


def test_workflow_node_normalization_preserves_bool_value():
    normalized = _workflow_nodes(
        [
            {'type': 'bool', 'key': 'use_reference', 'node_ids': '7,8', 'value': 'false'},
            {'type': 'bool', 'key': 'value', 'node_ids': ['9'], 'value': ''},
            {'type': 'prompt', 'key': 'text', 'node_ids': ['6']},
        ]
    )
    assert normalized[0] == {
        'type': 'bool',
        'key': 'use_reference',
        'node_ids': ['7', '8'],
        'value': 'false',
    }
    # Empty switch value is dropped so the graph default survives.
    assert 'value' not in normalized[1]
    assert 'value' not in normalized[2]


def test_normalize_image_connection_round_trips_bool_declaration():
    connection = normalize_image_connection(
        {
            'type': 'comfyui',
            'url': 'http://127.0.0.1:8188/',
            'config': {
                'edit_workflow': recorded_workflow_text(),
                'edit_nodes': edit_node_declarations()
                + [{'type': 'bool', 'key': 'use_reference', 'node_ids': ['7'], 'value': 'true'}],
            },
        }
    )
    assert connection['url'] == 'http://127.0.0.1:8188'
    bool_nodes = [n for n in connection['config']['edit_nodes'] if n['type'] == 'bool']
    assert any(n.get('value') == 'true' and n['key'] == 'use_reference' for n in bool_nodes)


# ---------------------------------------------------------------------------
# End-to-end replay through the router submission path (image_edits)
# ---------------------------------------------------------------------------


CASES = [
    # recorded body, expected BOOL in /prompt, expected upload count,
    # expected value left on the LoadImage node afterwards.
    ('request_false.json', False, 0, 'reference_input.png'),
    ('request_default.json', True, 1, 'ref_upload_1.png'),
    ('request_true.json', True, 1, 'ref_upload_1.png'),
]


@pytest.mark.asyncio
@pytest.mark.parametrize('body_file,expected_bool,expected_uploads,expected_image', CASES)
async def test_recorded_requests_drive_bool_node_uploads_and_images(
    mock_comfy, monkeypatch, body_file, expected_bool, expected_uploads, expected_image
):
    # The router-level replay needs the full backend dependency chain; skip rather
    # than fail collection in a minimal environment that only has the ComfyUI util deps.
    images_router = pytest.importorskip('open_webui.routers.images')

    recorded_request = load_fixture(body_file)
    connection = {
        'id': 'conn-comfy-bool-417',
        'name': 'Recorded ComfyUI',
        'type': 'comfyui',
        'url': mock_comfy.base_url,
        'key': '',
        'config': {
            'edit_workflow': recorded_workflow_text(),
            'edit_nodes': edit_node_declarations(),
            'edit_size': '',
        },
    }

    async def fake_resolve_image_model(request, user, capability, model, strict=False):
        return connection, 'recorded-reference-model'

    async def fake_upload_image(request, image_data, content_type, metadata, user, db=None, name='generated-image'):
        # Persistence to Open WebUI's file store is out of scope for this replay;
        # the generated bytes were already fetched from the mock /view.
        assert image_data == PNG_BYTES
        return SimpleNamespace(id='file-417-id'), {
            'id': 'file-417-id',
            'url': 'http://open-webui.local/api/v1/files/file-417-id/content',
            'name': 'ComfyUI_bool_reference_00001_.png',
            'content_type': content_type,
        }

    monkeypatch.setattr(images_router, 'resolve_image_model', fake_resolve_image_model)
    monkeypatch.setattr(images_router, 'upload_image', fake_upload_image)

    form = images_router.EditImageForm.model_validate(recorded_request)
    result = await images_router.image_edits(SimpleNamespace(), form, metadata={}, user=None)

    # Exactly one prompt was queued with the recorded graph as its workflow.
    assert len(mock_comfy.prompts) == 1
    submitted = mock_comfy.prompts[0]['prompt']
    assert submitted[OUTPUT_NODE_ID]['class_type'] == 'SaveImage'

    # Checkpoint 1: the BOOL node carries a real JSON boolean with the expected state.
    bool_value = submitted[BOOL_NODE_ID]['inputs']['value']
    assert isinstance(bool_value, bool)
    assert bool_value is expected_bool

    # The prompt text mapping still lands.
    assert submitted[PROMPT_NODE_ID]['inputs']['text'] == recorded_request['prompt']

    # Checkpoint 2: upload count matches the branch state (no placeholder upload).
    assert mock_comfy.upload_count == expected_uploads
    if expected_uploads == 1:
        assert mock_comfy.uploaded_filenames[0] is not None
    else:
        assert mock_comfy.uploaded_filenames == []

    # The LoadImage node is bound to the uploaded name when the branch runs,
    # and keeps the recorded default when the branch is closed.
    assert submitted[IMAGE_NODE_ID]['inputs']['image'] == expected_image

    # Checkpoint 3: the recorded output image was fetched from /view and returned.
    assert mock_comfy.view_hits == 1
    assert len(result) == 1
    assert result[0]['id'] == 'file-417-id'


@pytest.mark.asyncio
async def test_low_level_comfyui_edit_replay_returns_recorded_image(mock_comfy):
    """Direct submission-form replay: prompt body + returned ComfyUI image URLs."""
    graph_text = recorded_workflow_text()
    nodes = [ComfyUINodeInput(**n) for n in edit_node_declarations()]
    payload = ComfyUIEditImageForm(
        workflow=ComfyUIWorkflow(workflow=graph_text, nodes=nodes),
        # The router has already decided not to upload for the closed branch.
        image=[],
        prompt='Edit the portrait using the reference image',
        bools={BOOL_NODE_ID: 'false'},
    )

    images = await comfyui_edit_image('recorded-reference-model', payload, 'client-417-replay', mock_comfy.base_url, '')

    assert images is not None
    assert len(images['data']) == 1
    assert images['data'][0]['url'].startswith(f'{mock_comfy.base_url}/view?')

    submitted = mock_comfy.prompts[0]['prompt']
    assert submitted[BOOL_NODE_ID]['inputs']['value'] is False
    assert isinstance(submitted[BOOL_NODE_ID]['inputs']['value'], bool)
    assert submitted[PROMPT_NODE_ID]['inputs']['text'] == payload.prompt
    assert mock_comfy.history_requests == [mock_comfy.prompt_id]

import asyncio
import logging
import mimetypes
import random
import urllib.parse
from typing import Any

import aiohttp
from open_webui.env import AIOHTTP_CLIENT_SESSION_SSL
from open_webui.utils.json_codec import JSONCodec
from open_webui.utils.session_pool import get_session
from pydantic import BaseModel

log = logging.getLogger(__name__)

default_headers = {'User-Agent': 'Mozilla/5.0'}


async def queue_prompt(prompt, client_id, base_url, api_key):
    log.info('queue_prompt')
    p = {'prompt': prompt, 'client_id': client_id}
    log.debug('queue_prompt data: %s', p)
    try:
        session = await get_session()
        async with session.post(
            f'{base_url}/prompt',
            json=p,
            headers={**default_headers, 'Authorization': f'Bearer {api_key}'},
            ssl=AIOHTTP_CLIENT_SESSION_SSL,
        ) as r:
            r.raise_for_status()
            return await r.json()
    except Exception as e:
        log.exception(f'Error while queuing prompt: {e}')
        raise


async def get_image(filename, subfolder, folder_type, base_url, api_key):
    log.info('get_image')
    data = {'filename': filename, 'subfolder': subfolder, 'type': folder_type}
    url_values = urllib.parse.urlencode(data)
    session = await get_session()
    async with session.get(
        f'{base_url}/view?{url_values}',
        headers={**default_headers, 'Authorization': f'Bearer {api_key}'},
        ssl=AIOHTTP_CLIENT_SESSION_SSL,
    ) as r:
        r.raise_for_status()
        return await r.read()


def get_image_url(filename, subfolder, folder_type, base_url):
    log.info('get_image')
    data = {'filename': filename, 'subfolder': subfolder, 'type': folder_type}
    url_values = urllib.parse.urlencode(data)
    return f'{base_url}/view?{url_values}'


async def get_history(prompt_id, base_url, api_key):
    log.info('get_history')
    session = await get_session()
    async with session.get(
        f'{base_url}/history/{prompt_id}',
        headers={**default_headers, 'Authorization': f'Bearer {api_key}'},
        ssl=AIOHTTP_CLIENT_SESSION_SSL,
    ) as r:
        r.raise_for_status()
        return await r.json()


async def _ws_run_prompt(ws, workflow, client_id, base_url, api_key) -> dict:
    """Queue a prompt, wait on *ws* for ComfyUI to finish executing it, and return its history entry.

    Raises when the workflow failed.
    """
    prompt_id = (await queue_prompt(workflow, client_id, base_url, api_key))['prompt_id']

    async for msg in ws:
        if msg.type == aiohttp.WSMsgType.TEXT:
            message = JSONCodec.loads(msg.data)
            if message['type'] == 'executing':
                data = message['data']
                if data['node'] is None and data['prompt_id'] == prompt_id:
                    break  # Execution is done
        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
            log.error(f'WebSocket closed unexpectedly: {msg.type}')
            break
        # binary messages (previews) are silently skipped

    history = (await get_history(prompt_id, base_url, api_key))[prompt_id]
    status = history.get('status', {})
    if status.get('status_str') == 'error':
        error = next((data for kind, data in status.get('messages', []) if kind == 'execution_error'), {})
        raise Exception(
            f'ComfyUI {error.get("node_type", "workflow")} failed: {error.get("exception_message", "").strip()}'
        )
    return history


async def _ws_get_images(ws, workflow, client_id, base_url, api_key):
    """Queue a prompt and wait on *ws* for ComfyUI to finish executing it.

    Returns a dict of ``{'data': [{'url': ...}, ...]}``.
    """
    history = await _ws_run_prompt(ws, workflow, client_id, base_url, api_key)
    output_images = []

    for node_id in history['outputs']:
        node_output = history['outputs'][node_id]
        if node_id in workflow and workflow[node_id].get('class_type') in [
            'SaveImage',
            'SaveImageAdvanced',
            'SaveAnimatedWEBP',
            'SaveAnimatedPNG',
            'PreviewImage',
        ]:
            if 'images' in node_output:
                for image in node_output['images']:
                    url = get_image_url(image['filename'], image['subfolder'], image['type'], base_url)
                    output_images.append({'url': url})
    return {'data': output_images}


async def comfyui_upload_image(image_file_item, base_url, api_key):
    url = f'{base_url}/api/upload/image'
    headers = {}

    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'

    _, (filename, file_bytes, mime_type) = image_file_item

    form = aiohttp.FormData()
    form.add_field('image', file_bytes, filename=filename, content_type=mime_type)
    form.add_field('type', 'input')  # required by ComfyUI

    session = await get_session()
    async with session.post(url, data=form, headers=headers, ssl=AIOHTTP_CLIENT_SESSION_SSL) as resp:
        resp.raise_for_status()
        return await resp.json()


class ComfyUINodeInput(BaseModel):
    type: str | None = None
    node_ids: list[str] = []
    key: str | None = 'text'
    # Static value for an untyped mapping or a declared BOOL switch. Bool switches
    # accept real booleans as well as the strings the admin UI / recorded bodies send.
    value: Any | None = None


class ComfyUIWorkflow(BaseModel):
    workflow: str
    nodes: list[ComfyUINodeInput]


class ComfyUICreateImageForm(BaseModel):
    workflow: ComfyUIWorkflow
    # Per-switch overrides keyed by the declared BOOL input key or ComfyUI node id.
    bools: dict[str, Any] | None = None

    prompt: str
    negative_prompt: str | None = None
    width: int
    height: int
    n: int = 1

    steps: int | None = None
    seed: int | None = None


# Node types filled from the request field of the same name, with the input key used when none is set.
WORKFLOW_NODE_INPUT_KEYS = {
    'prompt': 'text',
    'negative_prompt': 'text',
    'width': 'width',
    'height': 'height',
    'n': 'batch_size',
    'steps': 'steps',
    'length': 'length',
    'fps': 'fps',
}

# BOOL switch values may arrive as JSON booleans or as strings (form bodies, recorded
# request bodies). Python's truthiness would make the string "false" true, so parse by name.
BOOL_SWITCH_TRUE_TOKENS = {'true', '1', 'yes', 'on', 'y', 't'}
BOOL_SWITCH_FALSE_TOKENS = {'false', '0', 'no', 'off', 'n', 'f'}


def coerce_bool_switch(value: Any) -> bool | None:
    """Interpret a workflow BOOL switch value as a real ``bool``.

    ``None`` and a blank string mean the switch was not provided; the caller keeps
    the value already declared in the workflow graph. Real booleans pass through.
    Unrecognized non-empty values raise ``ValueError`` instead of being guessed.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        token = value.strip().lower()
        if token == '':
            return None
        if token in BOOL_SWITCH_TRUE_TOKENS:
            return True
        if token in BOOL_SWITCH_FALSE_TOKENS:
            return False
    raise ValueError(f'Invalid boolean switch value: {value!r}')


def bool_override_for_node(node: ComfyUINodeInput, bools: dict[str, Any] | None) -> bool | None:
    """The per-request switch override for *node*, looked up by its input key or node id."""
    if not isinstance(bools, dict):
        return None
    identifiers = []
    if node.key:
        identifiers.append(str(node.key))
    identifiers.extend(str(node_id) for node_id in node.node_ids)
    for identifier in identifiers:
        if identifier in bools:
            return coerce_bool_switch(bools[identifier])
    return None


def resolve_bool_node_value(node: ComfyUINodeInput, workflow: dict, bools: dict[str, Any] | None) -> bool | None:
    """Effective state of a BOOL mapping: request override > declared ``value`` > graph default.

    Returns ``None`` when no source supplies a value, in which case the workflow's
    own BOOL input is left exactly as recorded.
    """
    override = bool_override_for_node(node, bools)
    if override is not None:
        return override
    if node.value is not None:
        declared = coerce_bool_switch(node.value)
        if declared is not None:
            return declared
    input_key = node.key or 'value'
    for node_id in node.node_ids:
        current = ((workflow.get(str(node_id)) or {}).get('inputs') or {}).get(input_key)
        current_value = coerce_bool_switch(current)
        if current_value is not None:
            return current_value
    return None


def harvest_flat_bools(
    bools: dict[str, Any] | None, extra: dict[str, Any] | None, nodes: list[ComfyUINodeInput]
) -> dict[str, Any]:
    """Merge a top-level ``bools`` map with flat request fields named after a BOOL mapping.

    Recorded request bodies sometimes carry the switch as a flat field
    (``{"use_reference": "false"}``). Such a field is only accepted when its name
    matches a declared BOOL node's key or node id, so unrelated extra fields are ignored.
    """
    merged = dict(bools or {})
    bool_nodes = [node for node in nodes if node.type == 'bool']
    for key, value in (extra or {}).items():
        if key in merged or not isinstance(value, (bool, int, float, str)):
            continue
        if any(
            str(node.key or '') == str(key) or str(key) in [str(node_id) for node_id in node.node_ids]
            for node in bool_nodes
        ):
            merged[key] = value
    return merged


def plan_comfyui_image_uploads(
    images: list[str],
    nodes: list[ComfyUINodeInput],
    workflow: dict,
    bools: dict[str, Any] | None = None,
) -> list[int]:
    """Indices of inbound images that must be uploaded to ComfyUI.

    A BOOL switch resolved to ``False`` closes its reference branch; the image slot
    paired with that switch is not uploaded, and no placeholder image is synthesized.
    Slots pair by declaration order (k-th inbound image with the k-th declared BOOL
    mapping). With no BOOL mapping resolved off, every image is uploaded, preserving
    the historical text/image mapping behavior.
    """
    off_slot_indexes = set()
    for index, node in enumerate(node for node in nodes if node.type == 'bool'):
        if resolve_bool_node_value(node, workflow, bools) is False:
            off_slot_indexes.add(index)
    if not off_slot_indexes:
        return list(range(len(images)))
    return [index for index in range(len(images)) if index not in off_slot_indexes]


def _apply_workflow_nodes(workflow, nodes, model, payload):
    """Mutate *workflow* dict in-place based on typed node definitions.

    A value the request leaves out (None) keeps the one already in the workflow.
    """

    def set_input(node, value, default_key=None):
        if value is None:
            return
        for node_id in node.node_ids:
            workflow[node_id]['inputs'][node.key or default_key] = value

    for node in nodes:
        if not node.type:
            set_input(node, node.value)
        elif node.type == 'model':
            # No model (a connection without model IDs) runs the one the workflow sets.
            set_input(node, model or None)
        elif node.type == 'bool':
            # A configurable BOOL switch (e.g. whether the reference-image branch runs).
            # Explicit request value wins; otherwise the declaration's configured value;
            # neither present means "缺省" and the BOOL already in the graph is kept.
            value = bool_override_for_node(node, getattr(payload, 'bools', None))
            if value is None and node.value is not None:
                value = coerce_bool_switch(node.value)
            if value is None:
                continue
            input_key = node.key or 'value'
            for node_id in node.node_ids:
                workflow[node_id]['inputs'][input_key] = value
        elif node.type == 'image':
            image = getattr(payload, 'image', None)
            if isinstance(image, list):
                for node_id, value in zip(node.node_ids, image):
                    workflow[node_id]['inputs'][node.key] = value
            else:
                set_input(node, image)
        elif node.type == 'seed':
            set_input(node, getattr(payload, 'seed', None) or random.randint(0, 1125899906842624))
        elif node.type in WORKFLOW_NODE_INPUT_KEYS:
            set_input(node, getattr(payload, node.type, None), WORKFLOW_NODE_INPUT_KEYS[node.type])


async def comfyui_create_image(model: str, payload: ComfyUICreateImageForm, client_id, base_url, api_key):
    ws_url = base_url.replace('http://', 'ws://').replace('https://', 'wss://')
    workflow = JSONCodec.loads(payload.workflow.workflow)
    _apply_workflow_nodes(workflow, payload.workflow.nodes, model, payload)

    headers = {'Authorization': f'Bearer {api_key}'}
    session = await get_session()

    try:
        async with session.ws_connect(
            f'{ws_url}/ws?clientId={client_id}',
            headers=headers,
            ssl=AIOHTTP_CLIENT_SESSION_SSL,
        ) as ws:
            log.info('WebSocket connection established.')
            log.info('Sending workflow to WebSocket server.')
            log.debug('Workflow: %s', workflow)
            images = await _ws_get_images(ws, workflow, client_id, base_url, api_key)
    except aiohttp.WSServerHandshakeError as e:
        log.exception(f'Failed to connect to WebSocket server: {e}')
        return None
    except Exception as e:
        log.exception(f'Error during image generation: {e}')
        return None

    return images


class ComfyUIEditImageForm(BaseModel):
    workflow: ComfyUIWorkflow
    # Per-switch overrides keyed by the declared BOOL input key or ComfyUI node id.
    bools: dict[str, Any] | None = None

    image: str | list[str]
    prompt: str
    width: int | None = None
    height: int | None = None
    n: int | None = None

    steps: int | None = None
    seed: int | None = None


async def comfyui_edit_image(model: str, payload: ComfyUIEditImageForm, client_id, base_url, api_key):
    ws_url = base_url.replace('http://', 'ws://').replace('https://', 'wss://')
    workflow = JSONCodec.loads(payload.workflow.workflow)
    _apply_workflow_nodes(workflow, payload.workflow.nodes, model, payload)

    headers = {'Authorization': f'Bearer {api_key}'}
    session = await get_session()

    try:
        async with session.ws_connect(
            f'{ws_url}/ws?clientId={client_id}',
            headers=headers,
            ssl=AIOHTTP_CLIENT_SESSION_SSL,
        ) as ws:
            log.info('WebSocket connection established.')
            log.info('Sending workflow to WebSocket server.')
            log.debug('Workflow: %s', workflow)
            images = await _ws_get_images(ws, workflow, client_id, base_url, api_key)
    except aiohttp.WSServerHandshakeError as e:
        log.exception(f'Failed to connect to WebSocket server: {e}')
        return None
    except Exception as e:
        log.exception(f'Error during image editing: {e}')
        return None

    return images


class ComfyUICreateVideoForm(BaseModel):
    workflow: ComfyUIWorkflow
    # Per-switch overrides keyed by the declared BOOL input key or ComfyUI node id.
    bools: dict[str, Any] | None = None

    prompt: str
    negative_prompt: str | None = None
    image: str | None = None  # starting frame, as a file name uploaded to ComfyUI
    width: int | None = None
    height: int | None = None
    length: int | None = None  # in frames
    fps: float | None = None

    steps: int | None = None
    seed: int | None = None


VIDEO_EXTENSIONS = ('.mp4', '.webm', '.mkv', '.mov', '.gif', '.webp')


def get_video_outputs(history: dict) -> list[dict]:
    """The video files a finished prompt saved, as ``{filename, subfolder, type}`` entries.

    ComfyUI's SaveVideo and SaveWEBM list them under ``images`` (marked ``animated``), and
    VideoHelperSuite's Video Combine under ``gifs``. Inputs a workflow loaded (LoadVideo) are left out.
    """
    outputs = []
    for node_output in (history.get('outputs') or {}).values():
        for key in ('images', 'gifs', 'videos'):
            for entry in node_output.get(key) or []:
                if (
                    isinstance(entry, dict)
                    and entry.get('filename', '').lower().endswith(VIDEO_EXTENSIONS)
                    and entry.get('type') != 'input'
                ):
                    outputs.append(entry)
    # Prefer saved files over the temporary previews some nodes also write.
    saved = [entry for entry in outputs if entry.get('type') == 'output']
    return saved or outputs


async def get_video(entry: dict, base_url: str, api_key: str) -> tuple[bytes, str]:
    """Download a video ComfyUI saved, with its content type."""
    data = {'filename': entry['filename'], 'subfolder': entry.get('subfolder', ''), 'type': entry.get('type', 'output')}
    headers = {**default_headers}
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'

    session = await get_session()
    async with session.get(
        f'{base_url}/view?{urllib.parse.urlencode(data)}', headers=headers, ssl=AIOHTTP_CLIENT_SESSION_SSL
    ) as r:
        r.raise_for_status()
        content_type = r.headers.get('content-type', '').split(';')[0]
        if not content_type.startswith(('video/', 'image/')):
            content_type = mimetypes.guess_type(entry['filename'])[0] or 'video/mp4'
        return await r.read(), content_type


async def comfyui_create_video(
    model: str, payload: ComfyUICreateVideoForm, client_id, base_url, api_key, timeout: float
) -> list[tuple[bytes, str]]:
    """Run a video workflow and return each video it saved, as ``(data, content_type)``.

    Raises when the workflow fails, saves no video, or is not done within *timeout* seconds.
    """
    ws_url = base_url.replace('http://', 'ws://').replace('https://', 'wss://')
    workflow = JSONCodec.loads(payload.workflow.workflow)
    _apply_workflow_nodes(workflow, payload.workflow.nodes, model, payload)
    log.debug('Workflow: %s', workflow)

    headers = {'Authorization': f'Bearer {api_key}'} if api_key else {}
    session = await get_session()
    try:
        async with asyncio.timeout(timeout):
            async with session.ws_connect(
                f'{ws_url}/ws?clientId={client_id}',
                headers=headers,
                ssl=AIOHTTP_CLIENT_SESSION_SSL,
            ) as ws:
                history = await _ws_run_prompt(ws, workflow, client_id, base_url, api_key)
    except TimeoutError:
        raise Exception(f'The video was not ready after {int(timeout)} seconds')

    outputs = get_video_outputs(history)
    if not outputs:
        raise Exception('The ComfyUI workflow saved no video. Add a Save Video node to it.')
    return [await get_video(entry, base_url, api_key) for entry in outputs]

"""Model-opened visible terminal sessions.

A model tool that opens an interactive PTY session *on the user's screen* (a Terminal
tab in the chat workspace) instead of running a command headless like ``run_command``.

The session itself is created through the same machine connection and trusted headers
as every other machine tool, and every call still goes through the normal tool
permission/approval pipeline. Visibility changes where output is shown, never what the
model is allowed to execute.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import aiohttp

from fastapi import HTTPException

from open_webui.env import (
    AIOHTTP_CLIENT_SESSION_TOOL_SERVER_SSL,
    AIOHTTP_CLIENT_TIMEOUT_MACHINE,
)
from open_webui.utils.headers import bearer_auth_header, normalize_bearer_token

from . import get_machine_client, get_machine_url, machine_headers

log = logging.getLogger(__name__)

VISIBLE_TERMINAL_TOOL_NAME = 'open_visible_terminal'

# Control frames a PTY websocket accepts. Kept in sync with the Open Terminal protocol
# used by src/lib/components/chat/XTerminal.svelte.
_MAX_INPUT_BYTES = 64 * 1024


OPEN_VISIBLE_TERMINAL_SPEC: dict[str, Any] = {
    'name': VISIBLE_TERMINAL_TOOL_NAME,
    'description': (
        'Open an interactive terminal session that is visible to the user in a Terminal tab '
        'in this chat, run a command in it, and stream its live output on screen. '
        'Use this instead of run_command when the user needs to watch the command run, '
        'type into the process, or keep the shell open afterwards. '
        'The terminal opens in the chat workspace and the user can type into it at any time; '
        'it stays open until the user closes the tab or the shell exits. '
        'This uses the same machine and permission checks as run_command and cannot run '
        'anything run_command could not. '
        'For commands whose output only needs to come back to you, keep using run_command.'
    ),
    'parameters': {
        'type': 'object',
        'properties': {
            'command': {
                'type': 'string',
                'description': (
                    'The command line to type into the new shell once it opens. '
                    'A trailing newline is added when omitted, so the command runs immediately. '
                    'Required: the visible terminal is opened to execute something.'
                ),
            },
            'workdir': {
                'type': 'string',
                'description': (
                    'Working directory the shell starts in, resolved by the machine. '
                    'Omit to start in the chat session’s current working directory.'
                ),
            },
            'title': {
                'type': 'string',
                'description': 'Optional label for the Terminal tab. Defaults to the command.',
            },
            'input': {
                'type': 'string',
                'description': (
                    'Optional keystrokes sent after the command, e.g. answers to interactive '
                    'prompts. Newlines act as Enter. Omit when the command needs no input.'
                ),
            },
        },
        'required': ['command'],
    },
}


class VisibleTerminalError(Exception):
    """Raised when the machine cannot open or drive the visible session."""


def _error(message: str, status: int = 502) -> HTTPException:
    return HTTPException(status, message)


async def _machine_post(
    connection: dict,
    headers: dict,
    cookies: dict | None,
    path: str,
    body: dict | None = None,
) -> dict:
    """POST JSON to the machine with the already-authorized connection headers."""
    base_url = get_machine_url(connection)
    timeout = aiohttp.ClientTimeout(total=AIOHTTP_CLIENT_TIMEOUT_MACHINE)
    try:
        async with get_machine_client(
            base_url,
            connection.get('instance_user_id'),
            service=connection.get('service', 'open_terminal'),
            timeout=timeout,
            trust_env=True,
        ) as session:
            async with session.post(
                f'{base_url}/{path.lstrip("/")}',
                headers=headers,
                cookies=cookies or {},
                json=body,
                ssl=AIOHTTP_CLIENT_SESSION_TOOL_SERVER_SSL,
                allow_redirects=False,
            ) as response:
                payload = await response.json(content_type=None)
                if response.status >= 300:
                    detail = payload.get('detail') if isinstance(payload, dict) else None
                    raise VisibleTerminalError(detail or f'Terminal request failed ({response.status})')
                return payload
    except aiohttp.ClientError as error:
        raise VisibleTerminalError(f'Machine is unavailable: {error}') from error


async def create_visible_session(connection: dict, headers: dict, cookies: dict | None, workdir: str | None):
    """Create the PTY session on the machine and return its id."""
    # The browser creates sessions with an empty body; only add workdir when requested so
    # older Open Terminal builds keep accepting the call.
    body = {'workdir': workdir} if workdir else None
    session = await _machine_post(connection, headers, cookies, '/api/terminals', body)
    session_id = session.get('id') if isinstance(session, dict) else None
    if not isinstance(session_id, str) or not session_id:
        raise VisibleTerminalError('The machine did not return a terminal session id')
    return session_id


def _encode_keystrokes(text: str) -> bytes:
    data = text.encode('utf-8')
    if len(data) > _MAX_INPUT_BYTES:
        raise VisibleTerminalError(f'Input exceeds the {_MAX_INPUT_BYTES}-byte limit')
    return data


async def send_session_keystrokes(
    connection: dict,
    headers: dict,
    session_id: str,
    keystrokes: bytes,
) -> None:
    """Type keystrokes into an existing PTY over its websocket.

    The machine's terminal websocket speaks the same first-message auth and binary
    frame protocol as the browser client (see XTerminal.svelte).
    """
    base_url = get_machine_url(connection)
    ws_base = base_url.replace('https://', 'wss://').replace('http://', 'ws://')
    ws_url = f'{ws_base}/api/terminals/{session_id}'
    auth_type = connection.get('auth_type', 'bearer')
    upstream_headers = {**headers}
    if auth_type == 'bearer':
        upstream_headers.update(bearer_auth_header(normalize_bearer_token(connection.get('key', ''))))
    try:
        async with get_machine_client(
            base_url,
            connection.get('instance_user_id'),
            service=connection.get('service', 'open_terminal'),
            trust_env=True,
        ) as session:
            async with session.ws_connect(
                ws_url,
                headers=upstream_headers,
                ssl=AIOHTTP_CLIENT_SESSION_TOOL_SERVER_SSL,
            ) as ws:
                # First-message auth expected by the Open Terminal session endpoint.
                token = normalize_bearer_token(connection.get('key', '')) if auth_type == 'bearer' else ''
                await ws.send_str(
                    json.dumps({'type': 'auth', 'token': token, 'chat_id': headers.get('X-Session-Id', '')})
                )
                # The shell echoes what it receives; the model does not wait on output here.
                await ws.send_bytes(keystrokes)
                # Closing immediately can race the PTY reader on slow machines; let the
                # connection linger briefly so the bytes are consumed.
                await asyncio.sleep(0.2)
                await ws.close()
    except aiohttp.ClientError as error:
        raise VisibleTerminalError(f'Could not send input to the terminal: {error}') from error


def visible_terminal_tool(
    connection: dict,
    headers: dict,
    cookies: dict | None,
    user,
    metadata: dict,
    request=None,
):
    """Build the open_visible_terminal callable bound to one authorized connection."""

    async def open_visible_terminal(
        command: str,
        workdir: str | None = None,
        title: str | None = None,
        input: str | None = None,
    ) -> dict:
        if not isinstance(command, str) or not command.strip():
            raise _error('A non-empty command is required to open a visible terminal', 400)
        if workdir is not None and not isinstance(workdir, str):
            raise _error('Invalid working directory', 400)

        call_headers = dict(headers)
        # Template instances are resolved per call so a revoked access stops the session.
        if connection.get('template_id'):
            from open_webui.utils.machines import find_machine_connection

            current = await find_machine_connection(user, connection['id'], dict(metadata), request=request)
            if current is None:
                raise _error('Machine access revoked', 403)
            call_headers.update(machine_headers(current))

        session_id = await create_visible_session(connection, call_headers, cookies, workdir or None)

        # The command runs as if typed. A command without a trailing newline would just sit
        # at the prompt, so ensure Enter.
        keystrokes = command if command.endswith('\n') else f'{command}\n'
        if input:
            keystrokes += input if input.endswith('\n') else f'{input}\n'
        try:
            await send_session_keystrokes(connection, call_headers, session_id, _encode_keystrokes(keystrokes))
        except VisibleTerminalError:
            # The session is already open and visible; report the partial success honestly.
            log.warning('Visible terminal %s opened but input delivery failed', session_id)
            return {
                'session_id': session_id,
                'machine_id': connection.get('id'),
                'status': 'open',
                'input_delivered': False,
                'message': (
                    'The terminal opened in the chat, but the command could not be typed into it '
                    'automatically. The user can run it manually.'
                ),
                **({'title': title} if title else {}),
            }

        return {
            'session_id': session_id,
            'machine_id': connection.get('id'),
            'status': 'open',
            'input_delivered': True,
            'command': command,
            **({'workdir': workdir} if workdir else {}),
            **({'title': title} if title else {}),
            'message': (
                'A visible Terminal tab opened in the chat and the command is running there. '
                'The user can watch the live output and type into the shell. '
                'Use read_user_terminal/send_user_terminal_input or ask the user if you need '
                'to follow up; the tab stays open until it is closed or the shell exits.'
            ),
        }

    return open_visible_terminal

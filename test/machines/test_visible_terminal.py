"""Tests for the model-opened visible terminal tool.

The production stack (aiohttp/fastapi/pydantic) is not installed in this environment;
``_stubs`` installs lightweight stand-ins and loads the real ``visible_terminal`` module.
The behavior that matters — session creation, keystroke framing, argument validation,
machine identity on the result, and no scope expansion beyond the already-authorized
connection — is fully exercised without a running server.
"""

from __future__ import annotations

import types
from urllib.parse import quote

import pytest

from _stubs import aiohttp, vt  # type: ignore

OPEN_VISIBLE_TERMINAL_SPEC = vt.OPEN_VISIBLE_TERMINAL_SPEC
VISIBLE_TERMINAL_TOOL_NAME = vt.VISIBLE_TERMINAL_TOOL_NAME
VisibleTerminalError = vt.VisibleTerminalError
_encode_keystrokes = vt._encode_keystrokes
create_visible_session = vt.create_visible_session
send_session_keystrokes = vt.send_session_keystrokes
visible_terminal_tool = vt.visible_terminal_tool


# --------------------------------------------------------------------------
# A fake machine connection recording every request the tool makes.
# --------------------------------------------------------------------------


class _UnifiedSession:
    """One session object serving both POST /api/terminals and the PTY websocket."""

    def __init__(self, fake: 'FakeMachine'):
        self._fake = fake

    def post(self, url, **kwargs):
        self._fake.calls.append({'kind': 'POST', 'url': url, 'kwargs': kwargs})
        if self._fake._post_raises:
            spec = {'status': 502, 'json': self._fake._post_raises}
        else:
            spec = {'status': self._fake._post_status, 'json': self._fake._post_json}

        class _CM:
            async def __aenter__(self_inner):
                return aiohttp._Response(spec)

            async def __aexit__(self_inner, *args):
                pass

        return _CM()

    def ws_connect(self, url, **kwargs):
        self._fake.calls.append({'kind': 'WS', 'url': url, 'kwargs': kwargs})

        class _CM:
            async def __aenter__(self_inner):
                return aiohttp._WS(self._fake.recorder)

            async def __aexit__(self_inner, *args):
                pass

        return _CM()

    async def close(self):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass


class FakeMachine:
    def __init__(self, *, post_status=200, post_json=None, post_raises=None):
        self.connection = {
            'id': 'machine-42',
            'url': 'https://machine.example/root/',
            'key': 'secret-key',
            'auth_type': 'bearer',
            'service': 'open_terminal',
        }
        self.headers = {
            'X-User-Id': 'user-7',
            'X-Session-Id': 'chat-9',
            'X-Terminal-Template-Id': 'tpl',
            # get_machine_tools builds the bearer header before handing the tool out.
            'Authorization': 'Bearer secret-key',
        }
        self.calls: list[dict] = []
        self._post_status = post_status
        self._post_json = post_json if post_json is not None else {'id': 'pty-123'}
        self._post_raises = post_raises
        self.recorder = {'text': [], 'bytes': []}

    def install_client(self, monkeypatch):
        fake = self
        monkeypatch.setattr(vt, 'get_machine_client', lambda *a, **k: _UnifiedSession(fake))
        monkeypatch.setattr(vt, 'get_machine_url', lambda connection: connection['url'].rstrip('/'))
        monkeypatch.setattr(vt, 'machine_headers', lambda connection: {'X-Terminal-Template-Id': 'tpl'})


# --------------------------------------------------------------------------
# Spec shape
# --------------------------------------------------------------------------


def test_spec_is_openai_shaped_and_requires_command():
    assert OPEN_VISIBLE_TERMINAL_SPEC['name'] == VISIBLE_TERMINAL_TOOL_NAME
    assert OPEN_VISIBLE_TERMINAL_SPEC['parameters']['type'] == 'object'
    assert 'command' in OPEN_VISIBLE_TERMINAL_SPEC['parameters']['required']
    # The visible tool must not invent capabilities: its description points the model back
    # to the same machine and approval checks as run_command.
    assert 'run_command' in OPEN_VISIBLE_TERMINAL_SPEC['description']


# --------------------------------------------------------------------------
# Authorized user: session is created on the machine and the command is typed.
# --------------------------------------------------------------------------


async def test_authorized_call_creates_session_and_types_command(monkeypatch):
    fake = FakeMachine()
    fake.install_client(monkeypatch)

    tool = visible_terminal_tool(fake.connection, dict(fake.headers), None, user=object(), metadata={})
    result = await tool(command='npm install', title='Install')

    # 1. Session created against the exact machine in the authorized connection.
    post_calls = [c for c in fake.calls if c['kind'] == 'POST']
    assert len(post_calls) == 1
    assert post_calls[0]['url'] == 'https://machine.example/root/api/terminals'
    assert post_calls[0]['kwargs']['headers']['Authorization'] == 'Bearer secret-key'
    # Trusted instance headers survive on the call.
    assert post_calls[0]['kwargs']['headers']['X-Terminal-Template-Id'] == 'tpl'

    # 2. Keystrokes go to the PTY websocket of the session the machine returned.
    ws_calls = [c for c in fake.calls if c['kind'] == 'WS']
    assert len(ws_calls) == 1
    assert ws_calls[0]['url'] == 'wss://machine.example/root/api/terminals/pty-123'

    # First frame is auth, bytes are the command with Enter appended.
    auth = fake.recorder['text'][0]
    assert '"type": "auth"' in auth
    assert 'secret-key' in auth
    assert fake.recorder['bytes'] == [b'npm install\n']

    # 3. The result names the machine and session so the UI opens the right tab and the
    #    reconnect test can assert identity.
    assert result['session_id'] == 'pty-123'
    assert result['machine_id'] == 'machine-42'
    assert result['input_delivered'] is True
    assert result['title'] == 'Install'


async def test_command_without_newline_gets_enter_and_input_is_appended(monkeypatch):
    fake = FakeMachine()
    fake.install_client(monkeypatch)

    tool = visible_terminal_tool(fake.connection, dict(fake.headers), None, user=object(), metadata={})
    await tool(command='python script.py', input='y\n')

    assert fake.recorder['bytes'] == [b'python script.py\ny\n']


async def test_workdir_is_forwarded_only_when_given(monkeypatch):
    fake = FakeMachine()
    fake.install_client(monkeypatch)

    tool = visible_terminal_tool(fake.connection, dict(fake.headers), None, user=object(), metadata={})
    await tool(command='ls', workdir='/srv/app')

    post_call = next(c for c in fake.calls if c['kind'] == 'POST')
    assert post_call['kwargs']['json'] == {'workdir': '/srv/app'}

    fake.calls.clear()
    await tool(command='ls')
    post_call = next(c for c in fake.calls if c['kind'] == 'POST')
    assert post_call['kwargs']['json'] is None


# --------------------------------------------------------------------------
# Input validation — a visible terminal cannot be opened without a command.
# --------------------------------------------------------------------------


@pytest.mark.parametrize('bad_command', ['', '   ', None])
async def test_empty_command_is_rejected_before_any_request(monkeypatch, bad_command):
    fake = FakeMachine()
    fake.install_client(monkeypatch)

    tool = visible_terminal_tool(fake.connection, dict(fake.headers), None, user=object(), metadata={})
    with pytest.raises(Exception) as exc:
        await tool(command=bad_command)
    assert exc.value.status_code == 400
    assert fake.calls == []  # nothing reached the machine


def test_keystroke_size_limit():
    with pytest.raises(VisibleTerminalError):
        _encode_keystrokes('x' * (64 * 1024 + 1))
    assert _encode_keystrokes('echo hi') == b'echo hi'


# --------------------------------------------------------------------------
# Unauthorized user: machine-level access is resolved before the tool is handed
# out (get_machine_tools / find_machine_connection), and a revoked template
# connection stops the call. Here we cover the per-call re-resolution guard.
# --------------------------------------------------------------------------


async def test_revoked_template_access_blocks_session_creation(monkeypatch):
    fake = FakeMachine()
    fake.install_client(monkeypatch)
    connection = {**fake.connection, 'template_id': 'tpl-1'}

    # The callable re-resolves the template instance on every call; a None result means
    # access was revoked and must stop before any machine request is made.
    import open_webui.utils.machines as machines_pkg

    async def _revoked(*a, **k):
        return None

    monkeypatch.setattr(machines_pkg, 'find_machine_connection', _revoked)

    user = types.SimpleNamespace(id='user-7', role='user')
    tool = visible_terminal_tool(connection, dict(fake.headers), None, user=user, metadata={'chat_id': 'c1'})
    with pytest.raises(Exception) as exc:
        await tool(command='whoami')
    assert exc.value.status_code == 403
    assert fake.calls == []  # the machine was never contacted


async def test_machine_failure_does_not_fabricate_a_session(monkeypatch):
    fake = FakeMachine(post_status=403, post_json={'detail': 'Machine access denied'})
    fake.install_client(monkeypatch)

    tool = visible_terminal_tool(fake.connection, dict(fake.headers), None, user=object(), metadata={})
    with pytest.raises(VisibleTerminalError):
        await tool(command='id')
    # No websocket was opened after the failed session creation.
    assert all(c['kind'] == 'POST' for c in fake.calls)


async def test_create_visible_session_requires_an_id(monkeypatch):
    fake = FakeMachine(post_json={'no_id': True})
    fake.install_client(monkeypatch)
    with pytest.raises(VisibleTerminalError):
        await create_visible_session(fake.connection, fake.headers, None, None)


# --------------------------------------------------------------------------
# Reconnect identity: the session id in the result is the same one the websocket
# frames target, so a reconnected XTerminal resumes that exact shell and output.
# --------------------------------------------------------------------------


async def test_session_identity_matches_websocket_target(monkeypatch):
    fake = FakeMachine(post_json={'id': 'stable-session'})
    fake.install_client(monkeypatch)

    tool = visible_terminal_tool(fake.connection, dict(fake.headers), None, user=object(), metadata={})
    result = await tool(command='tail -f log')

    ws_call = next(c for c in fake.calls if c['kind'] == 'WS')
    assert quote('stable-session', safe='') in ws_call['url']
    assert result['session_id'] == 'stable-session'

    # Replaying the send helper against the same session hits the same URL (resume).
    fake.calls.clear()
    await send_session_keystrokes(fake.connection, fake.headers, 'stable-session', b'\x03')
    ws_call = next(c for c in fake.calls if c['kind'] == 'WS')
    assert ws_call['url'].endswith('/api/terminals/stable-session')
    assert fake.recorder['bytes'][-1] == b'\x03'


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))

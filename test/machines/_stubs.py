"""Test-only dependency stubs and loader for the visible-terminal tool.

The production stack (aiohttp/fastapi/pydantic/typer) is not installed in this minimal
environment. This module installs lightweight stand-ins into ``sys.modules`` and then
loads ``visible_terminal.py`` directly from disk, so the feature can be tested without a
running server while exercising its real code.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2] / 'backend'
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


def install_stubs() -> None:
    aiohttp = types.ModuleType('aiohttp')

    class ClientError(Exception):
        pass

    class _ClientTimeout:
        def __init__(self, total=None, connect=None):
            self.total = total
            self.connect = connect

    aiohttp.ClientError = ClientError
    aiohttp.ClientTimeout = _ClientTimeout

    class _WS:
        def __init__(self, recorder):
            self._recorder = recorder
            self.closed = False

        async def send_str(self, text):
            self._recorder['text'].append(text)

        async def send_bytes(self, data):
            self._recorder['bytes'].append(bytes(data))

        async def close(self):
            self.closed = True

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            if not self.closed:
                self.closed = True

    class _Response:
        def __init__(self, spec):
            self.status = spec.get('status', 200)
            self._json = spec.get('json', {})

        async def json(self, content_type=None):
            if isinstance(self._json, Exception):
                raise self._json
            return self._json

        async def release(self):
            pass

    class _ResponseCM:
        def __init__(self, spec):
            self._response = _Response(spec)

        async def __aenter__(self):
            return self._response

        async def __aexit__(self, *args):
            pass

    class _WSCM:
        def __init__(self, ws):
            self._ws = ws

        async def __aenter__(self):
            return self._ws

        async def __aexit__(self, *args):
            if not self._ws.closed:
                self._ws.closed = True

    class _Session:
        def __init__(self, factory):
            self._factory = factory

        def post(self, url, **kwargs):
            return _ResponseCM(self._factory('POST', url, kwargs))

        def ws_connect(self, url, **kwargs):
            return _WSCM(self._factory('WS', url, kwargs))

        async def close(self):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    aiohttp.ClientSession = _Session
    aiohttp._Response = _Response
    aiohttp._WS = _WS
    sys.modules['aiohttp'] = aiohttp

    fastapi = types.ModuleType('fastapi')

    class HTTPException(Exception):
        def __init__(self, status_code, detail=None):
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    fastapi.HTTPException = HTTPException
    sys.modules['fastapi'] = fastapi

    env = types.ModuleType('open_webui.env')
    env.AIOHTTP_CLIENT_SESSION_TOOL_SERVER_SSL = False
    env.AIOHTTP_CLIENT_SESSION_SSL = False
    env.AIOHTTP_CLIENT_TIMEOUT_MACHINE = 60
    env.ENABLE_TOOL_SERVERS = True
    sys.modules['open_webui.env'] = env

    headers_mod = types.ModuleType('open_webui.utils.headers')

    def normalize_bearer_token(token):
        return str(token or '').removeprefix('Bearer ').strip()

    def bearer_auth_header(token):
        return {'Authorization': f'Bearer {normalize_bearer_token(token)}'}

    headers_mod.normalize_bearer_token = normalize_bearer_token
    headers_mod.bearer_auth_header = bearer_auth_header
    sys.modules['open_webui.utils.headers'] = headers_mod

    # Shadow the heavyweight packages so importing the target submodule never triggers
    # open_webui/__init__.py (typer) or the full machines/__init__.py (db, config, ...).
    pkg = types.ModuleType('open_webui')
    pkg.__path__ = [str(BACKEND / 'open_webui')]
    sys.modules['open_webui'] = pkg
    utils_pkg = types.ModuleType('open_webui.utils')
    utils_pkg.__path__ = [str(BACKEND / 'open_webui' / 'utils')]
    sys.modules['open_webui.utils'] = utils_pkg
    machines_pkg = types.ModuleType('open_webui.utils.machines')
    machines_pkg.__path__ = [str(BACKEND / 'open_webui' / 'utils' / 'machines')]
    machines_pkg.get_machine_client = lambda *a, **k: None
    machines_pkg.get_machine_url = lambda connection: str(connection.get('url', '')).rstrip('/')
    machines_pkg.machine_headers = lambda connection: {}

    def _missing_find(*a, **k):
        return None

    machines_pkg.find_machine_connection = _missing_find
    sys.modules['open_webui.utils.machines'] = machines_pkg


install_stubs()

import aiohttp  # noqa: E402  (the stub installed above)

_SPEC_PATH = BACKEND / 'open_webui' / 'utils' / 'machines' / 'visible_terminal.py'
_spec = importlib.util.spec_from_file_location(
    'open_webui.utils.machines.visible_terminal', _SPEC_PATH
)
vt = importlib.util.module_from_spec(_spec)
sys.modules['open_webui.utils.machines.visible_terminal'] = vt
_spec.loader.exec_module(vt)

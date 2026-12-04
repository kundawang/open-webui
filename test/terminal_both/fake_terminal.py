"""Minimal fake Open Terminal server for Both-mode verification.

Implements just the files API surface used by
``open_webui.utils.terminal_chat_copy`` (cwd / mkdir / list / upload / move /
delete / view) backed by a sandbox directory, plus:

* per-identity cwd and optional cross-user / cross-chat access enforcement
  driven by the trusted ``X-User-Id`` / ``X-Terminal-Chat-Id`` headers (the
  same headers Open WebUI's terminal resolver attaches),
* failure injection (partial upload + HTTP 500, upload delay for cancellation),
* a request log for assertions about headers and call order.

This is test infrastructure only; it is not part of the shipped application.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aiohttp import web


@dataclass
class RecordedRequest:
    method: str
    path: str
    headers: dict[str, str]
    query: dict[str, str] = field(default_factory=dict)
    json_body: Any = None


class FakeTerminal:
    def __init__(self, root: Path, cwds: dict[str, str] | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # X-User-Id -> terminal cwd as reported by GET /files/cwd.
        self.cwds = cwds or {'alice': '/alice/workspace', 'bob': '/bob/workspace'}
        self.requests: list[RecordedRequest] = []
        self.upload_count = 0
        self.move_count = 0
        self.delete_count = 0
        self.mkdir_count = 0
        # Failure injection knobs.
        self.fail_upload = False
        self.partial_bytes = 7
        self.upload_delay = 0.0
        self.enforce_identity = False
        self.app = web.Application()
        self.app.router.add_get('/files/cwd', self.handle_cwd)
        self.app.router.add_post('/files/mkdir', self.handle_mkdir)
        self.app.router.add_get('/files/list', self.handle_list)
        self.app.router.add_post('/files/upload', self.handle_upload)
        self.app.router.add_post('/files/move', self.handle_move)
        self.app.router.add_delete('/files/delete', self.handle_delete)
        self.app.router.add_get('/files/view', self.handle_view)
        self.runner: web.AppRunner | None = None
        self.site: web.TCPSite | None = None
        self.base_url = ''

    # -- path / identity helpers -------------------------------------------------

    def map_path(self, terminal_path: str) -> Path:
        """Map a terminal-reported absolute POSIX path into the sandbox root."""
        normalized = str(terminal_path or '').replace('\\', '/')
        while normalized.startswith('/'):
            normalized = normalized[1:]
        return (self.root / normalized).resolve()

    def _record(self, request: web.Request, json_body: Any = None) -> RecordedRequest:
        record = RecordedRequest(
            method=request.method,
            path=request.path,
            headers={k.lower(): v for k, v in request.headers.items()},
            query=dict(request.query),
            json_body=json_body,
        )
        self.requests.append(record)
        return record

    def _identity_denied(self, request: web.Request, *paths: str) -> web.Response | None:
        if not self.enforce_identity:
            return None
        user_id = request.headers.get('X-User-Id')
        if not user_id:
            return None
        user_root = (self.root / user_id).resolve()
        chat_id = request.headers.get('X-Terminal-Chat-Id') or request.headers.get('X-Session-Id')
        for terminal_path in paths:
            if not terminal_path:
                continue
            mapped = self.map_path(terminal_path)
            if not str(mapped).startswith(str(user_root)):
                return web.json_response({'detail': 'Cross-user terminal access denied'}, status=403)
            normalized = terminal_path.replace('\\', '/')
            if chat_id and '/chat-files/' in normalized:
                segment = normalized.split('/chat-files/', 1)[1].split('/', 1)[0]
                if segment and segment != chat_id:
                    return web.json_response({'detail': 'Cross-chat terminal access denied'}, status=403)
        return None

    # -- lifecycle ---------------------------------------------------------------

    async def start(self) -> str:
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, '127.0.0.1', 0)
        await self.site.start()
        port = self.site._server.sockets[0].getsockname()[1]  # type: ignore[attr-defined]
        self.base_url = f'http://127.0.0.1:{port}'
        return self.base_url

    async def stop(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()

    def headers_for(self, user_id: str, chat_id: str | None = None, token: str = 'test-key') -> dict[str, str]:
        headers = {
            'Authorization': f'Bearer {token}',
            'X-User-Id': user_id,
            'Accept': 'application/json',
        }
        if chat_id:
            headers['X-Terminal-Template-Id'] = 'template:conn:t1'
            headers['X-Terminal-Chat-Id'] = chat_id
            headers['X-Session-Id'] = chat_id
        return headers

    def last_requests(self, method: str | None = None, path_fragment: str | None = None) -> list[RecordedRequest]:
        return [
            record
            for record in self.requests
            if (method is None or record.method == method) and (path_fragment is None or path_fragment in record.path)
        ]

    # -- handlers ----------------------------------------------------------------

    async def handle_cwd(self, request: web.Request) -> web.Response:
        self._record(request)
        user_id = request.headers.get('X-User-Id', 'default')
        return web.json_response({'cwd': self.cwds.get(user_id, f'/{user_id}/workspace'), 'home': f'/{user_id}'})

    async def handle_mkdir(self, request: web.Request) -> web.Response:
        body = await request.json()
        self._record(request, body)
        path = body.get('path') or ''
        denied = self._identity_denied(request, path)
        if denied is not None:
            return denied
        target = self.map_path(path)
        self.mkdir_count += 1
        if target.is_dir():
            return web.json_response({'detail': 'Directory already exists'}, status=409)
        target.mkdir(parents=True, exist_ok=True)
        return web.json_response({'path': path, 'type': 'directory'})

    async def handle_list(self, request: web.Request) -> web.Response:
        self._record(request)
        directory = request.query.get('directory', '/')
        denied = self._identity_denied(request, directory)
        if denied is not None:
            return denied
        target = self.map_path(directory)
        entries: list[dict[str, Any]] = []
        if target.is_dir():
            for child in sorted(target.iterdir(), key=lambda p: p.name):
                stat = child.stat()
                entries.append(
                    {
                        'name': child.name,
                        'type': 'directory' if child.is_dir() else 'file',
                        'size': stat.st_size if child.is_file() else None,
                        'modified': int(stat.st_mtime),
                    }
                )
        return web.json_response({'entries': entries, 'writable': True})

    async def handle_upload(self, request: web.Request) -> web.Response:
        self._record(request)
        directory = request.query.get('directory', '/')
        denied = self._identity_denied(request, directory)
        if denied is not None:
            return denied
        form = await request.post()
        upload = form.get('file')
        if upload is None or not hasattr(upload, 'filename'):
            return web.json_response({'detail': 'missing file'}, status=400)
        filename = upload.filename or 'upload.bin'
        data = upload.file.read()
        target_dir = self.map_path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / filename
        self.upload_count += 1

        if self.fail_upload:
            # Simulate a server that persisted part of the body before failing.
            target.write_bytes(data[: self.partial_bytes])
            return web.json_response({'detail': 'Simulated upload failure'}, status=500)

        target.write_bytes(data)
        if self.upload_delay:
            try:
                await asyncio.sleep(self.upload_delay)
            except asyncio.CancelledError:
                raise
        stored_path = f'{directory.rstrip("/")}/{filename}'
        return web.json_response({'path': stored_path, 'size': len(data)})

    async def handle_move(self, request: web.Request) -> web.Response:
        body = await request.json()
        self._record(request, body)
        source = body.get('source') or ''
        destination = body.get('destination') or ''
        denied = self._identity_denied(request, source, destination)
        if denied is not None:
            return denied
        src = self.map_path(source)
        dst = self.map_path(destination)
        if not src.exists():
            return web.json_response({'detail': 'Source not found'}, status=404)
        dst.parent.mkdir(parents=True, exist_ok=True)
        self.move_count += 1
        shutil.move(str(src), str(dst))
        return web.json_response({'source': source, 'destination': destination})

    async def handle_delete(self, request: web.Request) -> web.Response:
        self._record(request)
        path = request.query.get('path', '')
        denied = self._identity_denied(request, path)
        if denied is not None:
            return denied
        target = self.map_path(path)
        self.delete_count += 1
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        else:
            return web.json_response({'detail': 'File not found'}, status=404)
        return web.json_response({'path': path, 'type': 'file'})

    async def handle_view(self, request: web.Request) -> web.Response:
        self._record(request)
        path = request.query.get('path', '')
        denied = self._identity_denied(request, path)
        if denied is not None:
            return denied
        target = self.map_path(path)
        if not target.is_file():
            return web.json_response({'detail': 'Not found'}, status=404)
        return web.Response(body=target.read_bytes(), headers={'Content-Type': 'application/octet-stream'})


async def raw_request(base_url: str, method: str, path: str, headers: dict[str, str], **kwargs: Any) -> web.Response:
    """Small helper for cross-access probes using a standalone aiohttp session."""
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=10)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.request(method, f'{base_url}{path}', headers=headers, **kwargs) as response:
            body = await response.read()
            return SimpleResponse(response.status, body)


@dataclass
class SimpleResponse:
    status: int
    body: bytes

    def json(self) -> dict[str, Any]:
        return json.loads(self.body.decode())

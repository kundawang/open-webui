"""A deterministic fake OpenAI-compatible provider for verification.

Runs as a real uvicorn server on a localhost port so the delegation server
makes genuine HTTP calls.  Every received request is recorded with the
*actual* ``Authorization`` header (the department funding key), the requested
model and path — this is what the end-to-end scenario uses to prove call
identity and billing attribution.

The handler can simulate a slow response and actively notice client
disconnects, which lets the revocation/cancellation scenario verify that an
in-flight call is aborted and reaches a clear terminal state.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


async def _wait_for_disconnect(request: Request) -> bool:
    """Block until the ASGI server reports ``http.disconnect``.

    The request body has already been read by ``request.json()``, so any
    further ``http.request`` events are ignored.
    """
    while True:
        message = await request._receive()  # noqa: SLF001 - test double, raw ASGI receive
        if message.get('type') == 'http.disconnect':
            return True


@dataclass
class FakeProviderState:
    expected_key: str
    expected_model: str
    name: str = 'fake-provider'
    delay: float = 0.0
    records: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    _seq: int = 0

    def next_seq(self) -> int:
        with self.lock:
            self._seq += 1
            return self._seq

    def add_record(self, record: dict[str, Any]) -> None:
        with self.lock:
            self.records.append(record)

    def snapshot(self) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(r) for r in self.records]

    def reset(self) -> None:
        with self.lock:
            self.records.clear()
            self._seq = 0

    def set_delay(self, seconds: float) -> None:
        self.delay = float(seconds)


def create_fake_provider_app(state: FakeProviderState) -> FastAPI:
    app = FastAPI(title=f'FakeProvider-{state.name}', docs_url=None, redoc_url=None, openapi_url=None)

    @app.get('/healthz')
    async def healthz() -> dict[str, str]:
        return {'status': 'ok', 'provider': state.name}

    @app.get('/v1/models')
    async def list_models() -> dict[str, Any]:
        return {'object': 'list', 'data': [{'id': state.expected_model, 'object': 'model'}]}

    @app.post('/v1/chat/completions')
    async def chat_completions(request: Request) -> JSONResponse:
        seq = state.next_seq()
        authorization = request.headers.get('authorization', '')
        record: dict[str, Any] = {
            'seq': seq,
            'ts': time.time(),
            'provider': state.name,
            'phase': 'start',
            'path': request.url.path,
            'authorization': authorization,
            'bearer_key': authorization.removeprefix('Bearer '),
            'model': None,
            'message_count': 0,
            'aborted': False,
            'status': None,
            'provider_request_id': f'fakechat-{state.name}-{seq}',
        }

        try:
            body = await request.json()
        except Exception:
            body = {}
        record['model'] = body.get('model')
        record['message_count'] = len(body.get('messages') or [])
        state.add_record(record)

        # Enforce the funding credential exactly like a real provider.
        if authorization != f'Bearer {state.expected_key}':
            end = dict(record)
            end.update({'phase': 'end', 'status': 401, 'aborted': False})
            state.add_record(end)
            return JSONResponse(
                status_code=401,
                content={
                    'error': {
                        'message': f'{state.name}: invalid api key',
                        'type': 'invalid_request_error',
                        'code': 'invalid_api_key',
                    }
                },
            )

        # Enforce the model allow-list at the provider edge too.
        if body.get('model') != state.expected_model:
            end = dict(record)
            end.update({'phase': 'end', 'status': 404})
            state.add_record(end)
            return JSONResponse(
                status_code=404,
                content={
                    'error': {
                        'message': f'{state.name}: model {body.get("model")!r} not available',
                        'type': 'not_found_error',
                    }
                },
            )

        # Simulate latency while noticing client disconnects (cancellation).
        # NOTE: Starlette's Request.is_disconnected() is a non-blocking probe
        # in recent versions (an immediately-cancelled CancelScope), so we wait
        # on the raw ASGI receive channel for an http.disconnect ourselves.
        delay = state.delay
        if delay > 0:
            sleep_task = asyncio.create_task(asyncio.sleep(delay))
            disconnect_task = asyncio.create_task(_wait_for_disconnect(request))
            try:
                done, _pending = await asyncio.wait({sleep_task, disconnect_task}, return_when=asyncio.FIRST_COMPLETED)
                if disconnect_task in done:
                    # The delegation server aborted the call (revoke/cancel
                    # propagated into httpx and closed the connection).
                    raise asyncio.CancelledError()
            except asyncio.CancelledError:
                for task in (sleep_task, disconnect_task):
                    task.cancel()
                end = dict(record)
                end.update({'phase': 'end', 'status': 'aborted', 'aborted': True})
                state.add_record(end)
                raise
            finally:
                for task in (sleep_task, disconnect_task):
                    if not task.done():
                        task.cancel()

        messages = body.get('messages') or []
        user_text = ''
        for msg in reversed(messages):
            if msg.get('role') == 'user':
                user_text = str(msg.get('content', ''))
                break
        prompt_tokens = 12 + sum(len(str(m.get('content', ''))) // 4 for m in messages)
        completion_text = f'[{state.name}/{state.expected_model}] answer to: {user_text[:80]}'
        completion_tokens = 6 + len(completion_text) // 4
        total_tokens = prompt_tokens + completion_tokens

        end = dict(record)
        end.update(
            {
                'phase': 'end',
                'status': 200,
                'aborted': False,
                'prompt_tokens': prompt_tokens,
                'completion_tokens': completion_tokens,
                'total_tokens': total_tokens,
            }
        )
        state.add_record(end)

        return JSONResponse(
            status_code=200,
            content={
                'id': record['provider_request_id'],
                'object': 'chat.completion',
                'created': int(time.time()),
                'model': state.expected_model,
                'choices': [
                    {
                        'index': 0,
                        'message': {'role': 'assistant', 'content': completion_text},
                        'finish_reason': 'stop',
                    }
                ],
                'usage': {
                    'prompt_tokens': prompt_tokens,
                    'completion_tokens': completion_tokens,
                    'total_tokens': total_tokens,
                },
            },
        )

    return app


class FakeProviderServer:
    """Thread-hosted uvicorn server for one fake provider."""

    def __init__(self, name: str, expected_key: str, expected_model: str, port: int | None = None):
        self.state = FakeProviderState(expected_key=expected_key, expected_model=expected_model, name=name)
        self.port = port or _free_port()
        self.base_url = f'http://127.0.0.1:{self.port}/v1'
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def start(self, timeout: float = 15.0) -> 'FakeProviderServer':
        app = create_fake_provider_app(self.state)
        config = uvicorn.Config(app, host='127.0.0.1', port=self.port, log_level='critical', access_log=False)
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, name=f'fake-provider-{self.state.name}', daemon=True)
        self._thread.start()

        deadline = time.time() + timeout
        health_url = f'http://127.0.0.1:{self.port}/healthz'
        last_exc: Exception | None = None
        while time.time() < deadline:
            if self._server.should_exit:
                raise RuntimeError(f'Fake provider {self.state.name} exited during startup')
            try:
                resp = httpx.get(health_url, timeout=1.0)
                if resp.status_code == 200:
                    return self
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(0.05)
        raise RuntimeError(f'Fake provider {self.state.name} did not become ready: {last_exc}')

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5)

    def __enter__(self) -> 'FakeProviderServer':
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

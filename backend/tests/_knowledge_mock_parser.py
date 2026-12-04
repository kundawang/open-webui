"""Test doubles for the knowledge-file job suite (uid510).

``MockExternalParser`` is a tiny HTTP server speaking the Open WebUI external
document loader protocol (``PUT /process`` with the raw file bytes and an
``X-Filename`` header). It models the "slow external parser" from the task
recipe:

* filenames containing ``good`` return parsed markdown immediately with a
  unique marker;
* filenames containing ``timeout`` sleep longer than the configured client
  timeout so the loader raises a timeout on every call;
* filenames containing ``block`` block their first request on an event, which
  lets a test kill the worker mid-parse and then verify lease recovery.

``fake_embedding`` is a deterministic offline embedding function so the suite
does not need torch / a downloaded SentenceTransformer model.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote


def fake_embedding(dim: int = 64):
    """Return an async embedding callable with deterministic unit vectors."""

    async def _embed(texts, prefix=None, user=None):
        if isinstance(texts, str):
            texts = [texts]
        vectors = []
        for text in texts:
            digest = hashlib.sha256(f'{prefix or ""}\x00{text}'.encode('utf-8')).digest()
            vec = [(digest[i % len(digest)] / 255.0) - 0.5 for i in range(dim)]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    return _embed


class _ParserHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):  # silence stderr noise
        return

    def _send_json(self, status: int, payload: bytes):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_PUT(self):  # noqa: N802 - http.server API
        length = int(self.headers.get('Content-Length') or 0)
        _ = self.rfile.read(length)
        filename = unquote(self.headers.get('X-Filename') or '')
        mock: MockExternalParser = self.server.mock  # type: ignore[attr-defined]

        with mock.lock:
            mock.calls[filename] = mock.calls.get(filename, 0) + 1
            call_number = mock.calls[filename]

        try:
            if 'timeout' in filename:
                # Outlast the loader's requests timeout (configured to ~1s).
                time.sleep(mock.timeout_hang_seconds)
                body = (
                    f'{{"page_content": "TIMEOUT-PARSER-MARKER {filename} call {call_number}",'
                    f'"metadata": {{"source": "{filename}"}}}}}'
                ).encode()
                self._send_json(200, body)
                return

            if 'block' in filename and call_number == 1:
                event = mock.block_events.setdefault(filename, threading.Event())
                event.wait(timeout=30)
                if not event.is_set():
                    self._send_json(504, b'{"error":"block timeout"}')
                    return

            marker = ''.join(ch if ch.isalnum() else '-' for ch in filename)
            content = (
                f'PARSED-CONTENT-MARKER-{marker}\n'
                f'This is the parsed body of {filename}. It contains a unique token '
                f'KNOWLEDGE-JOB-MARKER-{marker} for chunk counting and idempotency checks. '
                f'Call {call_number}. ' * 4
            )
            import json

            payload = json.dumps(
                [{'page_content': content, 'metadata': {'source': filename, 'mock': True}}]
            ).encode()
            self._send_json(200, payload)
        except (BrokenPipeError, ConnectionResetError):
            # The client timed out and closed the connection; the server thread
            # finishing its sleep is expected.
            return
        except Exception as e:  # pragma: no cover - diagnostic path
            self._send_json(500, f'{{"error": "{e}"}}'.encode())


class MockExternalParser:
    def __init__(self, *, timeout_hang_seconds: float = 4.0):
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), _ParserHandler)
        self.server.mock = self  # type: ignore[attr-defined]
        self.port = self.server.server_address[1]
        self.url = f'http://127.0.0.1:{self.port}'
        self.timeout_hang_seconds = timeout_hang_seconds
        self.thread = threading.Thread(target=self.server.serve_forever, name='mock-parser', daemon=True)
        self.lock = threading.Lock()
        self.calls: dict[str, int] = {}
        self.block_events: dict[str, threading.Event] = {}

    def start(self) -> 'MockExternalParser':
        self.thread.start()
        return self

    def stop(self) -> None:
        for event in self.block_events.values():
            event.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def release_block(self, filename_substr: str = 'block') -> None:
        for name, event in list(self.block_events.items()):
            if filename_substr in name:
                event.set()

    def call_count(self, filename_substr: str) -> int:
        with self.lock:
            return sum(count for name, count in self.calls.items() if filename_substr in name)

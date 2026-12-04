"""
Regression tests for Mistral OCR image support in Open WebUI.

Covers the requirements of the Mistral OCR image-input fix:

* Configured ``mistral_ocr`` engine routes PNG/JPEG (and PDF) files to
  ``MistralLoader`` instead of the local text loader.
* The loader sniffs the *real* MIME from file magic bytes:
  - PDF  -> multipart part ``application/pdf`` and OCR envelope
            ``{"type": "document_url", "document_url": ...}`` (unchanged path)
  - PNG  -> multipart part ``image/png`` and OCR envelope
            ``{"type": "image_url", "image_url": ...}``
  - JPEG -> multipart part ``image/jpeg`` with the image envelope
* Disguised extensions are resolved by content (PNG bytes named ``.pdf``
  still take the image path; PDF bytes named ``.png`` take the PDF path).
* Unknown/unrecognizable content and oversized files raise before any request
  is sent, so they can never be indexed as successful OCR.
* A Mistral 400 response propagates as ``requests.HTTPError`` (the retrieval
  router maps that to a ``failed`` file status).
* OCR responses with no pages, blank pages, missing fields or a conflicting
  ``usage_info.pages_processed`` are rejected.
* The base64 mode builds ``data:image/...;base64,`` /
  ``data:application/pdf;base64,`` URLs with the correct MIME.

A stdlib ``ThreadingHTTPServer`` plays the role of the Mistral API
(``/v1/files``, ``/v1/files/<id>/url``, ``/v1/ocr``, ``DELETE /v1/files/<id>``)
and records every request shape. No network access or third-party service is
required.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import pytest
import requests

# The Open WebUI env module refuses to import without a secret when auth is
# enabled; tests never start the server, so a fixed test secret is enough.
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-for-mistral-tests')
# Keep any ORM/migration side effects out of the checkout.
os.environ.setdefault('DATA_DIR', tempfile.mkdtemp(prefix='mistral-ocr-test-data-'))

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from open_webui.retrieval.loaders import mistral as mistral_module  # noqa: E402
from open_webui.retrieval.loaders.main import Loader  # noqa: E402
from open_webui.retrieval.loaders.mistral import MistralLoader  # noqa: E402


# ---------------------------------------------------------------------------
# Fixture files
# ---------------------------------------------------------------------------


def _png_bytes(width: int = 2, height: int = 2, rgb: Tuple[int, int, int] = (200, 30, 30)) -> bytes:
    """Build a minimal but structurally valid PNG (signature + IHDR + IDAT + IEND)."""

    def chunk(chunk_type: bytes, data: bytes) -> bytes:
        raw = chunk_type + data
        return struct.pack('>I', len(data)) + raw + struct.pack('>I', zlib.crc32(raw) & 0xFFFFFFFF)

    scanlines = b''.join(b'\x00' + bytes(rgb) * width for _ in range(height))
    return (
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
        + chunk(b'IDAT', zlib.compress(scanlines))
        + chunk(b'IEND', b'')
    )


def _jpeg_bytes() -> bytes:
    # SOI + APP0/JFIF header followed by padding; the loader only sniffs the
    # leading SOI marker, and the fake OCR server never decodes the image.
    return b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00' + b'\x00' * 128


def _pdf_bytes(text: str = '%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>%%EOF\n') -> bytes:
    return text.encode('utf-8')


@pytest.fixture
def media_dir(tmp_path: Path) -> Path:
    d = tmp_path / 'media'
    d.mkdir()
    (d / 'screenshot.png').write_bytes(_png_bytes())
    (d / 'photo.jpg').write_bytes(_jpeg_bytes())
    (d / 'photo.jpeg').write_bytes(_jpeg_bytes())
    (d / 'paper.pdf').write_bytes(_pdf_bytes())
    # Disguised extensions: content does not match the suffix.
    (d / 'png_named.pdf').write_bytes(_png_bytes())
    (d / 'pdf_named.png').write_bytes(_pdf_bytes())
    (d / 'text_named.png').write_bytes(b'this is plain text, definitely not an image\n')
    (d / 'random_named.jpg').write_bytes(b'\x00\x01\x02\x03random-bytes-not-jpeg' * 4)
    (d / 'empty.png').write_bytes(b'')
    return d


# ---------------------------------------------------------------------------
# Fake Mistral OCR server
# ---------------------------------------------------------------------------


class RecordedRequest:
    def __init__(self, method: str, path: str, headers: Dict[str, str], body: bytes):
        self.method = method
        self.path = path
        self.headers = {k.lower(): v for k, v in headers.items()}
        self.body = body

    def json(self) -> Any:
        return json.loads(self.body.decode('utf-8'))

    def multipart_file(self) -> Optional[Dict[str, Any]]:
        """Return the multipart file part: filename, content_type, content."""
        content_type = self.headers.get('content-type', '')
        if 'boundary=' not in content_type:
            return None
        boundary = content_type.split('boundary=', 1)[1].strip().strip('"').encode()
        for part in self.body.split(b'--' + boundary):
            if b'Content-Disposition' not in part or b'filename=' not in part:
                continue
            header_blob, _, content = part.partition(b'\r\n\r\n')
            if not header_blob:
                continue
            headers = {}
            for line in header_blob.decode('latin-1').split('\r\n'):
                if ':' in line:
                    k, v = line.split(':', 1)
                    headers[k.strip().lower()] = v.strip()
            disposition = headers.get('content-disposition', '')
            filename = None
            if 'filename=' in disposition:
                filename = disposition.split('filename=', 1)[1].strip().strip('"')
            # Multipart parts are terminated by CRLF before the next boundary.
            content = content[:-2] if content.endswith(b'\r\n') else content
            return {
                'name': disposition,
                'filename': filename,
                'content_type': headers.get('content-type'),
                'content': content,
            }
        return None


class FakeMistralState:
    def __init__(self) -> None:
        self.requests: List[RecordedRequest] = []
        self.lock = threading.Lock()
        self.ocr_mode = 'ok'  # ok | http400 | empty_pages | blank_pages | missing_field | count_mismatch | non_json
        self.upload_status = 200
        self.ocr_status = 200
        self.file_counter = 0
        self.deleted_ids: List[str] = []

    def reset(self) -> None:
        with self.lock:
            self.requests.clear()
            self.deleted_ids.clear()
            self.ocr_mode = 'ok'
            self.upload_status = 200
            self.ocr_status = 200
            self.file_counter = 0


class _FakeMistralHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    # Suppress default noisy logging; tests assert on the recorder.
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        return

    @property
    def state(self) -> FakeMistralState:
        return self.server.state  # type: ignore[attr-defined]

    def _read_body(self) -> bytes:
        length = int(self.headers.get('Content-Length', 0))
        return self.rfile.read(length) if length else b''

    def _send_json(self, status: int, payload: Any) -> None:
        data = json.dumps(payload).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_empty(self, status: int = 200) -> None:
        self.send_response(status)
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        body = self._read_body()
        path = urlparse(self.path).path
        req = RecordedRequest('POST', self.path, dict(self.headers), body)
        with self.state.lock:
            self.state.requests.append(req)

        if path.rstrip('/').endswith('/files') and '/url' not in path:
            if self.state.upload_status != 200:
                self._send_json(self.state.upload_status, {'error': {'message': 'upload failed'}})
                return
            self.state.file_counter += 1
            file_id = f'file-{self.state.file_counter}'
            self._send_json(200, {'id': file_id, 'object': 'file', 'purpose': 'ocr'})
            return

        if path.endswith('/ocr'):
            mode = self.state.ocr_mode
            status = self.state.ocr_status
            if mode == 'http400' or status == 400:
                self._send_json(
                    400,
                    {
                        'error': {
                            'message': 'Invalid request: unsupported document format or content.',
                            'type': 'invalid_request_error',
                        }
                    },
                )
                return
            if mode == 'non_json':
                data = b'this is not json'
                self.send_response(502)
                self.send_header('Content-Type', 'text/plain')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if mode == 'empty_pages':
                self._send_json(200, {'pages': [], 'model': 'mistral-ocr-latest', 'usage_info': {'pages_processed': 0}})
                return
            if mode == 'blank_pages':
                self._send_json(
                    200, {'pages': [{'index': 0, 'markdown': '   \n  '}], 'usage_info': {'pages_processed': 1}}
                )
                return
            if mode == 'missing_field':
                self._send_json(200, {'pages': [{'index': 0}], 'usage_info': {'pages_processed': 1}})
                return
            if mode == 'count_mismatch':
                self._send_json(
                    200,
                    {'pages': [{'index': 0, 'markdown': 'only one page'}], 'usage_info': {'pages_processed': 7}},
                )
                return
            payload = req.json()
            doc = payload.get('document', {})
            reference = doc.get('image_url') or doc.get('document_url') or ''
            label = Path(reference.split('?')[0]).name or 'document'
            self._send_json(
                200,
                {
                    'pages': [
                        {'index': 0, 'markdown': f'FAKE OCR TEXT for {label}', 'images': []},
                    ],
                    'model': 'mistral-ocr-latest',
                    'usage_info': {'pages_processed': 1, 'doc_size_bytes': len(body)},
                },
            )
            return

        self._send_json(404, {'error': {'message': f'unknown path {self.path}'}})

    def do_GET(self) -> None:  # noqa: N802
        body = self._read_body()
        path = urlparse(self.path).path
        req = RecordedRequest('GET', self.path, dict(self.headers), body)
        with self.state.lock:
            self.state.requests.append(req)

        if '/files/' in path and path.endswith('/url'):
            file_id = path.split('/files/')[1].split('/url')[0]
            base = f'http://{self.headers["Host"]}'
            self._send_json(200, {'url': f'{base}/v1/files/{file_id}/content', 'expires_at': 0})
            return
        if '/files/' in path and path.endswith('/content'):
            data = b'fake-file-bytes'
            self.send_response(200)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self._send_json(404, {'error': {'message': f'unknown path {self.path}'}})

    def do_DELETE(self) -> None:  # noqa: N802
        body = self._read_body()
        path = urlparse(self.path).path
        req = RecordedRequest('DELETE', self.path, dict(self.headers), body)
        with self.state.lock:
            self.state.requests.append(req)
        if '/files/' in path:
            file_id = path.split('/files/')[1].strip('/')
            self.state.deleted_ids.append(file_id)
        self._send_json(200, {'id': 'file-deleted', 'object': 'file', 'deleted': True})


class FakeMistralServer:
    def __init__(self) -> None:
        self.state = FakeMistralState()
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), _FakeMistralHandler)
        self.server.state = self.state  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address[:2]
        return f'http://{host}:{port}/v1'

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def requests_to(self, suffix: str) -> List[RecordedRequest]:
        return [r for r in self.state.requests if r.path.split('?')[0].endswith(suffix)]

    def ocr_request(self) -> RecordedRequest:
        ocr = self.requests_to('/ocr')
        assert len(ocr) == 1, f'expected exactly one /ocr request, got {len(ocr)}'
        return ocr[0]

    def upload_request(self) -> RecordedRequest:
        ups = [r for r in self.state.requests if r.method == 'POST' and r.path.rstrip('/').endswith('/files')]
        assert len(ups) == 1, f'expected exactly one upload, got {len(ups)}'
        return ups[0]


@pytest.fixture
def fake_mistral() -> FakeMistralServer:
    server = FakeMistralServer()
    yield server
    server.stop()


def _make_loader(server: FakeMistralServer, path: Path, **kwargs: Any) -> MistralLoader:
    kwargs.setdefault('api_key', 'test-mistral-key')
    kwargs.setdefault('base_url', server.base_url)
    kwargs.setdefault('max_retries', 1)
    return MistralLoader(file_path=str(path), **kwargs)


# ---------------------------------------------------------------------------
# Request shape: PNG / JPEG / PDF / disguised
# ---------------------------------------------------------------------------


def test_png_is_sent_as_image_url_with_png_content_type(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    loader = _make_loader(fake_mistral, media_dir / 'screenshot.png')
    docs = loader.load()

    assert docs and 'FAKE OCR TEXT' in docs[0].page_content
    assert docs[0].metadata['file_content_type'] == 'image/png'
    assert docs[0].metadata['processing_engine'] == 'mistral-ocr'

    upload = fake_mistral.upload_request()
    part = upload.multipart_file()
    assert part is not None
    assert part['filename'] == 'screenshot.png'
    assert part['content_type'] == 'image/png'
    assert part['content'] == _png_bytes()

    ocr_req = fake_mistral.ocr_request()
    payload = ocr_req.json()
    assert payload['model'] == 'mistral-ocr-latest'
    assert payload['document'] == {
        'type': 'image_url',
        'image_url': f'{fake_mistral.base_url}/files/file-1/content',
    }
    # The PDF-only envelope must not appear for an image.
    assert 'document_url' not in payload['document']

    # The uploaded file is cleaned up after the workflow.
    assert fake_mistral.state.deleted_ids == ['file-1']


def test_jpeg_is_sent_as_image_url_with_jpeg_content_type(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    for filename, mime in [('photo.jpg', 'image/jpeg'), ('photo.jpeg', 'image/jpeg')]:
        fake_mistral.state.reset()
        loader = _make_loader(fake_mistral, media_dir / filename)
        docs = loader.load()
        assert docs[0].page_content.startswith('FAKE OCR TEXT')

        part = fake_mistral.upload_request().multipart_file()
        assert part['filename'] == filename
        assert part['content_type'] == mime

        document = fake_mistral.ocr_request().json()['document']
        assert document['type'] == 'image_url'
        assert document['image_url'].endswith('/files/file-1/content')
        assert 'document_url' not in document


def test_pdf_keeps_original_document_url_path(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    loader = _make_loader(fake_mistral, media_dir / 'paper.pdf')
    docs = loader.load()
    assert docs[0].metadata['file_content_type'] == 'application/pdf'

    part = fake_mistral.upload_request().multipart_file()
    assert part['filename'] == 'paper.pdf'
    assert part['content_type'] == 'application/pdf'
    assert part['content'] == _pdf_bytes()

    document = fake_mistral.ocr_request().json()['document']
    assert document == {
        'type': 'document_url',
        'document_url': f'{fake_mistral.base_url}/files/file-1/content',
    }
    assert 'image_url' not in document


def test_disguised_png_named_pdf_is_detected_as_png(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    # A PNG screenshot saved with a .pdf extension must still take the image path.
    loader = _make_loader(fake_mistral, media_dir / 'png_named.pdf')
    docs = loader.load()
    assert docs[0].metadata['file_content_type'] == 'image/png'

    part = fake_mistral.upload_request().multipart_file()
    assert part['filename'] == 'png_named.pdf'  # original name is preserved
    assert part['content_type'] == 'image/png'  # but the real MIME is used

    document = fake_mistral.ocr_request().json()['document']
    assert document['type'] == 'image_url'
    assert 'image_url' in document


def test_disguised_pdf_named_png_is_detected_as_pdf(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    # PDF bytes carrying a .png name must keep the PDF/document_url path.
    loader = _make_loader(fake_mistral, media_dir / 'pdf_named.png')
    docs = loader.load()
    assert docs[0].metadata['file_content_type'] == 'application/pdf'

    part = fake_mistral.upload_request().multipart_file()
    assert part['content_type'] == 'application/pdf'

    document = fake_mistral.ocr_request().json()['document']
    assert document['type'] == 'document_url'
    assert 'document_url' in document


# ---------------------------------------------------------------------------
# Validation: unknown format, size, empty content
# ---------------------------------------------------------------------------


def test_unknown_content_raises_without_any_request(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    # Format validation runs in the constructor, before any network call.
    with pytest.raises(ValueError, match='Unsupported file format'):
        _make_loader(fake_mistral, media_dir / 'text_named.png')
    assert fake_mistral.state.requests == []
    # The detector itself rejects the same content when called directly.
    from open_webui.retrieval.loaders.mistral import detect_document_type

    with pytest.raises(ValueError, match='Unsupported file format'):
        detect_document_type(str(media_dir / 'text_named.png'))


def test_random_bytes_with_jpg_extension_rejected(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    with pytest.raises(ValueError, match='Unsupported file format'):
        _make_loader(fake_mistral, media_dir / 'random_named.jpg')
    assert fake_mistral.state.requests == []


def test_empty_file_rejected(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    with pytest.raises(ValueError, match='empty file'):
        _make_loader(fake_mistral, media_dir / 'empty.png')


def test_oversized_file_rejected_by_constructor_cap(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    png = media_dir / 'screenshot.png'
    with pytest.raises(ValueError, match='exceeding the Mistral OCR size limit'):
        MistralLoader(
            base_url=fake_mistral.base_url,
            api_key='k',
            file_path=str(png),
            max_retries=1,
            max_file_size_bytes=10,
        )
    assert fake_mistral.state.requests == []


def test_oversized_file_rejected_by_module_limit(
    fake_mistral: FakeMistralServer, media_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mistral_module, 'MISTRAL_OCR_MAX_FILE_SIZE_BYTES', 8)
    with pytest.raises(ValueError, match='size limit'):
        _make_loader(fake_mistral, media_dir / 'screenshot.png')
    assert fake_mistral.state.requests == []


# ---------------------------------------------------------------------------
# API failure and response-page validation
# ---------------------------------------------------------------------------


def test_ocr_400_propagates_http_error(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    fake_mistral.state.ocr_mode = 'http400'
    loader = _make_loader(fake_mistral, media_dir / 'screenshot.png')

    with pytest.raises(requests.HTTPError) as excinfo:
        loader.load()
    assert excinfo.value.response is not None
    assert excinfo.value.response.status_code == 400

    # The request that was rejected still had the correct image shape.
    document = fake_mistral.ocr_request().json()['document']
    assert document['type'] == 'image_url'
    assert 'image_url' in document
    # Cleanup still runs after a failed OCR step.
    assert fake_mistral.state.deleted_ids == ['file-1']


def test_upload_400_propagates_and_skips_ocr(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    fake_mistral.state.upload_status = 400
    loader = _make_loader(fake_mistral, media_dir / 'paper.pdf')
    with pytest.raises(requests.HTTPError):
        loader.load()
    assert fake_mistral.requests_to('/ocr') == []


@pytest.mark.parametrize(
    'mode,match',
    [
        ('empty_pages', 'no pages'),
        ('blank_pages', 'none contained text'),
        ('missing_field', 'markdown'),
        ('count_mismatch', 'page count mismatch'),
    ],
)
def test_invalid_ocr_pages_raise(fake_mistral: FakeMistralServer, media_dir: Path, mode: str, match: str) -> None:
    fake_mistral.state.ocr_mode = mode
    loader = _make_loader(fake_mistral, media_dir / 'paper.pdf')
    with pytest.raises(ValueError, match=match):
        loader.load()


# ---------------------------------------------------------------------------
# Base64 mode
# ---------------------------------------------------------------------------


def test_base64_png_uses_data_image_url(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    loader = _make_loader(fake_mistral, media_dir / 'screenshot.png', use_base64=True)
    docs = loader.load()
    assert docs[0].page_content

    # Base64 mode must not upload or fetch signed URLs.
    assert fake_mistral.requests_to('/files') == []
    assert fake_mistral.requests_to('/url') == []

    document = fake_mistral.ocr_request().json()['document']
    assert document['type'] == 'image_url'
    assert document['image_url'].startswith('data:image/png;base64,')
    encoded = document['image_url'].split(',', 1)[1]
    import base64

    assert base64.b64decode(encoded) == _png_bytes()


def test_base64_pdf_keeps_pdf_data_url(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    loader = _make_loader(fake_mistral, media_dir / 'paper.pdf', use_base64=True)
    loader.load()
    document = fake_mistral.ocr_request().json()['document']
    assert document['type'] == 'document_url'
    assert document['document_url'].startswith('data:application/pdf;base64,')


# ---------------------------------------------------------------------------
# Routing through the Open WebUI Loader
# ---------------------------------------------------------------------------


def _routing_config(server: FakeMistralServer, engine: str = 'mistral_ocr') -> Dict[str, Any]:
    return {
        'rag.content_extraction_engine': engine,
        'rag.mistral_ocr_api_key': 'test-mistral-key',
        'rag.mistral_ocr_api_base_url': server.base_url,
        'rag.mistral_ocr_use_base64': False,
        'rag.mistral_ocr_params': {},
        'rag.file.max_size': None,
    }


@pytest.mark.parametrize(
    'filename,content_type,expected',
    [
        ('shot.png', 'image/png', MistralLoader),
        ('shot.PNG', 'image/png', MistralLoader),
        ('shot.jpg', 'image/jpeg', MistralLoader),
        ('shot.jpeg', 'image/jpeg', MistralLoader),
        ('scan.pdf', 'application/pdf', MistralLoader),
        # MIME-based routing even with an unusual extension.
        ('clipboard-image', 'image/png', MistralLoader),
    ],
)
def test_router_routes_supported_media_to_mistral(
    fake_mistral: FakeMistralServer, tmp_path: Path, filename: str, content_type: str, expected: type
) -> None:
    # Touch a real file so the loader constructor's existence check passes.
    path = tmp_path / filename
    if content_type == 'application/pdf':
        path.write_bytes(_pdf_bytes())
    elif content_type == 'image/jpeg':
        path.write_bytes(_jpeg_bytes())
    else:
        path.write_bytes(_png_bytes())

    loader = Loader(_routing_config(fake_mistral))._get_loader(filename, content_type, str(path))
    assert isinstance(loader, expected)
    assert loader.mime_type in {'application/pdf', 'image/png', 'image/jpeg'}


def test_router_keeps_text_files_on_local_loader(fake_mistral: FakeMistralServer, tmp_path: Path) -> None:
    path = tmp_path / 'notes.txt'
    path.write_text('hello world', encoding='utf-8')
    loader = Loader(_routing_config(fake_mistral))._get_loader('notes.txt', 'text/plain', str(path))
    assert not isinstance(loader, MistralLoader)


def test_router_without_api_key_falls_back_to_local_loader(fake_mistral: FakeMistralServer, tmp_path: Path) -> None:
    path = tmp_path / 'shot.png'
    path.write_bytes(_png_bytes())
    config = _routing_config(fake_mistral)
    config['rag.mistral_ocr_api_key'] = ''
    loader = Loader(config)._get_loader('shot.png', 'image/png', str(path))
    assert not isinstance(loader, MistralLoader)


def test_router_other_engine_uses_local_loader_for_png(fake_mistral: FakeMistralServer, tmp_path: Path) -> None:
    path = tmp_path / 'shot.png'
    path.write_bytes(_png_bytes())
    loader = Loader(_routing_config(fake_mistral, engine='default'))._get_loader('shot.png', 'image/png', str(path))
    assert not isinstance(loader, MistralLoader)


def test_router_routes_disguised_file_then_loader_rejects(fake_mistral: FakeMistralServer, media_dir: Path) -> None:
    # Routing is extension/MIME based, so a .png pretending to be an image
    # reaches the Mistral branch; content validation then rejects it while
    # constructing the loader (no request is ever sent).
    router = Loader(_routing_config(fake_mistral))
    with pytest.raises(ValueError, match='Unsupported file format'):
        router._get_loader('text_named.png', 'image/png', str(media_dir / 'text_named.png'))
    assert fake_mistral.state.requests == []

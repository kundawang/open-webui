"""Acceptance verification for managed per-chat upload directories.

Task scenario (translated from the requirement):

* two chats attach a ZIP with the *same* name (``project.zip``) but different
  bytes;
* one terminal connection drops mid-scenario (a simulated disconnect);
* malicious filenames attempt traversal / absolute-path / control-char escapes;
* assert the handed-out paths are scoped to each chat, the stored and delivered
  bytes are identical (sha256 + real ZIP round-trip), duplicate names never
  overwrite, and chat deletion cleans the chat's local and terminal directories
  without touching the other chat.

The core manager is transport-agnostic; these tests exercise it directly with
a flaky local transport and, separately, over a real localhost mock Open
Terminal HTTP server (``/files/mkdir``, ``/files/upload``, ``/files/delete``)
including an abrupt connection drop.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import zipfile
from pathlib import Path

import pytest
import pytest_asyncio
from aiohttp import web
from open_webui.utils import chat_uploads as cu

CHAT_A = '11111111-1111-4111-8111-111111111111'
CHAT_B = '22222222-2222-4222-8222-222222222222'

MALICIOUS_NAMES = [
    '../../../../etc/passwd.zip',
    '../../../tmp/escape.zip',
    '..\\..\\..\\Windows\\System32\\evil.zip',
    '..\\..\\evil.tar.gz',
    '/etc/absolute.zip',
    'C:\\Windows\\Temp\\absolute.zip',
    'subdir/../../inside.zip',
    'a\x00b.zip',
    'name\nwith-newline.zip',
    '....//....//escape.zip',
    '../',
    '..',
    '.',
    'CON.zip',
    'NUL.txt',
    'COM1.log',
]


def make_zip(marker: str, payload: bytes) -> bytes:
    """Build a real ZIP (our own fixture data, not downloaded untrusted input)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('marker.txt', marker.encode('utf-8'))
        zf.writestr('data/blob.bin', payload)
    return buf.getvalue()


ZIP_A = make_zip('chat-a-marker', b'A' * 4096 + b'chat-A-unique-bytes')
ZIP_B = make_zip('chat-b-marker', b'B' * 4096 + b'chat-B-unique-bytes')


def read_zip_marker(path: str | Path) -> str:
    with zipfile.ZipFile(path) as zf:
        return zf.read('marker.txt').decode('utf-8')


@pytest.fixture
def managed_root(tmp_path: Path) -> Path:
    return tmp_path / 'chat_uploads'


@pytest.fixture
def machine_root(tmp_path: Path) -> Path:
    root = tmp_path / 'machine'
    root.mkdir()
    return root


# ---------------------------------------------------------------------------
# Pure policy: filenames, chat ids, collisions, classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('evil', MALICIOUS_NAMES)
def test_sanitize_neutralizes_malicious_filenames(evil: str):
    safe = cu.sanitize_filename(evil)
    assert safe, 'sanitizer must never return an empty name'
    # A published name is always a single path segment.
    assert '/' not in safe and '\\' not in safe
    assert '\x00' not in safe and any(ord(c) >= 0x20 for c in safe)
    assert safe not in ('.', '..')
    # No traversal segment survives.
    assert all(part not in ('.', '..') for part in safe.split('/'))


def test_sanitize_keeps_readable_original_name():
    assert cu.sanitize_filename('my project (final).zip') == 'my project (final).zip'
    assert cu.sanitize_filename('archive.tar.gz') == 'archive.tar.gz'
    assert cu.sanitize_filename('') == 'upload'
    assert cu.sanitize_filename(None) == 'upload'


@pytest.mark.parametrize(
    'chat_id',
    [CHAT_A, CHAT_B, 'chat-1', 'a', 'abc_def-123'],
)
def test_valid_chat_ids_accepted(chat_id: str, managed_root: Path):
    directory = cu.chat_upload_dir(chat_id, base_dir=managed_root)
    assert directory == (managed_root / chat_id).resolve()
    assert directory.is_dir()


@pytest.mark.parametrize(
    'bad',
    ['../x', '..', 'a/b', 'folder:f:u', 'channel:c', 'temporary:abc', 'local:x', '', None, 'x' * 100],
)
def test_invalid_chat_ids_rejected(bad, managed_root: Path):
    with pytest.raises(cu.InvalidChatIdError):
        cu.chat_upload_dir(bad, base_dir=managed_root)
    # Nothing was created at the root level beyond... root itself may not exist yet.
    if managed_root.exists():
        assert not (managed_root / str(bad)).exists()


def test_unique_display_name_policy():
    existing = {'project.zip', 'project (1).zip'}
    assert cu.unique_display_name('project.zip', existing) == 'project (2).zip'
    assert cu.unique_display_name('fresh.zip', existing) == 'fresh.zip'
    assert cu.unique_display_name('../../etc/project.zip', {'project.zip'}) == 'project (1).zip'


@pytest.mark.parametrize(
    'name,content_type,expected',
    [
        ('project.zip', 'application/zip', 'terminal'),
        ('bundle.TAR.GZ', None, 'terminal'),
        ('archive.7z', 'application/x-7z-compressed', 'terminal'),
        ('old.rar', None, 'terminal'),
        ('package.jar', 'application/java-archive', 'terminal'),
        ('report.pdf', 'application/pdf', 'document'),
        ('notes.docx', None, 'document'),
        ('data.xlsx', None, 'document'),
        ('readme.txt', 'text/plain', 'document'),
        ('page.md', 'text/markdown', 'document'),
        ('whatever.bin', None, 'document'),
    ],
)
def test_classification_routes_archives_to_terminal_and_docs_to_extraction(name, content_type, expected):
    plan = cu.classify_attachment(name=name, content_type=content_type)
    assert plan.route == expected


def test_explicit_terminal_choice_overrides_document_type():
    plan = cu.classify_attachment(name='quarterly-report.pdf', hand_to_terminal=True)
    assert plan.route == 'terminal' and plan.reason == 'explicit_terminal'
    plan2 = cu.classify_attachment(attachment={'type': 'filesystem', 'name': 'slide.pptx'})
    assert plan2.route == 'terminal'
    plan3 = cu.classify_attachment(attachment={'name': 'a.doc', 'hand_to_terminal': True})
    assert plan3.route == 'terminal'


def test_partition_keeps_documents_out_of_staging():
    terminal, plans = cu.partition_attachments(
        [
            {'name': 'a.zip', 'data': b'x'},
            {'name': 'a.pdf', 'data': b'%PDF'},
            {'name': 'b.tar.gz', 'data': b'y'},
        ]
    )
    assert [e['name'] for e in terminal] == ['a.zip', 'b.tar.gz']
    assert [p.route for p in plans] == ['terminal', 'document', 'terminal']


# ---------------------------------------------------------------------------
# Storage: bytes, collisions, traversal containment
# ---------------------------------------------------------------------------


def test_store_is_byte_identical_and_records_hashes(managed_root: Path):
    record = cu.store_chat_upload(CHAT_A, 'project.zip', ZIP_A, base_dir=managed_root, content_type='application/zip')
    on_disk = Path(record.path).read_bytes()
    assert on_disk == ZIP_A
    assert record.sha256 == hashlib.sha256(ZIP_A).hexdigest()
    assert record.size == len(ZIP_A)
    assert record.relative_path == f'{CHAT_A}/project.zip'
    assert Path(record.path).parent == (managed_root / CHAT_A).resolve()


def test_duplicate_same_name_in_one_chat_never_overwrites(managed_root: Path):
    first = cu.store_chat_upload(CHAT_A, 'project.zip', ZIP_A, base_dir=managed_root)
    second = cu.store_chat_upload(CHAT_A, 'project.zip', ZIP_B, base_dir=managed_root)
    third = cu.store_chat_upload(CHAT_A, 'project.zip', b'third', base_dir=managed_root)

    assert first.name == 'project.zip'
    assert second.name == 'project (1).zip'
    assert third.name == 'project (2).zip'
    assert {first.path, second.path, third.path}.__len__() == 3
    # Original bytes of each generation survive.
    assert Path(first.path).read_bytes() == ZIP_A
    assert Path(second.path).read_bytes() == ZIP_B
    assert Path(third.path).read_bytes() == b'third'
    # The second ZIP is still a valid archive with its own marker.
    assert read_zip_marker(second.path) == 'chat-b-marker'


@pytest.mark.parametrize('evil', MALICIOUS_NAMES)
def test_malicious_filenames_are_contained_and_bytes_preserved(managed_root: Path, evil: str):
    payload = f'payload-for-{evil}'.encode()
    record = cu.store_chat_upload(CHAT_A, evil, payload, base_dir=managed_root)
    stored = Path(record.path).resolve()
    chat_dir = (managed_root / CHAT_A).resolve()
    assert stored.parent == chat_dir
    assert stored.is_relative_to(chat_dir)
    assert stored.read_bytes() == payload
    # Nothing escaped the managed root at all.
    for path in managed_root.rglob('*'):
        assert path.resolve().is_relative_to(managed_root.resolve())


def test_two_chats_same_name_zip_are_isolated(managed_root: Path):
    rec_a = cu.store_chat_upload(CHAT_A, 'project.zip', ZIP_A, base_dir=managed_root)
    rec_b = cu.store_chat_upload(CHAT_B, 'project.zip', ZIP_B, base_dir=managed_root)
    assert rec_a.path != rec_b.path
    assert Path(rec_a.path).read_bytes() == ZIP_A
    assert Path(rec_b.path).read_bytes() == ZIP_B
    assert read_zip_marker(rec_a.path) == 'chat-a-marker'
    assert read_zip_marker(rec_b.path) == 'chat-b-marker'
    # The two per-chat directories are siblings and neither contains the other's file.
    assert (managed_root / CHAT_A / 'project.zip').exists()
    assert (managed_root / CHAT_B / 'project.zip').exists()


# ---------------------------------------------------------------------------
# Flagship acceptance scenario: two chats, same ZIP, one disconnect,
# malicious names, path/byte/cleanup verification.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_acceptance_two_chats_same_zip_disconnect_malicious_and_cleanup(managed_root: Path, machine_root: Path):
    machine_dir_a = str(machine_root / 'managed' / CHAT_A)
    machine_dir_b = str(machine_root / 'managed' / CHAT_B)

    # One simulated disconnect on the very first terminal upload, then recovery.
    transport = cu.FlakyTerminalTransport(machine_root, fail_times=1)

    attachments_a = [
        {'name': 'project.zip', 'data': ZIP_A, 'content_type': 'application/zip'},
        {'name': '../../etc/evil-A.zip', 'data': b'evil-A-bytes'},
        {
            'name': 'explicit-report.pdf',
            'data': b'%PDF-1.4 explicit terminal choice',
            'hand_to_terminal': True,
            'content_type': 'application/pdf',
        },
        {'name': 'ordinary-notes.txt', 'data': b'this stays on the extraction flow'},
    ]
    attachments_b = [
        {'name': 'project.zip', 'data': ZIP_B, 'content_type': 'application/zip'},
        {'name': '..\\..\\Windows\\evil-B.zip', 'data': b'evil-B-bytes'},
    ]

    records_a, results_a, dir_a = await cu.prepare_chat_terminal_uploads(
        CHAT_A,
        attachments_a,
        base_dir=managed_root,
        transport=transport,
        machine_directory=machine_dir_a,
        retries=1,
    )
    records_b, results_b, dir_b = await cu.prepare_chat_terminal_uploads(
        CHAT_B,
        attachments_b,
        base_dir=managed_root,
        transport=transport,
        machine_directory=machine_dir_b,
        retries=1,
    )
    assert dir_a == machine_dir_a and dir_b == machine_dir_b

    # One document was classified out of staging for chat A.
    staged_names_a = {r.name for r in records_a}
    assert 'ordinary-notes.txt' not in staged_names_a
    assert {'project.zip', 'evil-A.zip', 'explicit-report.pdf'} <= staged_names_a
    assert {r.name for r in records_b} == {'project.zip', 'evil-B.zip'}

    # All deliveries ultimately succeeded; the dropped upload needed 2 attempts.
    assert all(r.ok for r in results_a), [r.error for r in results_a if not r.ok]
    assert all(r.ok for r in results_b), [r.error for r in results_b if not r.ok]
    flaky_result = results_a[0]  # project.zip was the first upload
    assert flaky_result.attempts == 2
    assert transport.upload_calls >= 4  # A: 3 files (+1 retry), B: 2 files

    # ---- Paths handed to the model are scoped to each chat -----------------
    for result, directory, chat_id in [(r, machine_dir_a, CHAT_A) for r in results_a] + [
        (r, machine_dir_b, CHAT_B) for r in results_b
    ]:
        assert result.machine_path is not None
        assert cu.validate_machine_path(directory, result.machine_path) == result.machine_path
        # The model-visible path's basename is the safe published name.
        assert Path(result.machine_path.replace('\\', '/')).name == result.record.name
        # Local managed path is inside this chat's directory only.
        assert Path(result.record.path).is_relative_to(managed_root / chat_id)

    path_a_zip = next(r.machine_path for r in results_a if r.record.name == 'project.zip')
    path_b_zip = next(r.machine_path for r in results_b if r.record.name == 'project.zip')
    assert path_a_zip != path_b_zip
    assert CHAT_A in path_a_zip and CHAT_B not in path_a_zip
    assert CHAT_B in path_b_zip and CHAT_A not in path_b_zip

    # ---- Bytes on both the managed store and the terminal match ------------
    delivered_a_zip = Path(path_a_zip).read_bytes()
    delivered_b_zip = Path(path_b_zip).read_bytes()
    assert delivered_a_zip == ZIP_A
    assert delivered_b_zip == ZIP_B
    assert read_zip_marker(path_a_zip) == 'chat-a-marker'
    assert read_zip_marker(path_b_zip) == 'chat-b-marker'
    # Malicious-name artifacts landed under safe names with exact bytes.
    evil_a = next(r for r in results_a if r.record.name == 'evil-A.zip')
    evil_b = next(r for r in results_b if r.record.name == 'evil-B.zip')
    assert Path(evil_a.machine_path).read_bytes() == b'evil-A-bytes'
    assert Path(evil_b.machine_path).read_bytes() == b'evil-B-bytes'
    # No traversal artifacts anywhere under either root.
    for base in (managed_root, machine_root):
        for path in base.rglob('*'):
            assert '..' not in path.parts

    # ---- Chat deletion cleans this chat everywhere, leaves the other ------
    cleanup_a = await cu.cleanup_chat_terminal_uploads(
        CHAT_A, base_dir=managed_root, transport=transport, machine_directory=machine_dir_a
    )
    assert cleanup_a['local_removed'] is True and cleanup_a['remote_removed'] is True
    assert not (managed_root / CHAT_A).exists()
    assert not Path(machine_dir_a).exists()
    assert machine_dir_a in transport.deleted_directories
    # Chat B is untouched.
    assert (managed_root / CHAT_B / 'project.zip').exists()
    assert (Path(machine_dir_b) / 'project.zip').read_bytes() == ZIP_B

    # Deleting B (e.g. via the model-layer hook, which never raises) finishes cleanup.
    assert cu.safe_remove_chat_uploads(CHAT_B, base_dir=managed_root) is True
    assert not (managed_root / CHAT_B).exists()
    assert cu.safe_remove_chat_uploads(CHAT_B, base_dir=managed_root) is False
    assert cu.safe_remove_chat_uploads('../nope', base_dir=managed_root) is False


@pytest.mark.asyncio
async def test_terminal_disconnect_exhausted_emits_no_model_path(managed_root: Path, machine_root: Path):
    transport = cu.FlakyTerminalTransport(machine_root, fail_times=10_000)
    records = cu.store_chat_upload(CHAT_A, 'broken.zip', ZIP_A, base_dir=managed_root)
    results = await cu.deliver_records([records], transport, str(machine_root / 'chat' / CHAT_A), retries=0)
    result = results[0]
    assert result.ok is False
    assert result.machine_path is None
    assert 'disconnect' in (result.error or '').lower()
    entry = result.to_entry()
    assert not entry.get('machine_path')
    assert entry['machine_error']
    # The durable staged copy remains available for retry ...
    assert Path(records.path).read_bytes() == ZIP_A
    # ... and chat deletion still cleans up despite the dead terminal.
    cleanup = await cu.cleanup_chat_terminal_uploads(
        CHAT_A,
        base_dir=managed_root,
        transport=transport,
        machine_directory=str(machine_root / 'chat' / CHAT_A),
    )
    assert cleanup['local_removed'] is True
    assert cleanup['remote_removed'] is True  # the flaky transport's delete still works
    assert not (managed_root / CHAT_A).exists()


@pytest.mark.asyncio
async def test_no_transport_uses_local_managed_paths_directly(managed_root: Path):
    records, results, directory = await cu.prepare_chat_terminal_uploads(
        CHAT_A, [{'name': 'local.zip', 'data': ZIP_A}], base_dir=managed_root
    )
    assert directory is None
    assert results[0].ok and results[0].machine_path == records[0].path
    assert Path(results[0].machine_path).read_bytes() == ZIP_A


# ---------------------------------------------------------------------------
# Real HTTP replay against a mock Open Terminal server
# ---------------------------------------------------------------------------


class MockOpenTerminal:
    """Minimal Open Terminal file API rooted at a temp directory."""

    def __init__(self, root: Path):
        self.root = root
        self.runner: web.AppRunner | None = None
        self.site: web.TCPSite | None = None
        self.base_url = ''
        self.uploads: list[dict] = []
        self.drop_once = False
        self.deleted: list[str] = []

    def _map(self, machine_path: str) -> Path:
        # The mock speaks absolute POSIX machine paths; map them under root.
        return (self.root / machine_path.lstrip('/')).resolve()

    async def start(self):
        app = web.Application()
        app.router.add_get('/files/cwd', self._cwd)
        app.router.add_post('/files/mkdir', self._mkdir)
        app.router.add_post('/files/upload', self._upload)
        app.router.add_delete('/files/delete', self._delete)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, '127.0.0.1', 0)
        await self.site.start()
        port = self.site._server.sockets[0].getsockname()[1]  # type: ignore[attr-defined]
        self.base_url = f'http://127.0.0.1:{port}'
        return self

    async def stop(self):
        if self.runner:
            await self.runner.cleanup()

    async def _cwd(self, request: web.Request) -> web.Response:
        return web.json_response({'cwd': '/machine-home/workspace', 'home': '/machine-home'})

    async def _mkdir(self, request: web.Request) -> web.Response:
        body = await request.json()
        path = body.get('path') or ''
        self._map(path).mkdir(parents=True, exist_ok=True)
        return web.json_response({'path': path})

    async def _upload(self, request: web.Request) -> web.Response:
        directory = request.query.get('directory', '')
        if self.drop_once:
            # Simulate the terminal link dropping before any response.
            self.drop_once = False
            await request.read()
            if request.transport is not None:
                request.transport.close()
            return web.Response(status=503)
        reader = await request.multipart()
        filename = None
        content = b''
        async for part in reader:
            if part.name == 'file':
                filename = part.filename
                content = await part.read()
        target_dir = self._map(directory)
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / (filename or 'upload')
        target.write_bytes(content)
        self.uploads.append({'directory': directory, 'filename': filename, 'size': len(content)})
        return web.json_response({'path': f'{directory.rstrip("/")}/{filename}', 'size': len(content)})

    async def _delete(self, request: web.Request) -> web.Response:
        path = request.query.get('path', '')
        self.deleted.append(path)
        target = self._map(path)
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        return web.json_response({'path': path, 'type': 'directory'})


@pytest_asyncio.fixture
async def mock_terminal(machine_root: Path):
    server = await MockOpenTerminal(machine_root / 'terminal-machine').start()
    try:
        yield server
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_http_transport_uploads_bytes_to_chat_managed_directory(mock_terminal, managed_root: Path):
    chat_dir = f'/machine-home/.open-webui/chat-uploads/{CHAT_A}'
    record = cu.store_chat_upload(CHAT_A, 'project.zip', ZIP_A, base_dir=managed_root, content_type='application/zip')
    async with cu.HttpTerminalTransport(mock_terminal.base_url) as transport:
        results = await cu.deliver_records([record], transport, chat_dir, retries=0)
    result = results[0]
    assert result.ok, result.error
    assert result.machine_path == f'{chat_dir}/project.zip'
    # The mock wrote the exact bytes at the mapped per-chat path.
    landed = mock_terminal.root / f'machine-home/.open-webui/chat-uploads/{CHAT_A}/project.zip'
    assert landed.read_bytes() == ZIP_A
    assert read_zip_marker(landed) == 'chat-a-marker'
    assert mock_terminal.uploads[0]['filename'] == 'project.zip'


@pytest.mark.asyncio
async def test_http_transport_survives_one_connection_drop_with_retry(mock_terminal, managed_root: Path):
    chat_dir = f'/machine-home/.open-webui/chat-uploads/{CHAT_B}'
    record = cu.store_chat_upload(CHAT_B, 'project.zip', ZIP_B, base_dir=managed_root)
    mock_terminal.drop_once = True
    async with cu.HttpTerminalTransport(mock_terminal.base_url, timeout=30) as transport:
        results = await cu.deliver_records([record], transport, chat_dir, retries=1, retry_delay=0.01)
    result = results[0]
    assert result.ok, result.error
    assert result.attempts == 2
    landed = mock_terminal.root / f'machine-home/.open-webui/chat-uploads/{CHAT_B}/project.zip'
    assert landed.read_bytes() == ZIP_B


@pytest.mark.asyncio
async def test_http_transport_rejects_path_outside_managed_directory(mock_terminal, managed_root: Path):
    # A malicious/compromised terminal response trying to escape must not be handed out.
    class EvilTransport(cu.HttpTerminalTransport):
        async def upload_file(self, *, directory, name, source, content_type):
            return '/etc/outside-chat/evil.zip'

    record = cu.store_chat_upload(CHAT_A, 'ok.zip', ZIP_A, base_dir=managed_root)
    async with EvilTransport(mock_terminal.base_url) as transport:
        results = await cu.deliver_records([record], transport, f'/machine-home/chat/{CHAT_A}', retries=0)
    assert results[0].ok is False
    assert results[0].machine_path is None
    assert 'outside managed directory' in (results[0].error or '')


@pytest.mark.asyncio
async def test_http_delete_removes_chat_directory(mock_terminal, managed_root: Path):
    chat_dir = f'/machine-home/.open-webui/chat-uploads/{CHAT_A}'
    record = cu.store_chat_upload(CHAT_A, 'project.zip', ZIP_A, base_dir=managed_root)
    async with cu.HttpTerminalTransport(mock_terminal.base_url) as transport:
        await cu.deliver_records([record], transport, chat_dir, retries=0)
        await transport.delete_directory(chat_dir)
    assert mock_terminal.deleted == [chat_dir]
    assert not (mock_terminal.root / f'machine-home/.open-webui/chat-uploads/{CHAT_A}').exists()

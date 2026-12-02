"""Wiring tests for ``machines.upload_chat_managed_files``.

The core directory/naming/cleanup guarantees are covered in
``test_chat_uploads.py``. These tests exercise the real production adapter in
``open_webui.utils.machines`` with ``get_machine_json`` (the single transport
chokepoint used for every machine scheme) replaced by a scripted fake Open
Terminal API. They verify the requirement's routing rules at the integration
boundary:

* archives and explicitly terminal-bound files go to the per-chat managed
  directory under the machine home, with sanitized collision-free names;
* ordinary documents are filtered out and keep the extraction flow;
* browser-direct ``filesystem`` entries keep their managed path;
* terminal unreachability marks entries with ``machine_error`` and no path;
* chat-deletion remote cleanup targets the same per-chat directory.
"""

from __future__ import annotations

from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from open_webui.utils import machines

CHAT_A = '11111111-1111-4111-8111-111111111111'
MANAGED_DIR = f'/home/tester/.open-webui/chat-uploads/{CHAT_A}'


class FakeTerminalAPI:
    """Scripted stand-in for ``machines.get_machine_json``."""

    def __init__(self, *, fail_cwd: bool = False, existing_names=None):
        self.fail_cwd = fail_cwd
        self.calls: list[dict] = []
        self.uploaded: list[dict] = []
        self.deleted: list[str] = []
        self.existing_names = existing_names or ['project.zip']

    async def __call__(self, request, user, metadata, path, extra_params=None, *, file=None, method='GET', body=None):
        self.calls.append({'path': path, 'method': method, 'file': file, 'body': body})
        parts = urlsplit(path)
        query = parse_qs(parts.query)
        if parts.path == '/files/cwd':
            if self.fail_cwd:
                raise ConnectionError('simulated terminal disconnect')
            return {'cwd': '/home/tester/repo', 'home': '/home/tester'}
        if parts.path == '/files/mkdir':
            return {'path': (body or {}).get('path')}
        if parts.path == '/files/list':
            directory = query.get('directory', [''])[0]
            assert directory == MANAGED_DIR
            return {'entries': [{'name': name, 'type': 'file'} for name in self.existing_names]}
        if parts.path == '/files/upload':
            directory = query.get('directory', [''])[0]
            assert directory == MANAGED_DIR
            name = file['name']
            self.uploaded.append({'id': file['id'], 'name': name, 'directory': directory})
            return {'path': f'{directory}/{name}', 'size': 123}
        if parts.path == '/files/delete':
            path_arg = query.get('path', [''])[0]
            self.deleted.append(path_arg)
            return {'path': path_arg, 'type': 'directory'}
        raise AssertionError(f'unexpected terminal path {path}')


@pytest.mark.asyncio
async def test_managed_upload_routes_archives_and_explicit_choice(monkeypatch):
    fake = FakeTerminalAPI()
    monkeypatch.setattr(machines, 'get_machine_json', fake)
    user = SimpleNamespace(id='user-1')
    metadata = {'chat_id': CHAT_A, 'machine_id': 'm_local_1'}

    entries = [
        {'id': 'file-zip-1', 'name': 'project.zip', 'content_type': 'application/zip'},
        {'id': 'file-doc-2', 'name': 'quarterly.pdf', 'content_type': 'application/pdf'},
        {'id': 'file-doc-3', 'name': 'handover.docx', 'hand_to_terminal': True},
        {'id': 'file-evil-4', 'name': '../../etc/evil.zip'},
        {'type': 'filesystem', 'name': 'direct.zip', 'path': f'{MANAGED_DIR}/direct.zip'},
    ]

    await machines.upload_chat_managed_files(None, user, entries, metadata, {})

    uploaded_names = [item['name'] for item in fake.uploaded]
    # The archive collided with the remote listing's project.zip -> (1) suffix.
    assert 'project (1).zip' in uploaded_names
    # Explicit terminal choice is delivered even though it is a .docx.
    assert 'handover.docx' in uploaded_names
    # Malicious traversal name is reduced to its safe basename.
    assert 'evil.zip' in uploaded_names
    # The ordinary PDF stays on the extraction path: never uploaded here.
    assert all(item['id'] != 'file-doc-2' for item in fake.uploaded)
    assert uploaded_names == ['project (1).zip', 'handover.docx', 'evil.zip']

    by_id = {entry['id']: entry for entry in entries if entry.get('id')}
    assert by_id['file-zip-1']['machine_path'] == f'{MANAGED_DIR}/project (1).zip'
    assert 'machine_error' not in by_id['file-zip-1']
    assert by_id['file-doc-3']['machine_path'] == f'{MANAGED_DIR}/handover.docx'
    assert by_id['file-evil-4']['machine_path'] == f'{MANAGED_DIR}/evil.zip'
    # Document entry is untouched by the terminal path.
    assert 'machine_path' not in by_id['file-doc-2']
    assert 'machine_error' not in by_id['file-doc-2']
    # Browser-direct filesystem entry keeps the path it already has.
    fs_entry = next(e for e in entries if e.get('type') == 'filesystem')
    assert fs_entry['machine_path'] == f'{MANAGED_DIR}/direct.zip'

    # Every terminal call targeted the per-chat managed directory, never cwd/repo.
    assert all(call['path'].startswith('/files/') for call in fake.calls)
    upload_call = next(c for c in fake.calls if c['path'].startswith('/files/upload'))
    assert parse_qs(urlsplit(upload_call['path']).query)['directory'] == [MANAGED_DIR]


@pytest.mark.asyncio
async def test_managed_upload_marks_all_terminal_entries_when_terminal_gone(monkeypatch):
    fake = FakeTerminalAPI(fail_cwd=True)
    monkeypatch.setattr(machines, 'get_machine_json', fake)
    metadata = {'chat_id': CHAT_A, 'machine_id': 'm_local_1'}
    entries = [
        {'id': 'file-zip-1', 'name': 'project.zip'},
        {'id': 'file-doc-2', 'name': 'notes.txt'},  # document: filtered before any call
    ]

    await machines.upload_chat_managed_files(None, SimpleNamespace(id='u1'), entries, metadata, {})

    zip_entry = entries[0]
    assert zip_entry.get('machine_path') is None
    assert zip_entry['machine_error']
    # No upload was attempted because cwd resolution failed.
    assert fake.uploaded == []
    # The document is not flagged either.
    assert 'machine_error' not in entries[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'metadata',
    [
        {'chat_id': CHAT_A},  # no machine selected
        {'chat_id': 'temporary:session-1', 'machine_id': 'm1'},  # unsaved/temporary chat
        {'chat_id': 'folder:f1:u1', 'machine_id': 'm1'},  # folder session, not a chat
        {'chat_id': '../escape', 'machine_id': 'm1'},  # invalid chat id
    ],
)
async def test_managed_upload_guards_noop(monkeypatch, metadata):
    fake = FakeTerminalAPI()
    monkeypatch.setattr(machines, 'get_machine_json', fake)
    entries = [{'id': 'f1', 'name': 'a.zip'}]
    await machines.upload_chat_managed_files(None, SimpleNamespace(id='u1'), entries, metadata, {})
    assert fake.calls == []
    assert 'machine_path' not in entries[0] and 'machine_error' not in entries[0]


@pytest.mark.asyncio
async def test_delete_chat_managed_machine_dir_targets_same_directory(monkeypatch):
    fake = FakeTerminalAPI()
    monkeypatch.setattr(machines, 'get_machine_json', fake)
    ok = await machines.delete_chat_managed_machine_dir(None, SimpleNamespace(id='u1'), CHAT_A, 'm_local_1')
    assert ok is True
    assert fake.deleted == [MANAGED_DIR]
    delete_call = next(c for c in fake.calls if c['method'] == 'DELETE')
    assert delete_call['path'].startswith('/files/delete?path=')


@pytest.mark.asyncio
async def test_delete_chat_managed_machine_dir_requires_machine(monkeypatch):
    fake = FakeTerminalAPI()
    monkeypatch.setattr(machines, 'get_machine_json', fake)
    assert await machines.delete_chat_managed_machine_dir(None, SimpleNamespace(id='u1'), CHAT_A, None) is False
    assert fake.calls == []

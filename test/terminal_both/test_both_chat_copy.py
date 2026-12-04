"""Verification for the explicit ``both`` Open Terminal chat-upload mode.

These tests exercise the real copy engine
(``open_webui.utils.terminal_chat_copy``) against the fake Open Terminal
server in ``fake_terminal.py``. They cover:

* mode registration/normalization in ``open_webui.utils.terminals``;
* chat-scoped path construction and path-traversal rejection;
* same-named attachments for two users landing at distinct, isolated paths;
* byte-accurate staging -> move promotion and idempotent reuse;
* cleanup of partial staging files on upload failure and cancellation;
* cross-user / cross-chat access denial at the terminal API boundary;
* prompt-block injection carrying the paths to the model.

The STT/text half of the Both flow is verified by the standalone acceptance
script (``/home/lk/uid530-verify/acceptance_both.py``) with a fake STT
provider; the backend pipeline it reuses is the unchanged Default upload path.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import aiohttp
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / 'backend'
TEST_DIR = Path(__file__).resolve().parent
for path in (str(BACKEND_DIR), str(TEST_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from fake_terminal import FakeTerminal, raw_request  # noqa: E402
from open_webui.utils import terminal_chat_copy as tcc  # noqa: E402


def test_terminal_upload_mode_registers_both() -> None:
    """The backend mode whitelist accepts ``both`` and keeps the old modes."""
    try:
        from open_webui.utils.terminals import TERMINAL_CHAT_UPLOAD_MODES, terminal_chat_uploads
    except Exception as exc:  # noqa: BLE001 - full backend deps absent in lightweight venv
        pytest.skip(f'open_webui.terminals import unavailable in this environment: {exc}')

    assert {'default', 'filesystem', 'both'} <= TERMINAL_CHAT_UPLOAD_MODES
    assert terminal_chat_uploads({'config': {'chat_uploads': 'both'}}) == 'both'
    assert terminal_chat_uploads({'config': {'chat_uploads': 'filesystem'}}) == 'filesystem'
    assert terminal_chat_uploads({'config': {'chat_uploads': 'default'}}) == 'default'
    # Unknown / missing configuration still normalizes to the original default.
    assert terminal_chat_uploads({'config': {'chat_uploads': 'weird'}}) == 'default'
    assert terminal_chat_uploads({}) == 'default'


def test_chat_scoped_directory_and_traversal_guard() -> None:
    directory = tcc.chat_copy_directory('/home/alice/workspace', 'chat-alice-1')
    assert directory == '/home/alice/workspace/.open-webui/chat-files/chat-alice-1'

    windows_directory = tcc.chat_copy_directory('C:\\Users\\alice\\workspace', 'chat-1')
    assert windows_directory.endswith('.open-webui/chat-files/chat-1')
    assert 'C:' in windows_directory

    for bad_chat in ('', '../escape', 'a/b', 'a\\b', '..', 'temporary:session:uuid', 'channel:abc', 'a' * 130):
        with pytest.raises(tcc.TerminalCopyError):
            tcc.validate_chat_id(bad_chat)

    with pytest.raises(tcc.TerminalCopyError):
        tcc.chat_copy_directory('', 'chat-1')
    with pytest.raises(tcc.TerminalCopyError):
        tcc.chat_copy_directory('relative/cwd', 'chat-1')


def test_controlled_names_keep_original_stem_but_never_collide() -> None:
    name_a = tcc.controlled_copy_name('voice.m4a', 'file-alice-1')
    name_b = tcc.controlled_copy_name('voice.m4a', 'file-bob-2')
    assert name_a.startswith('voice-') and name_a.endswith('.m4a')
    assert name_b.startswith('voice-') and name_b.endswith('.m4a')
    assert name_a != name_b
    # Same stored file across turns resolves to the same controlled name.
    assert tcc.controlled_copy_name('voice.m4a', 'file-alice-1') == name_a
    # Path-traversal-ish original names are reduced to a single component.
    safe = tcc.controlled_copy_name('../../etc/passwd', 'fid')
    assert '/' not in safe and '\\' not in safe and '..' not in safe
    assert safe.endswith('passwd') or safe.endswith('.fid') or 'passwd' in safe


@pytest.mark.asyncio
async def test_happy_path_stages_moves_and_preserves_bytes(tmp_path: Path) -> None:
    terminal = FakeTerminal(tmp_path / 'terminal')
    base_url = await terminal.start()
    source = tmp_path / 'voice.m4a'
    payload = b'FAKE-AUDIO-BYTES-FOR-ALICE' * 4
    source.write_bytes(payload)
    session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
    try:
        headers = terminal.headers_for('alice', 'chat-alice-1')
        results = await tcc.copy_chat_attachments(
            session,
            base_url=base_url,
            headers=headers,
            chat_id='chat-alice-1',
            sources=[
                tcc.TerminalCopySource(
                    file_id='file-alice-1',
                    name='voice.m4a',
                    local_path=str(source),
                    content_type='audio/mp4',
                    size=len(payload),
                )
            ],
        )
        assert len(results) == 1
        result = results[0]
        assert result.error is None
        assert result.reused is False
        assert result.size == len(payload)
        assert result.path == ('/alice/workspace/.open-webui/chat-files/chat-alice-1/voice-file-alice-1.m4a')

        final_disk = terminal.map_path(result.path)
        assert final_disk.is_file()
        assert final_disk.read_bytes() == payload
        leftovers = list((terminal.root / 'alice').rglob('*.part-*'))
        assert leftovers == []

        assert terminal.upload_count == 1
        assert terminal.move_count == 1
        uploads = terminal.last_requests('POST', '/files/upload')
        moves = terminal.last_requests('POST', '/files/move')
        assert len(uploads) == 1 and len(moves) == 1
        assert '.part-' in moves[0].json_body['source']
        assert moves[0].json_body['destination'] == result.path
        # Trusted identity headers travel on every call.
        assert all(r.headers.get('x-user-id') == 'alice' for r in terminal.requests)
        assert all(r.headers.get('x-terminal-chat-id') == 'chat-alice-1' for r in terminal.requests)
    finally:
        await session.close()
        await terminal.stop()


@pytest.mark.asyncio
async def test_repeated_turn_reuses_existing_copy(tmp_path: Path) -> None:
    terminal = FakeTerminal(tmp_path / 'terminal')
    base_url = await terminal.start()
    source = tmp_path / 'doc.txt'
    payload = b'# meeting notes\nfake extracted text'
    source.write_bytes(payload)
    session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
    try:
        headers = terminal.headers_for('alice', 'chat-alice-1')
        source_spec = tcc.TerminalCopySource(
            file_id='file-doc-1', name='doc.txt', local_path=str(source), size=len(payload)
        )
        first = await tcc.copy_chat_attachments(
            session, base_url=base_url, headers=headers, chat_id='chat-alice-1', sources=[source_spec]
        )
        second = await tcc.copy_chat_attachments(
            session, base_url=base_url, headers=headers, chat_id='chat-alice-1', sources=[source_spec]
        )
        assert first[0].reused is False
        assert second[0].reused is True
        assert second[0].path == first[0].path
        assert terminal.upload_count == 1
        assert terminal.move_count == 1
    finally:
        await session.close()
        await terminal.stop()


@pytest.mark.asyncio
async def test_upload_failure_cleans_half_written_staging(tmp_path: Path) -> None:
    terminal = FakeTerminal(tmp_path / 'terminal')
    terminal.fail_upload = True
    base_url = await terminal.start()
    source = tmp_path / 'voice.m4a'
    source.write_bytes(b'x' * 100)
    session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
    try:
        headers = terminal.headers_for('alice', 'chat-alice-1')
        results = await tcc.copy_chat_attachments(
            session,
            base_url=base_url,
            headers=headers,
            chat_id='chat-alice-1',
            sources=[tcc.TerminalCopySource(file_id='file-fail-1', name='voice.m4a', local_path=str(source), size=100)],
        )
        assert len(results) == 1
        assert results[0].error and 'Simulated upload failure' in results[0].error
        # The partial staging file written by the fake server must be gone.
        chat_dir = terminal.map_path('/alice/workspace/.open-webui/chat-files/chat-alice-1')
        assert chat_dir.is_dir()
        assert list(chat_dir.iterdir()) == []
        deletes = terminal.last_requests('DELETE', '/files/delete')
        assert any('.part-' in record.query.get('path', '') for record in deletes)
    finally:
        await session.close()
        await terminal.stop()


@pytest.mark.asyncio
async def test_cancellation_cleans_staging(tmp_path: Path) -> None:
    terminal = FakeTerminal(tmp_path / 'terminal')
    terminal.upload_delay = 3.0
    base_url = await terminal.start()
    source = tmp_path / 'voice.m4a'
    source.write_bytes(b'y' * 64)
    session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
    try:
        headers = terminal.headers_for('alice', 'chat-alice-cancel')
        task = asyncio.create_task(
            tcc.copy_chat_attachments(
                session,
                base_url=base_url,
                headers=headers,
                chat_id='chat-alice-cancel',
                sources=[
                    tcc.TerminalCopySource(file_id='file-cancel-1', name='voice.m4a', local_path=str(source), size=64)
                ],
            )
        )
        await asyncio.sleep(0.6)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # The shielded cleanup DELETE lands on the fake server shortly after.
        for _ in range(50):
            part_files = list((terminal.root).rglob('*.part-*'))
            if not part_files and any(
                '.part-' in record.query.get('path', '') for record in terminal.last_requests('DELETE', '/files/delete')
            ):
                break
            await asyncio.sleep(0.1)
        else:
            raise AssertionError('staging artifact was not cleaned up after cancellation')

        assert list(terminal.root.rglob('*.part-*')) == []
    finally:
        await session.close()
        await terminal.stop()


@pytest.mark.asyncio
async def test_two_users_same_name_have_distinct_isolated_paths(tmp_path: Path) -> None:
    """Headline acceptance: fake STT scenario with two users and same-name files."""
    terminal = FakeTerminal(tmp_path / 'terminal')
    terminal.enforce_identity = True
    base_url = await terminal.start()

    alice_audio = tmp_path / 'alice-meeting.mp3'
    bob_audio = tmp_path / 'bob-meeting.mp3'
    alice_audio.write_bytes(b'ALICE-STT-SOURCE-AUDIO')
    bob_audio.write_bytes(b'BOB-STT-SOURCE-AUDIO-DIFFERENT')

    session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
    try:
        alice_headers = terminal.headers_for('alice', 'chat-alice-0001')
        bob_headers = terminal.headers_for('bob', 'chat-bob-0002')

        alice_results = await tcc.copy_chat_attachments(
            session,
            base_url=base_url,
            headers=alice_headers,
            chat_id='chat-alice-0001',
            sources=[
                tcc.TerminalCopySource(
                    file_id='file-alice-a',
                    name='meeting.mp3',
                    local_path=str(alice_audio),
                    content_type='audio/mpeg',
                    size=len(b'ALICE-STT-SOURCE-AUDIO'),
                )
            ],
        )
        bob_results = await tcc.copy_chat_attachments(
            session,
            base_url=base_url,
            headers=bob_headers,
            chat_id='chat-bob-0002',
            sources=[
                tcc.TerminalCopySource(
                    file_id='file-bob-b',
                    name='meeting.mp3',
                    local_path=str(bob_audio),
                    content_type='audio/mpeg',
                    size=len(b'BOB-STT-SOURCE-AUDIO-DIFFERENT'),
                )
            ],
        )

        a = alice_results[0]
        b = bob_results[0]
        assert a.error is None and b.error is None
        # Same original name -> different controlled names and chat directories.
        assert a.path != b.path
        assert 'meeting-file-alice-a.mp3' in a.path
        assert 'meeting-file-bob-b.mp3' in b.path
        assert 'chat-alice-0001' in a.path and 'chat-bob-0002' in b.path
        assert terminal.map_path(a.path).read_bytes() == b'ALICE-STT-SOURCE-AUDIO'
        assert terminal.map_path(b.path).read_bytes() == b'BOB-STT-SOURCE-AUDIO-DIFFERENT'

        # Cross-user access to Alice's copy with Bob's identity is denied.
        cross_user_get = await raw_request(base_url, 'GET', f'/files/view?path={a.path}', bob_headers)
        assert cross_user_get.status == 403
        cross_user_delete = await raw_request(base_url, 'DELETE', f'/files/delete?path={a.path}', bob_headers)
        assert cross_user_delete.status == 403
        assert terminal.map_path(a.path).is_file()  # Alice's copy survived

        # Cross-chat access within Alice: wrong chat header is denied.
        wrong_chat_headers = terminal.headers_for('alice', 'chat-alice-OTHER')
        cross_chat = await raw_request(base_url, 'GET', f'/files/view?path={a.path}', wrong_chat_headers)
        assert cross_chat.status == 403

        # The legitimate owner/chat can read the bytes back.
        ok = await raw_request(base_url, 'GET', f'/files/view?path={a.path}', alice_headers)
        assert ok.status == 200 and ok.body == b'ALICE-STT-SOURCE-AUDIO'
    finally:
        await session.close()
        await terminal.stop()


def test_path_block_and_message_injection() -> None:
    paths = ['/alice/ws/.open-webui/chat-files/c1/voice-fid.m4a']
    block = tcc.format_terminal_copy_block(paths)
    assert '/alice/ws/.open-webui/chat-files/c1/voice-fid.m4a' in block
    assert 'STT' in block

    messages = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'user', 'content': 'transcribed text from fake STT'},
    ]
    tcc.append_terminal_copy_paths(messages, paths)
    assert 'transcribed text from fake STT' in messages[-1]['content']
    assert paths[0] in messages[-1]['content']

    list_messages = [{'role': 'user', 'content': [{'type': 'text', 'text': 'hi'}]}]
    tcc.append_terminal_copy_paths(list_messages, paths)
    assert list_messages[-1]['content'][-1]['type'] == 'text'
    assert paths[0] in list_messages[-1]['content'][-1]['text']

    # No paths / no user message -> no change.
    empty = [{'role': 'assistant', 'content': 'ok'}]
    tcc.append_terminal_copy_paths(empty, paths)
    assert empty[0]['content'] == 'ok'
    assert tcc.append_terminal_copy_paths(messages, []) == messages

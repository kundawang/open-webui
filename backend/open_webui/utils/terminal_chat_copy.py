"""Controlled per-chat copies of chat attachments for the ``both`` upload mode.

Terminal connections can configure how chat attachments reach the Open Terminal
environment (``open_webui.utils.terminals.TERMINAL_CHAT_UPLOAD_MODES``):

* ``default`` — attachments go through Open WebUI's own upload pipeline
  (STT transcription for audio, document extraction and RAG indexing). The
  model receives the extracted text through the usual file context, but no
  copy is placed in the terminal.
* ``filesystem`` — the browser streams the original bytes straight to the
  terminal. Open WebUI never transcribes or extracts them, so the model only
  gets the terminal path.
* ``both`` — the ordinary Open WebUI pipeline runs first (the model receives
  the transcription/extracted text exactly as in ``default`` mode), and this
  module then places a controlled copy of the same attachment inside that
  chat's terminal directory. The model receives both the text and the path.

The copy policy implemented here is deliberately independent of the terminal
server's own behaviour:

* The destination is namespaced by the validated saved chat id under a fixed
  hidden root (``<cwd>/.open-webui/chat-files/<chat_id>/``). Directories of
  different chats never overlap. The surrounding authorization layer
  (``find_terminal_connection``) enforces connection/chat/user access and sends
  the trusted ``X-User-Id`` / ``X-Terminal-Chat-Id`` headers.
* Controlled file names embed the Open WebUI file id, so attachments that share
  an original name (different uploads, chats or users) can never overwrite one
  another.
* Bytes are uploaded under a unique staging name (``.<final>.part-<hex>``) and
  promoted with ``/files/move`` only after the whole body is accepted. Every
  failure or cancellation removes the staging path (and a target this attempt
  created), so no half-written file is left behind.

The HTTP calls accept any aiohttp-like session (a real ``aiohttp.ClientSession``
or the Tether ``RelayClient``) so the same engine drives managed terminal
servers and tethered devices.
"""

import asyncio
import logging
import ntpath
import posixpath
import re
import uuid
from contextlib import suppress
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import aiohttp

log = logging.getLogger(__name__)

BOTH_CHAT_UPLOAD_MODE = 'both'

# Hidden, fixed namespace inside the terminal working directory. The leading
# dot keeps the controlled copies out of ordinary directory listings and the
# FileNav tree unless hidden files are shown.
CHAT_COPY_ROOT = '.open-webui'
CHAT_COPY_SUBDIR = 'chat-files'

MAX_STEM_LENGTH = 64
MAX_SUFFIX_LENGTH = 16
CLEANUP_TIMEOUT_SECONDS = 20

# Saved chat ids are UUIDs (or caller-generated safe identifiers). Anything that
# could carry a path separator, traversal segment or control character is
# rejected before it is interpolated into a terminal path.
_SAFE_CHAT_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
_UNSAFE_NAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_SUFFIX_CHARS_RE = re.compile(r'[^A-Za-z0-9.]')
_WS_RE = re.compile(r'\s+')


class TerminalCopyError(RuntimeError):
    """Raised when a controlled terminal copy cannot be completed."""

    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class TerminalCopySource:
    """One Open WebUI file whose stored bytes should be copied to the terminal."""

    file_id: str
    name: str
    local_path: str
    content_type: str = 'application/octet-stream'
    size: int | None = None


@dataclass(frozen=True)
class TerminalCopyResult:
    file_id: str
    name: str
    path: str
    directory: str
    size: int
    reused: bool = False
    error: str | None = None

    def as_entry_update(self) -> dict[str, Any]:
        if self.error:
            return {'terminal_error': self.error}
        return {'terminal_path': self.path, 'terminal_copy': True}


def validate_chat_id(chat_id: str | None) -> str:
    """Return *chat_id* when it is a safe, saved-chat-scoped path component."""
    if not isinstance(chat_id, str) or not _SAFE_CHAT_ID_RE.fullmatch(chat_id):
        raise TerminalCopyError('A saved chat id is required for the Both terminal upload mode.')
    return chat_id


def split_attachment_name(name: str) -> tuple[str, str]:
    """Split an attachment's original name into a safe stem and suffix.

    Path components and characters unsafe on POSIX/Windows terminals are removed
    or replaced; the suffix is restricted to alphanumerics and dots.
    """
    raw = str(name or 'attachment')
    # Drop any directory portion (both POSIX and Windows separators).
    raw = raw.replace('\\', '/').split('/')[-1]
    raw = ''.join(ch for ch in raw if ord(ch) >= 32 and ch != '\x7f')
    raw = _UNSAFE_NAME_CHARS_RE.sub('_', raw).strip() or 'attachment'

    dot = raw.rfind('.')
    if dot > 0:
        stem, suffix = raw[:dot], raw[dot:]
    else:
        stem, suffix = raw, ''

    stem = _WS_RE.sub(' ', stem).strip(' ._')[:MAX_STEM_LENGTH].rstrip(' ._') or 'attachment'
    suffix = _SUFFIX_CHARS_RE.sub('', suffix)[:MAX_SUFFIX_LENGTH]
    return stem, suffix


def controlled_copy_name(original_name: str | None, file_id: str) -> str:
    """Build the collision-free controlled file name for one attachment.

    The Open WebUI file id is globally unique and stable for the stored upload,
    so same-named attachments map to distinct names while repeated turns for
    the same attachment map to the same name (idempotent reuse).
    """
    safe_id = re.sub(r'[^A-Za-z0-9_-]', '', str(file_id or ''))[:64] or uuid.uuid4().hex
    stem, suffix = split_attachment_name(original_name)
    return f'{stem}-{safe_id}{suffix}'


def chat_copy_directory(cwd: str | None, chat_id: str | None) -> str:
    """Return the absolute terminal directory reserved for *chat_id* copies."""
    if not isinstance(cwd, str) or not cwd.strip():
        raise TerminalCopyError('Terminal working directory is unavailable.')
    if not (posixpath.isabs(cwd) or ntpath.isabs(cwd)):
        raise TerminalCopyError('Terminal working directory is not an absolute path.')
    safe_chat_id = validate_chat_id(chat_id)
    base = cwd.rstrip('/').rstrip('\\') or '/'
    return posixpath.join(base, CHAT_COPY_ROOT, CHAT_COPY_SUBDIR, safe_chat_id)


def build_copy_paths(cwd: str | None, chat_id: str | None, original_name: str | None, file_id: str):
    """Return ``(directory, final_name, final_path, staging_name, staging_path)``."""
    directory = chat_copy_directory(cwd, chat_id)
    final_name = controlled_copy_name(original_name, file_id)
    final_path = posixpath.join(directory, final_name)
    staging_name = f'.{final_name}.part-{uuid.uuid4().hex[:12]}'
    staging_path = posixpath.join(directory, staging_name)
    return directory, final_name, final_path, staging_name, staging_path


def format_terminal_copy_block(paths: list[str]) -> str:
    """Format the prompt block that hands the model the controlled copy paths."""
    paths = [path for path in paths if isinstance(path, str) and path]
    if not paths:
        return ''
    lines = '\n'.join(f'- {path}' for path in paths)
    return (
        'Attached files processed by Open WebUI (their STT transcription or document '
        'extraction is included in the file context) also have controlled copies in this '
        "chat's terminal directory. Use these paths with the terminal tools when you need "
        'to read, run, or further process the files:\n'
        f'{lines}'
    )


def append_terminal_copy_paths(messages: list[dict], paths: list[str]) -> list[dict]:
    """Append the copy-path block to the last user message (string or list content)."""
    block = format_terminal_copy_block(paths)
    if not block or not isinstance(messages, list):
        return messages
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get('role') != 'user':
            continue
        content = message.get('content')
        if isinstance(content, str):
            message['content'] = f'{content.rstrip()}\n\n{block}' if content.strip() else block
        elif isinstance(content, list):
            content.append({'type': 'text', 'text': block})
        else:
            message['content'] = block
        break
    return messages


def _build_request_kwargs(
    headers: dict,
    *,
    json_body: dict | None,
    data: Any,
    params: dict | None,
    cookies: dict | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {'headers': headers}
    for key, value in (('json', json_body), ('data', data), ('params', params), ('cookies', cookies)):
        if value is not None:
            kwargs[key] = value
    return kwargs


async def _error_detail(response: Any) -> str:
    try:
        payload = await response.json()
    except Exception:  # noqa: BLE001 - best-effort error body
        with suppress(Exception):
            return (await response.text())[:500]
        return ''
    if isinstance(payload, dict):
        return str(payload.get('detail') or payload.get('error') or '')
    return ''


async def _decode_response(response: Any) -> Any:
    status = getattr(response, 'status', None) or 0
    if not 200 <= status < 300:
        detail = await _error_detail(response)
        raise TerminalCopyError(detail or f'Terminal request failed with HTTP {status}', status=status)
    if status == 204:
        return None
    try:
        return await response.json()
    except Exception:  # noqa: BLE001 - some endpoints return empty bodies
        return None


async def _request_json(
    session: Any,
    method: str,
    url: str,
    headers: dict,
    *,
    json_body: dict | None = None,
    data: Any = None,
    params: dict | None = None,
    cookies: dict | None = None,
) -> Any:
    """Issue an aiohttp-like request and decode a JSON response.

    Non-2xx responses raise :class:`TerminalCopyError` carrying the server
    detail. Cancellation is never converted into a copy error.
    """
    kwargs = _build_request_kwargs(headers, json_body=json_body, data=data, params=params, cookies=cookies)
    try:
        async with session.request(method, url, **kwargs) as response:
            return await _decode_response(response)
    except TerminalCopyError:
        raise
    except asyncio.CancelledError:
        raise
    except (aiohttp.ClientError, OSError, TimeoutError) as exc:
        raise TerminalCopyError(f'Terminal connection error: {type(exc).__name__}: {exc}') from exc


async def _delete_path(session: Any, base_url: str, headers: dict, cookies: dict | None, path: str) -> None:
    await _request_json(
        session,
        'DELETE',
        f'{base_url}/files/delete?path={quote(path, safe="")}',
        headers,
        cookies=cookies,
    )


async def cleanup_paths(
    session: Any,
    base_url: str,
    headers: dict,
    cookies: dict | None,
    paths: list[str],
) -> None:
    """Best-effort deletion of leftover staging/target paths, bounded and shielded.

    Runs even when the calling copy was cancelled: the cleanup itself is wrapped
    in a shielded, timed task so a second cancellation cannot skip it.
    """
    unique_paths = [path for path in dict.fromkeys(paths) if path]
    if not unique_paths:
        return

    async def _remove_all() -> None:
        for path in unique_paths:
            try:
                await _delete_path(session, base_url, headers, cookies, path)
                log.info('Cleaned up terminal copy artifact: %s', path)
            except Exception as exc:  # noqa: BLE001 - cleanup must never mask the original error
                log.warning('Failed to clean up terminal copy artifact %s: %s', path, type(exc).__name__)

    try:
        await asyncio.wait_for(asyncio.shield(asyncio.create_task(_remove_all())), timeout=CLEANUP_TIMEOUT_SECONDS)
    except BaseException:  # noqa: BLE001 - cancellation/timeout must not escape cleanup
        log.debug('Terminal copy cleanup did not finish for %s', unique_paths, exc_info=True)


async def fetch_cwd(session: Any, base_url: str, headers: dict, cookies: dict | None) -> str:
    data = await _request_json(session, 'GET', f'{base_url}/files/cwd', headers, cookies=cookies)
    cwd = data.get('cwd') if isinstance(data, dict) else None
    if not isinstance(cwd, str) or not cwd.strip():
        raise TerminalCopyError('Terminal working directory is unavailable.')
    return cwd


async def ensure_directory(session: Any, base_url: str, headers: dict, cookies: dict | None, directory: str) -> None:
    """Create the chat copy directory; an already-existing directory is success."""
    try:
        await _request_json(
            session,
            'POST',
            f'{base_url}/files/mkdir',
            {**headers, 'Content-Type': 'application/json'},
            json_body={'path': directory},
            cookies=cookies,
        )
    except TerminalCopyError as exc:
        if exc.status in (400, 409) and _is_already_exists_message(str(exc)):
            return
        raise


def _is_already_exists_message(detail: str) -> bool:
    lowered = (detail or '').lower()
    return any(token in lowered for token in ('already exist', 'exists', 'file exists', 'directory exists', '已存在'))


async def list_directory(
    session: Any, base_url: str, headers: dict, cookies: dict | None, directory: str
) -> dict[str, dict]:
    data = await _request_json(
        session,
        'GET',
        f'{base_url}/files/list?directory={quote(directory, safe="")}',
        headers,
        cookies=cookies,
    )
    entries = data.get('entries') if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return {}
    result: dict[str, dict] = {}
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get('name'), str):
            result[entry['name']] = entry
    return result


def _entry_size(entry: dict | None) -> int | None:
    if not isinstance(entry, dict):
        return None
    size = entry.get('size')
    try:
        return int(size) if size is not None else None
    except (TypeError, ValueError):
        return None


async def _upload_staging(
    session: Any,
    base_url: str,
    headers: dict,
    cookies: dict | None,
    directory: str,
    staging_name: str,
    source: TerminalCopySource,
) -> dict:
    form = aiohttp.FormData()
    with open(source.local_path, 'rb') as handle:
        form.add_field(
            'file',
            handle,
            filename=staging_name,
            content_type=source.content_type or 'application/octet-stream',
        )
        return (
            await _request_json(
                session,
                'POST',
                f'{base_url}/files/upload?directory={quote(directory, safe="")}',
                headers,
                data=form,
                cookies=cookies,
            )
            or {}
        )


async def _move(
    session: Any, base_url: str, headers: dict, cookies: dict | None, source_path: str, destination: str
) -> None:
    await _request_json(
        session,
        'POST',
        f'{base_url}/files/move',
        {**headers, 'Content-Type': 'application/json'},
        json_body={'source': source_path, 'destination': destination},
        cookies=cookies,
    )


async def copy_one(
    session: Any,
    *,
    base_url: str,
    headers: dict,
    cookies: dict | None,
    cwd: str,
    chat_id: str,
    source: TerminalCopySource,
) -> TerminalCopyResult:
    """Copy a single attachment into its chat-scoped controlled directory.

    Raises :class:`TerminalCopyError` (or ``asyncio.CancelledError``) after
    removing any staging artifact.
    """
    directory, final_name, final_path, staging_name, staging_path = build_copy_paths(
        cwd, chat_id, source.name, source.file_id
    )

    await ensure_directory(session, base_url, headers, cookies, directory)

    existing = await list_directory(session, base_url, headers, cookies, directory)
    current = existing.get(final_name)
    current_size = _entry_size(current)
    if current is not None and source.size is not None and current_size == source.size:
        # Same attachment already copied in an earlier turn/retry: stay idempotent.
        return TerminalCopyResult(
            file_id=source.file_id,
            name=final_name,
            path=final_path,
            directory=directory,
            size=source.size,
            reused=True,
        )
    if current is not None:
        # A differently-sized copy from an interrupted/older attempt is replaced.
        await _delete_path(session, base_url, headers, cookies, final_path)

    try:
        await _upload_staging(session, base_url, headers, cookies, directory, staging_name, source)
    except BaseException:
        # The server may have created a partial staging file before the failure.
        await cleanup_paths(session, base_url, headers, cookies, [staging_path])
        raise

    try:
        await _move(session, base_url, headers, cookies, staging_path, final_path)
    except BaseException:
        # Promotion failed: remove the staged bytes and any target we cleared.
        await cleanup_paths(session, base_url, headers, cookies, [staging_path, final_path])
        raise

    size = source.size
    if size is None:
        latest = await list_directory(session, base_url, headers, cookies, directory)
        size = _entry_size(latest.get(final_name)) or 0
    log.info('Copied attachment %s to terminal chat directory %s (%s bytes)', source.file_id, final_path, size)
    return TerminalCopyResult(
        file_id=source.file_id,
        name=final_name,
        path=final_path,
        directory=directory,
        size=size or 0,
    )


async def copy_chat_attachments(
    session: Any,
    *,
    base_url: str,
    headers: dict,
    chat_id: str,
    sources: list[TerminalCopySource],
    cookies: dict | None = None,
    cwd: str | None = None,
) -> list[TerminalCopyResult]:
    """Copy all *sources* into *chat_id*'s terminal directory.

    Each attachment is isolated: a failure (or cancellation cleanup) for one
    does not prevent the others. Cancellation propagates after the in-flight
    artifact cleanup.
    """
    if not sources:
        return []
    resolved_cwd = cwd or await fetch_cwd(session, base_url, headers, cookies)
    results: list[TerminalCopyResult] = []
    for source in sources:
        try:
            results.append(
                await copy_one(
                    session,
                    base_url=base_url,
                    headers=headers,
                    cookies=cookies,
                    cwd=resolved_cwd,
                    chat_id=chat_id,
                    source=source,
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - record per-attachment failure
            log.warning(
                'Both-mode terminal copy failed for file %s: %s',
                source.file_id,
                type(exc).__name__,
            )
            results.append(
                TerminalCopyResult(
                    file_id=source.file_id,
                    name=controlled_copy_name(source.name, source.file_id),
                    path='',
                    directory=chat_copy_directory(resolved_cwd, chat_id),
                    size=source.size or 0,
                    error=str(exc) or type(exc).__name__,
                )
            )
    return results

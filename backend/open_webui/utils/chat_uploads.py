"""Managed per-chat upload directories for terminal ("Open Terminal") attachments.

When a tool/agent chat is attached to a machine running Open Terminal, raw files
that the model is expected to use on that machine must not be dropped into the
terminal's current working directory (often a git repository): switching the
terminal to another repository leaves the uploaded files behind and the repo
working tree is polluted.

Instead every saved chat gets its own managed directory::

    <DATA_DIR>/chat_uploads/<chat_id>/<safe-unique-name>

Attachments that are explicitly handed to the terminal (``hand_to_terminal`` /
``type == 'filesystem'``) and archives that document extraction cannot parse
as text (``.zip``, ``.tar.gz``, ``.7z``, ...) are stored byte-for-byte in that
directory. Ordinary documents keep going through the existing retrieval /
extraction pipeline and are never staged here.

The module is transport-agnostic: the local directory is the durable system of
record, and a :class:`TerminalTransport` mirrors the staged files into the
machine's own per-chat directory for remote terminals. All naming, collision,
traversal and cleanup policy lives here so it is deterministic and testable
without a running server.

Guarantees
----------
* Chat ids are strict single path segments; a chat directory can never escape
  the managed root and one chat can never address another chat's directory.
* Upload filenames are reduced to a safe single segment (``../``, ``..\\``,
  absolute paths, NUL and control characters are neutralised).
* Duplicate names never overwrite: the first keeps the name, later ones get a
  deterministic ``stem (n).ext`` suffix and every publish uses ``O_EXCL``.
* Bytes are written atomically-ish (exclusive create + fsync); the returned
  record carries a sha256 and size so callers can verify integrity.
* Chat deletion removes the whole per-chat directory (idempotent). A terminal
  disconnect during delivery is a per-file failure with no model-visible path;
  the staged bytes stay available for retry and cleanup still runs.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import posixpath
import re
import shutil
import stat
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol, runtime_checkable

log = logging.getLogger(__name__)

CHAT_UPLOADS_DIRNAME = 'chat_uploads'
MACHINE_CHAT_UPLOADS_DIRNAME = '.open-webui/chat-uploads'

# Saved Open WebUI chat ids are UUIDs (or otherwise short opaque ids). Anything
# with a separator, a colon-prefixed session kind (temporary:/channel:/folder:)
# or weird characters is refused as a directory key rather than silently
# mapped onto a path.
CHAT_ID_PATTERN = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')

# Session kinds that never get a persistent per-chat directory.
NON_MANAGED_CHAT_PREFIXES = ('temporary:', 'local:', 'channel:', 'folder:')

# Archives / compressed packages: document loaders do not extract these as
# readable text in the chat pipeline, so they are delivered to the terminal raw.
TERMINAL_ARCHIVE_SUFFIXES = frozenset(
    {
        '.zip',
        '.zipx',
        '.tar',
        '.gz',
        '.tgz',
        '.gz2',
        '.bz2',
        '.tbz2',
        '.bzip2',
        '.xz',
        '.txz',
        '.lz',
        '.lzma',
        '.tlz',
        '.zst',
        '.tzst',
        '.7z',
        '.rar',
        '.cab',
        '.arj',
        '.lzh',
        '.lha',
        '.jar',
        '.war',
        '.ear',
        '.apk',
        '.aab',
        '.ipa',
        '.deb',
        '.rpm',
        '.pkg',
        '.dmg',
        '.iso',
        '.img',
        '.vhd',
        '.vhdx',
    }
)

TERMINAL_ARCHIVE_CONTENT_TYPES = frozenset(
    {
        'application/zip',
        'application/x-zip',
        'application/x-zip-compressed',
        'application/java-archive',
        'application/gzip',
        'application/x-gzip',
        'application/tar',
        'application/x-tar',
        'application/x-tgz',
        'application/x-bzip',
        'application/x-bzip2',
        'application/x-xz',
        'application/x-lzma',
        'application/zstd',
        'application/x-zstd',
        'application/x-7z-compressed',
        'application/vnd.7z',
        'application/vnd.rar',
        'application/x-rar',
        'application/x-rar-compressed',
        'application/vnd.ms-cab-compressed',
        'application/x-debian-package',
        'application/x-rpm',
        'application/x-iso9660-image',
        'application/x-apple-diskimage',
    }
)

# Entry flags / types that mean "this attachment is explicitly meant for the
# terminal rather than document extraction".
TERMINAL_FLAG_KEYS = ('hand_to_terminal', 'to_terminal', 'terminal_delivery', 'deliver_to_terminal')
TERMINAL_TYPES = frozenset({'filesystem', 'terminal'})

MAX_FILENAME_STEM = 120
MAX_FILENAME_SUFFIX = 24
MAX_NAME_LENGTH = MAX_FILENAME_STEM + MAX_FILENAME_SUFFIX + 10

_CHUNK_SIZE = 64 * 1024


class ChatUploadError(ValueError):
    """Base class for managed chat upload failures."""


class InvalidChatIdError(ChatUploadError):
    """A chat id cannot safely name a per-chat directory."""


class UnsafeFilenameError(ChatUploadError):
    """A filename cannot be made into a safe single path segment."""


class ChatTerminalError(ChatUploadError):
    """Terminal delivery failed."""


class ChatTerminalDisconnected(ChatTerminalError):
    """The terminal connection dropped (relay closed, machine unreachable)."""


class ChatTerminalPathError(ChatTerminalError):
    """The terminal returned a path outside the chat's managed directory."""


@dataclass(frozen=True)
class UploadRecord:
    """One file safely staged in a chat's managed directory."""

    chat_id: str
    name: str
    path: str
    relative_path: str
    sha256: str
    size: int
    content_type: str | None = None
    route: str = 'terminal'

    def to_dict(self) -> dict:
        return {
            'chat_id': self.chat_id,
            'name': self.name,
            'path': self.path,
            'relative_path': self.relative_path,
            'sha256': self.sha256,
            'size': self.size,
            'content_type': self.content_type,
            'route': self.route,
        }


@dataclass
class DeliveryResult:
    """Outcome of mirroring one :class:`UploadRecord` to a terminal."""

    record: UploadRecord
    ok: bool
    machine_path: str | None = None
    error: str | None = None
    attempts: int = 1

    def to_entry(self) -> dict:
        """Merge into the chat file entry shape consumed by the chat pipeline."""
        entry = {
            'name': self.record.name,
            'path': self.machine_path or self.record.path,
            'machine_path': self.machine_path,
            'chat_upload_path': self.record.path,
            'sha256': self.record.sha256,
            'size': self.record.size,
            'route': self.record.route,
        }
        if not self.ok:
            entry['machine_path'] = None
            entry['machine_error'] = self.error or 'Upload to the selected terminal failed.'
        return entry


@dataclass
class ChatUploadPlan:
    """Classification result for one attachment."""

    name: str
    route: str  # 'terminal' or 'document'
    reason: str
    content_type: str | None = None
    hand_to_terminal: bool = False


# ---------------------------------------------------------------------------
# Path / name safety
# ---------------------------------------------------------------------------


def default_upload_root() -> Path:
    """The managed root: ``$DATA_DIR/chat_uploads`` with a source-tree fallback.

    Read at call time so tests that set ``DATA_DIR`` (or
    ``OPEN_WEBUI_CHAT_UPLOAD_DIR``) after import still get the right root.
    """
    override = os.environ.get('OPEN_WEBUI_CHAT_UPLOAD_DIR')
    if override:
        return Path(override).expanduser().resolve()
    data_dir = os.environ.get('DATA_DIR')
    if data_dir:
        return (Path(data_dir).expanduser() / CHAT_UPLOADS_DIRNAME).resolve()
    # backend/open_webui/utils/chat_uploads.py -> backend/data/chat_uploads
    return (Path(__file__).resolve().parents[2] / 'data' / CHAT_UPLOADS_DIRNAME).resolve()


def validate_chat_id(chat_id: str | None) -> str:
    if not isinstance(chat_id, str) or not CHAT_ID_PATTERN.match(chat_id):
        raise InvalidChatIdError(f'Invalid chat id for a managed upload directory: {chat_id!r}')
    return chat_id


def _split_extension(name: str) -> tuple[str, str]:
    """Split a name into stem/suffix, keeping multi-part archive suffixes.

    ``foo.tar.gz`` -> ``('foo.tar', '.gz')`` so collision suffixes read
    ``foo.tar (1).gz`` and the archive kind stays detectable from the suffix.
    """
    suffix = Path(name).suffix
    stem = name[: len(name) - len(suffix)] if suffix else name
    if len(suffix) > MAX_FILENAME_SUFFIX:
        suffix = suffix[:MAX_FILENAME_SUFFIX]
    return stem, suffix


def sanitize_filename(filename: str | None, *, fallback: str = 'upload') -> str:
    """Reduce an untrusted filename to a safe, deterministic single segment.

    The original display name is preserved as much as possible (including
    Unicode, spaces and the extension). Path separators (both POSIX and
    Windows), NUL/control characters and Windows-illegal characters are
    replaced. A name that collapses to nothing (e.g. ``../..``) becomes
    ``fallback`` with the original extension when one is recoverable.

    The result never contains a path separator and never equals ``.``/``..``.
    """
    if not isinstance(filename, str) or not filename.strip():
        return fallback

    # Normalise Windows separators then keep only the final path segment:
    # '/etc/passwd' -> 'passwd', '..\\..\\evil.zip' -> 'evil.zip'.
    name = filename.replace('\\', '/')
    name = name.split('/')[-1]

    # Drop NUL and C0/DEL control characters (also covers newline injection).
    name = ''.join(ch for ch in name if ord(ch) >= 0x20 and ord(ch) != 0x7F)

    # Characters that are illegal on Windows or otherwise path-hostile.
    name = re.sub(r'[<>:"|?*\x00-\x1f]', '_', name)
    # Collapse whitespace runs but keep single spaces.
    name = re.sub(r'\s+', ' ', name).strip()
    # Windows strips trailing dots/spaces from names; do the same for the
    # published segment so the on-disk name is the one we report.
    name = name.rstrip(' .')

    if not name or name in ('.', '..'):
        # Try to salvage an extension from the raw final segment.
        raw_suffix = Path(filename.replace('\\', '/').split('/')[-1]).suffix
        raw_suffix = re.sub(r'[^A-Za-z0-9.]', '', raw_suffix)[:MAX_FILENAME_SUFFIX]
        name = f'{fallback}{raw_suffix.lower()}' if raw_suffix else fallback

    stem, suffix = _split_extension(name)
    # Windows reserves device names even with an extension (CON.zip, NUL.txt,
    # COM1.log, ...); a terminal on Windows could refuse or mis-handle them.
    if stem.upper().rstrip('. ') in WINDOWS_RESERVED_NAMES:
        stem = f'{stem}_safe'
    if len(stem) > MAX_FILENAME_STEM:
        stem = stem[:MAX_FILENAME_STEM].rstrip(' .')
    name = f'{stem}{suffix}'
    if len(name) > MAX_NAME_LENGTH:
        name = name[:MAX_NAME_LENGTH]
    return name


WINDOWS_RESERVED_NAMES = frozenset(
    {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}
)


def ensure_within(root: Path, target: Path) -> Path:
    """Resolve ``target`` and assert it stays inside resolved ``root``."""
    root_resolved = root.resolve()
    target_resolved = target.resolve()
    if target_resolved != root_resolved and root_resolved not in target_resolved.parents:
        raise ChatUploadError(f'Path escapes managed upload root: {target!r} outside {root_resolved!r}')
    return target_resolved


def chat_upload_dir(chat_id: str, base_dir: str | Path | None = None, *, create: bool = True) -> Path:
    """Return (and optionally create with 0700) a chat's managed directory."""
    chat_id = validate_chat_id(chat_id)
    root = Path(base_dir).expanduser() if base_dir is not None else default_upload_root()
    root = root.resolve()
    directory = root / chat_id
    ensure_within(root, directory)
    if create:
        directory.mkdir(parents=True, exist_ok=True)
        with suppress(OSError):
            os.chmod(directory, stat.S_IRWXU)  # 0700: only the service user
    return directory


def unique_display_name(filename: str, existing_names) -> str:
    """Deterministic ``stem (n).ext`` name not present in ``existing_names``.

    ``existing_names`` is any iterable of current basenames (a local directory
    listing or a terminal ``/files/list`` response).
    """
    safe = sanitize_filename(filename)
    names = set(existing_names or ())
    if safe not in names:
        return safe
    stem, suffix = _split_extension(safe)
    counter = 1
    while True:
        candidate = f'{stem} ({counter}){suffix}'
        if candidate not in names:
            return candidate
        counter += 1


def resolve_unique_name(directory: Path, filename: str) -> str:
    """Deterministic collision-free name using the ``stem (n).ext`` policy.

    This is the same policy the browser uploader uses, so behaviour is
    consistent across the direct-to-machine and managed paths.
    """
    return unique_display_name(filename, (path.name for path in directory.iterdir() if path.is_file()))


def validate_machine_path(machine_dir: str, path: str) -> str:
    """Assert a terminal-returned path is inside the chat's machine directory.

    Uses POSIX path semantics because Open WebUI's managed machine area is
    addressed with ``posixpath`` (see ``save_tool_result_to_machine``).
    """
    if not isinstance(path, str) or not path:
        raise ChatTerminalPathError('Terminal returned an empty path')
    base = posixpath.normpath(machine_dir)
    target = posixpath.normpath(path)
    if target != base and not target.startswith(base.rstrip('/') + '/'):
        raise ChatTerminalPathError(f'Terminal path {path!r} is outside managed directory {base!r}')
    return target


def machine_chat_upload_directory(machine_home: str | None, chat_id: str) -> str:
    """Deterministic per-chat managed directory on a terminal machine."""
    chat_id = validate_chat_id(chat_id)
    base = (machine_home or '').strip() or '~'
    if base == '~':
        return posixpath.join(MACHINE_CHAT_UPLOADS_DIRNAME, chat_id)
    return posixpath.join(base, MACHINE_CHAT_UPLOADS_DIRNAME, chat_id)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def is_archive_filename(name: str | None) -> bool:
    if not isinstance(name, str):
        return False
    lowered = name.lower()
    return any(lowered.endswith(suffix) for suffix in TERMINAL_ARCHIVE_SUFFIXES)


def is_archive_content_type(content_type: str | None) -> bool:
    if not isinstance(content_type, str):
        return False
    # Content types may include parameters ("application/zip; charset=...").
    main = content_type.split(';', 1)[0].strip().lower()
    return (
        main in TERMINAL_ARCHIVE_CONTENT_TYPES
        or main.startswith('application/x-')
        and ('zip' in main or 'tar' in main or 'compress' in main or '7z' in main or 'rar' in main)
    )


def attachment_explicitly_terminal(attachment: dict) -> bool:
    if not isinstance(attachment, dict):
        return False
    if str(attachment.get('type') or '').lower() in TERMINAL_TYPES:
        return True
    for key in TERMINAL_FLAG_KEYS:
        value = attachment.get(key)
        if value is True or (isinstance(value, str) and value.strip().lower() in {'1', 'true', 'yes', 'terminal'}):
            return True
    return False


def classify_attachment(
    name: str | None = None,
    content_type: str | None = None,
    *,
    hand_to_terminal: bool = False,
    attachment: dict | None = None,
) -> ChatUploadPlan:
    """Decide whether an attachment goes to the terminal raw or document extraction.

    Explicit terminal hand-off always routes to the managed terminal directory.
    Archives are routed there automatically because the document pipeline does
    not parse them as documents. Everything else stays on the extraction path.
    """
    if attachment is not None:
        name = name or attachment.get('name') or attachment.get('filename')
        if content_type is None:
            meta = attachment.get('meta')
            if isinstance(meta, dict):
                content_type = meta.get('content_type')
            content_type = content_type or attachment.get('content_type')
        hand_to_terminal = hand_to_terminal or attachment_explicitly_terminal(attachment)

    if hand_to_terminal:
        return ChatUploadPlan(
            name=name or 'upload',
            route='terminal',
            reason='explicit_terminal',
            content_type=content_type,
            hand_to_terminal=True,
        )
    if is_archive_filename(name) or is_archive_content_type(content_type):
        return ChatUploadPlan(
            name=name or 'upload',
            route='terminal',
            reason='archive_unsupported_by_extraction',
            content_type=content_type,
            hand_to_terminal=False,
        )
    return ChatUploadPlan(
        name=name or '',
        route='document',
        reason='document_extraction',
        content_type=content_type,
        hand_to_terminal=False,
    )


def partition_attachments(attachments: list[dict]) -> tuple[list[dict], list[ChatUploadPlan]]:
    """Split file entries into terminal-bound and document-bound."""
    terminal: list[dict] = []
    plans: list[ChatUploadPlan] = []
    for entry in attachments or []:
        plan = classify_attachment(attachment=entry)
        plans.append(plan)
        if plan.route == 'terminal':
            terminal.append(entry)
    return terminal, plans


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


def _read_source(source) -> bytes | BinaryIO | Path:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, (str, Path)):
        return Path(source)
    return source  # binary file-like


def _open_exclusive(directory: Path, safe_name: str) -> tuple[int, Path, str]:
    """Open ``directory/<name>`` with O_EXCL, advancing the collision suffix.

    Returns ``(fd, path, published_name)``. Never overwrites an existing file.
    """
    stem, suffix = _split_extension(safe_name)
    candidate = safe_name
    for counter in range(10_001):
        try:
            fd = os.open(directory / candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            return fd, directory / candidate, candidate
        except FileExistsError:
            candidate = f'{stem} ({counter + 1}){suffix}'
    raise ChatUploadError('Too many name collisions in chat upload directory')


def _write_source(fd: int, source: bytes | BinaryIO | Path, digest: hashlib._Hash) -> int:
    """Stream ``source`` into ``fd`` while updating ``digest``; return byte count."""
    size = 0
    if isinstance(source, bytes):
        for offset in range(0, len(source), _CHUNK_SIZE):
            chunk = source[offset : offset + _CHUNK_SIZE]
            os.write(fd, chunk)
            digest.update(chunk)
            size += len(chunk)
        return size

    handle = source.open('rb') if isinstance(source, Path) else source
    close_handle = isinstance(source, Path)
    try:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            if isinstance(chunk, str):  # pragma: no cover - defensive
                chunk = chunk.encode()
            os.write(fd, chunk)
            digest.update(chunk)
            size += len(chunk)
    finally:
        if close_handle:
            handle.close()
    return size


def _fsync_directory(directory: Path) -> None:
    with suppress(OSError):
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


def store_chat_upload(
    chat_id: str,
    filename: str,
    data: bytes | BinaryIO | str | Path,
    *,
    base_dir: str | Path | None = None,
    content_type: str | None = None,
) -> UploadRecord:
    """Store ``data`` verbatim in the chat's managed directory.

    The published filename is sanitized and made collision-free without ever
    overwriting an existing file. Returns an :class:`UploadRecord`.
    """
    chat_id = validate_chat_id(chat_id)
    directory = chat_upload_dir(chat_id, base_dir=base_dir, create=True)
    safe_name = sanitize_filename(filename)
    source = _read_source(data)
    digest = hashlib.sha256()

    fd: int | None = None
    final_path: Path | None = None
    try:
        fd, final_path, published_name = _open_exclusive(directory, safe_name)
        size = _write_source(fd, source, digest)
        os.fsync(fd)
        os.close(fd)
        fd = None
        _fsync_directory(directory)
    except Exception:
        if fd is not None:
            with suppress(OSError):
                os.close(fd)
        if final_path is not None:
            with suppress(OSError):
                final_path.unlink()
        raise

    resolved = ensure_within(directory.parent, final_path)
    return UploadRecord(
        chat_id=chat_id,
        name=published_name,
        path=str(resolved),
        relative_path=f'{chat_id}/{published_name}',
        sha256=digest.hexdigest(),
        size=size,
        content_type=content_type,
    )


def stage_chat_attachments(
    chat_id: str,
    attachments: list[dict],
    *,
    base_dir: str | Path | None = None,
) -> list[UploadRecord]:
    """Classify and stage every terminal-bound attachment of one chat.

    Each entry may provide ``name``/``filename``, ``content_type`` and one of
    ``data`` (bytes), ``bytes``, ``file`` (binary file-like) or ``source_path``.
    Entries classified as documents are skipped (they keep the extraction flow).
    """
    records: list[UploadRecord] = []
    terminal_entries, _ = partition_attachments(attachments)
    for entry in terminal_entries:
        name = entry.get('name') or entry.get('filename') or 'upload'
        content_type = entry.get('content_type')
        if content_type is None and isinstance(entry.get('meta'), dict):
            content_type = entry['meta'].get('content_type')
        data = entry.get('data', entry.get('bytes', entry.get('file', entry.get('source_path'))))
        if data is None:
            raise ChatUploadError(f'Attachment {name!r} has no content to stage')
        records.append(store_chat_upload(chat_id, name, data, base_dir=base_dir, content_type=content_type))
    return records


def remove_chat_uploads(chat_id: str, base_dir: str | Path | None = None) -> bool:
    """Remove a chat's entire managed directory. Idempotent; never touches siblings."""
    chat_id = validate_chat_id(chat_id)
    root = Path(base_dir).expanduser().resolve() if base_dir is not None else default_upload_root()
    directory = root / chat_id
    ensure_within(root, directory)
    if not directory.exists() and not directory.is_symlink():
        return False
    # Refuse to delete a symlink that points elsewhere: rmtree on a symlink to
    # a directory would remove the link only, but be explicit.
    if directory.is_symlink():
        directory.unlink()
        return True
    shutil.rmtree(directory)
    return True


def safe_remove_chat_uploads(chat_id: str | None, base_dir: str | Path | None = None) -> bool:
    """Cleanup hook that never raises (used by DB/chat deletion paths)."""
    try:
        if not chat_id or not isinstance(chat_id, str) or chat_id.startswith(NON_MANAGED_CHAT_PREFIXES):
            return False
        return remove_chat_uploads(chat_id, base_dir=base_dir)
    except Exception:
        log.warning('Failed to remove managed upload directory for chat %s', chat_id, exc_info=True)
        return False


# ---------------------------------------------------------------------------
# Terminal delivery transport
# ---------------------------------------------------------------------------


@runtime_checkable
class TerminalTransport(Protocol):
    """Minimal async transport for delivering staged files to an Open Terminal."""

    async def ensure_directory(self, directory: str) -> None: ...

    async def upload_file(self, *, directory: str, name: str, source: Path, content_type: str | None) -> str:
        """Upload one file and return the absolute path the terminal sees."""
        ...

    async def delete_directory(self, directory: str) -> None: ...


class LocalTerminalTransport:
    """A terminal whose filesystem is a local directory (``local://`` machines, tests).

    ``root`` is the machine-visible filesystem root; the orchestrator passes the
    per-chat managed directory inside it. Writes use the same safe naming rules.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.uploads: list[dict] = []

    async def ensure_directory(self, directory: str) -> None:
        path = Path(directory)
        # Local transport paths are absolute on this host; only create inside root.
        if path.is_absolute():
            ensure_within(self.root, path)
        path.mkdir(parents=True, exist_ok=True)

    async def upload_file(self, *, directory: str, name: str, source: Path, content_type: str | None) -> str:
        directory_path = Path(directory)
        if directory_path.is_absolute():
            ensure_within(self.root, directory_path)
        directory_path.mkdir(parents=True, exist_ok=True)
        target_name = resolve_unique_name(directory_path, name)
        target = directory_path / target_name
        # Copy verbatim; O_EXCL guarantees no overwrite of a concurrent writer.
        with source.open('rb') as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst, length=_CHUNK_SIZE)
        self.uploads.append({'directory': str(directory_path), 'name': target_name, 'path': str(target)})
        return str(target.resolve())

    async def delete_directory(self, directory: str) -> None:
        path = Path(directory)
        if path.is_absolute():
            ensure_within(self.root, path)
        if path.exists() or path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)


class FlakyTerminalTransport:
    """Test double that disconnects the first ``fail_times`` uploads.

    Everything else delegates to a wrapped :class:`LocalTerminalTransport` so
    the scenario can assert real bytes/paths after recovery.
    """

    def __init__(self, root: str | Path, *, fail_times: int = 1, error: Exception | None = None):
        self._delegate = LocalTerminalTransport(root)
        self.fail_times = fail_times
        self.attempts = 0
        self.error = error or ChatTerminalDisconnected('simulated terminal disconnect')
        self.upload_calls = 0
        self.deleted_directories: list[str] = []

    async def ensure_directory(self, directory: str) -> None:
        await self._delegate.ensure_directory(directory)

    async def upload_file(self, *, directory: str, name: str, source: Path, content_type: str | None) -> str:
        self.upload_calls += 1
        if self.attempts < self.fail_times:
            self.attempts += 1
            raise self.error
        return await self._delegate.upload_file(
            directory=directory, name=name, source=source, content_type=content_type
        )

    async def delete_directory(self, directory: str) -> None:
        self.deleted_directories.append(directory)
        await self._delegate.delete_directory(directory)


class HttpTerminalTransport:
    """Transport for an Open Terminal HTTP server (or the OW machine proxy).

    Speaks the small file API the rest of Open WebUI already uses:
    ``POST /files/mkdir``, ``POST /files/upload?directory=...`` (multipart)
    and ``DELETE /files/delete?path=...``. Connection failures are normalised
    to :class:`ChatTerminalDisconnected` so the orchestrator's retry/error
    semantics apply uniformly.

    Either pass ``base_url`` (the transport owns an aiohttp session) or an
    already-created ``session`` (e.g. the one from
    ``open_webui.utils.machines.get_machine_client``) with a ``base_url``.
    """

    def __init__(
        self,
        base_url: str,
        *,
        headers: dict | None = None,
        cookies: dict | None = None,
        session=None,
        timeout: float = 300.0,
    ):
        import aiohttp

        self.base_url = str(base_url or '').rstrip('/')
        if not self.base_url:
            raise ChatUploadError('HttpTerminalTransport requires a base URL')
        self._headers = headers or {}
        self._cookies = cookies or {}
        self._external_session = session is not None
        self._session = session
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        self._aiohttp = aiohttp

    async def __aenter__(self) -> HttpTerminalTransport:
        if self._session is None:
            self._session = self._aiohttp.ClientSession(timeout=self._timeout)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._session is not None and not self._external_session:
            await self._session.close()
            self._session = None

    async def _request(self, method: str, path: str, **kwargs):
        if self._session is None:
            self._session = self._aiohttp.ClientSession(timeout=self._timeout)
        url = f'{self.base_url}{path}'
        headers = {**self._headers, **(kwargs.pop('headers', None) or {})}
        cookies = kwargs.pop('cookies', None) or self._cookies or None
        try:
            return await self._session.request(method, url, headers=headers, cookies=cookies, **kwargs)
        except (self._aiohttp.ClientError, TimeoutError, OSError) as error:
            raise ChatTerminalDisconnected(f'Terminal connection failed: {type(error).__name__}') from error

    async def ensure_directory(self, directory: str) -> None:
        response = await self._request('POST', '/files/mkdir', json={'path': directory})
        try:
            if response.status >= 400:
                raise ChatTerminalError(f'Terminal mkdir failed ({response.status})')
            await response.read()
        finally:
            response.release()

    async def upload_file(self, *, directory: str, name: str, source: Path, content_type: str | None) -> str:
        from urllib.parse import quote

        form = self._aiohttp.FormData()
        with source.open('rb') as handle:
            form.add_field(
                'file',
                handle,
                filename=name,
                content_type=content_type or 'application/octet-stream',
            )
            response = await self._request(
                'POST',
                f'/files/upload?directory={quote(directory, safe="")}',
                data=form,
                headers={k: v for k, v in self._headers.items() if k.lower() != 'content-type'},
            )
            try:
                if response.status >= 400:
                    detail = ''
                    with suppress(Exception):
                        detail = (await response.json()).get('detail', '')
                    raise ChatTerminalError(f'Terminal upload failed ({response.status}): {detail}')
                payload = await response.json()
            finally:
                response.release()
        path = payload.get('path') if isinstance(payload, dict) else None
        if not isinstance(path, str) or not path:
            raise ChatTerminalError('Terminal upload returned no path')
        return path

    async def delete_directory(self, directory: str) -> None:
        from urllib.parse import quote

        response = await self._request('DELETE', f'/files/delete?path={quote(directory, safe="")}')
        try:
            if response.status >= 400 and response.status != 404:
                raise ChatTerminalError(f'Terminal delete failed ({response.status})')
            await response.read()
        finally:
            response.release()


async def deliver_records(
    records: list[UploadRecord],
    transport: TerminalTransport | None,
    machine_directory: str | None = None,
    *,
    retries: int = 1,
    retry_delay: float = 0.0,
) -> list[DeliveryResult]:
    """Mirror staged records to a terminal's per-chat managed directory.

    With ``transport is None`` the local managed paths are themselves the paths
    the (local) terminal can access. Delivery failures are captured per file:
    a failed record yields :class:`DeliveryResult` with ``ok=False`` and no
    ``machine_path``, so callers never hand the model a path to a missing or
    partial file.
    """
    results: list[DeliveryResult] = []
    if transport is None:
        for record in records:
            results.append(DeliveryResult(record=record, ok=True, machine_path=record.path, attempts=1))
        return results

    if not machine_directory:
        raise ChatUploadError('machine_directory is required when a terminal transport is provided')

    await transport.ensure_directory(machine_directory)

    for record in records:
        last_error: Exception | None = None
        attempts = 0
        delivered_path: str | None = None
        for attempt in range(retries + 1):
            attempts = attempt + 1
            try:
                returned = await transport.upload_file(
                    directory=machine_directory,
                    name=record.name,
                    source=Path(record.path),
                    content_type=record.content_type,
                )
                delivered_path = validate_machine_path(machine_directory, returned)
                break
            except Exception as error:  # transport disconnect / HTTP / containment
                last_error = error
                if attempt < retries and retry_delay:
                    await asyncio.sleep(retry_delay)
        if delivered_path is not None:
            results.append(DeliveryResult(record=record, ok=True, machine_path=delivered_path, attempts=attempts))
        else:
            log.warning('Chat upload %s could not reach terminal: %s', record.name, type(last_error).__name__)
            results.append(
                DeliveryResult(
                    record=record,
                    ok=False,
                    machine_path=None,
                    error=f'{type(last_error).__name__}: {last_error}' if last_error else 'terminal upload failed',
                    attempts=attempts,
                )
            )
    return results


async def prepare_chat_terminal_uploads(
    chat_id: str,
    attachments: list[dict],
    *,
    base_dir: str | Path | None = None,
    transport: TerminalTransport | None = None,
    machine_home: str | None = None,
    machine_directory: str | None = None,
    retries: int = 1,
) -> tuple[list[UploadRecord], list[DeliveryResult], str | None]:
    """Stage terminal-bound attachments and optionally deliver them.

    Returns ``(records, delivery_results, machine_directory)``. Document-bound
    attachments are untouched and are expected to flow through extraction.
    """
    records = stage_chat_attachments(chat_id, attachments, base_dir=base_dir)
    directory = machine_directory
    if transport is not None and directory is None:
        directory = machine_chat_upload_directory(machine_home, chat_id)
    results = await deliver_records(records, transport, directory, retries=retries)
    return records, results, directory


async def cleanup_chat_terminal_uploads(
    chat_id: str,
    *,
    base_dir: str | Path | None = None,
    transport: TerminalTransport | None = None,
    machine_directory: str | None = None,
) -> dict:
    """Delete local managed files and best-effort the terminal's copy.

    Terminal disconnection must not block chat deletion: the local directory
    (the OW-managed system of record) is always removed; the remote removal is
    attempted and its outcome reported.
    """
    local_removed = remove_chat_uploads(chat_id, base_dir=base_dir)
    remote_removed = False
    remote_error: str | None = None
    if transport is not None and machine_directory:
        try:
            await transport.delete_directory(machine_directory)
            remote_removed = True
        except Exception as error:  # disconnected terminal: deterministic best-effort
            remote_error = f'{type(error).__name__}: {error}'
            log.warning('Remote chat upload cleanup failed for %s: %s', chat_id, remote_error)
    return {
        'chat_id': chat_id,
        'local_removed': local_removed,
        'remote_removed': remote_removed,
        'remote_error': remote_error,
    }

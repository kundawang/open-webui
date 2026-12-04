"""Server-bound request context for tool calls paused behind human approval.

A tool call that needs approval is persisted to the assistant message output and
the chat run ends.  When the user approves it, the resolve endpoint starts a
*new* chat request: the per-request ``Request.state`` and the run-local
``metadata['chat_context']`` that held the versions read by ``view_note`` /
``view_skill`` are gone.  Without a server-side binding the resumed write either
fails with a false ``read_required`` or, worse, falls back to the resource's
current version and silently skips optimistic concurrency.

This module keeps the read versions and the chat/user/tool/resource version
fingerprints in a manifest that is written by the server into the paused
function-call item (``function_call['approval_context']``).  The client only
ever sends ``call_id`` / ``action`` to the resolve endpoint, so the manifest
cannot be forged or replaced by the caller.  On resume the manifest is
re-bound to the authenticated user and chat, every stamped version is re-read
from the database, and the bound read versions are restored into the resume
request before the write tool is invoked.  Any drift is a hard rejection with
an explicit re-read code; the tool callable is never executed.
"""

from __future__ import annotations

import hashlib
import logging
import time
from typing import Any

from open_webui.models.chats import Chats
from open_webui.models.notes import NotePageConflict, Notes, get_page
from open_webui.models.skills import Skills
from open_webui.models.users import Users
from open_webui.utils.chat_id import is_saved_chat_id
from open_webui.utils.json_codec import JSONCodec

log = logging.getLogger(__name__)

APPROVAL_CONTEXT_KEY = 'approval_context'
APPROVAL_CONTEXT_SCHEMA = 1

# Codes mirror the tool-facing contracts already exposed by the note/skill
# write tools so the model and the UI can act on them without new vocabulary.
CODE_READ_REQUIRED = 'read_required'
CODE_PAGE_CONFLICT = 'page_conflict'
CODE_SKILL_CONFLICT = 'version_conflict'
CODE_CONTEXT_INVALID = 'approval_context_invalid'
CODE_CONTEXT_FORBIDDEN = 'approval_context_forbidden'

_NOTE_KEY_SEP = '\x1f'


def _canonical_json(value: Any) -> str:
    return JSONCodec.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def tool_definition_fingerprint(tool: dict | None) -> str | None:
    """Stable fingerprint of the tool definition a call was prepared against."""
    if not isinstance(tool, dict):
        return None
    payload = {'tool_id': tool.get('tool_id'), 'type': tool.get('type'), 'spec': tool.get('spec') or {}}
    return hashlib.sha256(_canonical_json(payload).encode('utf-8')).hexdigest()


def _rejection(code: str, message: Any, **extra: Any) -> dict:
    result: dict[str, Any] = {'error': message, 'code': code}
    result.update(extra)
    return result


def _parse_note_read_key(key: Any) -> dict | None:
    """Normalize a note read key.

    In-process the note tool stores ``(user_id, note_id, page_id)`` tuples on
    ``request.state``; the metadata channel uses the same fields joined by
    :data:`_NOTE_KEY_SEP` (and older pipe-joined keys are accepted too).
    """
    if isinstance(key, tuple) and len(key) == 3:
        user_id, note_id, page_id = key
    elif isinstance(key, str) and _NOTE_KEY_SEP in key:
        parts = key.split(_NOTE_KEY_SEP)
        if len(parts) != 3:
            return None
        user_id, note_id, page_id = parts
    elif isinstance(key, str) and key.count('|') == 2:
        user_id, note_id, page_id = key.split('|')
    else:
        return None
    if not all(isinstance(part, str) and part for part in (user_id, note_id, page_id)):
        return None
    return {
        'user_id': user_id,
        'note_id': note_id,
        'page_id': page_id,
        'key': f'{user_id}{_NOTE_KEY_SEP}{note_id}{_NOTE_KEY_SEP}{page_id}',
    }


def _collect_note_reads(request: Any, metadata: dict | None) -> list[dict]:
    reads: dict[str, dict] = {}

    revisions = getattr(getattr(request, 'state', None), 'note_page_revisions', None)
    if isinstance(revisions, dict):
        for key, revision in revisions.items():
            parsed = _parse_note_read_key(key)
            if parsed is not None:
                parsed['revision'] = int(revision or 0)
                reads[parsed['key']] = parsed

    chat_context = metadata.get('chat_context') if isinstance(metadata, dict) else None
    stored = chat_context.get('note_page_revisions') if isinstance(chat_context, dict) else None
    if isinstance(stored, dict):
        for key, revision in stored.items():
            parsed = _parse_note_read_key(key)
            if parsed is not None:
                parsed['revision'] = int(revision or 0)
                reads.setdefault(parsed['key'], parsed)

    return [
        {'user_id': e['user_id'], 'note_id': e['note_id'], 'page_id': e['page_id'], 'revision': e['revision']}
        for e in reads.values()
    ]


def _collect_skill_reads(metadata: dict | None) -> list[dict]:
    chat_context = metadata.get('chat_context') if isinstance(metadata, dict) else None
    versions = chat_context.get('skill_versions') if isinstance(chat_context, dict) else None
    if not isinstance(versions, dict):
        return []
    return [
        {'skill_id': skill_id, 'version_id': version_id}
        for skill_id, version_id in versions.items()
        if isinstance(skill_id, str) and version_id
    ]


async def _collect_entity_stamps(metadata: dict | None) -> dict:
    chat_stamp: dict[str, Any] = {'updated_at': None}
    user_stamp: dict[str, Any] = {'updated_at': None}
    chat_id = metadata.get('chat_id') if isinstance(metadata, dict) else None
    user_id = metadata.get('user_id') if isinstance(metadata, dict) else None

    if is_saved_chat_id(chat_id):
        try:
            chat = await Chats.get_chat_by_id(chat_id)
            if chat is not None:
                chat_stamp['updated_at'] = chat.updated_at
        except Exception:
            log.exception('approval_context: failed to read chat version for %s', chat_id)

    if user_id:
        try:
            user = await Users.get_user_by_id(user_id)
            if user is not None:
                user_stamp['updated_at'] = user.updated_at
        except Exception:
            log.exception('approval_context: failed to read user version for %s', user_id)

    return {'chat': chat_stamp, 'user': user_stamp}


async def attach_pending_approval_contexts(
    *, output: list[dict], request: Any = None, metadata: dict | None = None
) -> int:
    """Snapshot the turn's read versions onto every pending function call.

    The manifest is embedded in the persisted output item, so the pause/resume
    boundary (a brand-new HTTP request) keeps the server-bound context without
    any client-supplied state.  Returns the number of calls annotated.
    """
    if not isinstance(output, list) or not output:
        return 0

    resolved_call_ids = {
        item.get('call_id') or item.get('id')
        for item in output
        if isinstance(item, dict) and item.get('type') == 'function_call_output'
    }
    pending_calls = [
        item
        for item in output
        if isinstance(item, dict)
        and item.get('type') == 'function_call'
        and (item.get('call_id') or item.get('id'))
        and (item.get('call_id') or item.get('id')) not in resolved_call_ids
        and item.get('status') != 'rejected'
    ]
    if not pending_calls:
        return 0

    stamps = await _collect_entity_stamps(metadata)
    note_reads = _collect_note_reads(request, metadata)
    skill_reads = _collect_skill_reads(metadata)
    tools = (metadata or {}).get('tools') if isinstance(metadata, dict) else None
    tools = tools if isinstance(tools, dict) else {}

    for item in pending_calls:
        call_id = item.get('call_id') or item.get('id')
        name = item.get('name') or ''
        item[APPROVAL_CONTEXT_KEY] = {
            'schema': APPROVAL_CONTEXT_SCHEMA,
            'created_at': int(time.time()),
            'chat_id': (metadata or {}).get('chat_id'),
            'user_id': (metadata or {}).get('user_id'),
            'call_id': call_id,
            'tool_name': name,
            'tool_fingerprint': tool_definition_fingerprint(tools.get(name)),
            'chat': stamps['chat'],
            'user': stamps['user'],
            'note_reads': note_reads,
            'skill_reads': skill_reads,
        }

    log.info(
        'approval_context: bound %d pending tool call(s) with %d note read(s) and %d skill read(s)',
        len(pending_calls),
        len(note_reads),
        len(skill_reads),
    )
    return len(pending_calls)


def _restore_note_reads(request: Any, metadata: dict | None, manifest: dict) -> None:
    state = getattr(request, 'state', None) if request is not None else None
    if state is not None:
        revisions = getattr(state, 'note_page_revisions', None)
        if not isinstance(revisions, dict):
            revisions = {}
            try:
                state.note_page_revisions = revisions
            except Exception:
                pass
        for read in manifest.get('note_reads') or []:
            try:
                revisions[(read['user_id'], read['note_id'], read['page_id'])] = int(read.get('revision') or 0)
            except (KeyError, TypeError, ValueError):
                continue

    if isinstance(metadata, dict):
        chat_context = metadata.get('chat_context')
        if not isinstance(chat_context, dict):
            chat_context = {}
            metadata['chat_context'] = chat_context
        note_store = chat_context.setdefault('note_page_revisions', {})
        if isinstance(note_store, dict):
            for read in manifest.get('note_reads') or []:
                note_store[f'{read["user_id"]}{_NOTE_KEY_SEP}{read["note_id"]}{_NOTE_KEY_SEP}{read["page_id"]}'] = int(
                    read.get('revision') or 0
                )


def _restore_skill_reads(metadata: dict | None, manifest: dict) -> None:
    if not isinstance(metadata, dict):
        return
    chat_context = metadata.get('chat_context')
    if not isinstance(chat_context, dict):
        chat_context = {}
        metadata['chat_context'] = chat_context
    skill_versions = chat_context.setdefault('skill_versions', {})
    if isinstance(skill_versions, dict):
        for read in manifest.get('skill_reads') or []:
            skill_versions[read['skill_id']] = read['version_id']


def _restore_read_versions(*, request: Any, metadata: dict | None, manifest: dict) -> None:
    """Put the bound read versions back into the resume run's context stores."""
    _restore_note_reads(request, metadata, manifest)
    _restore_skill_reads(metadata, manifest)


def _call_params(item: dict) -> dict:
    try:
        params = JSONCodec.loads(item.get('arguments') or '{}')
    except (JSONCodec.JSONDecodeError, TypeError, ValueError):
        return {}
    return params if isinstance(params, dict) else {}


async def _verify_note_resource(manifest: dict, params: dict, user_id: str | None) -> dict | None:
    note_id = params.get('note_id')
    if not isinstance(note_id, str) or not note_id:
        return None  # The tool itself validates arguments.

    try:
        note = await Notes.get_note_by_id(note_id)
    except Exception:
        log.exception('approval_context: failed to reload note %s', note_id)
        note = None
    if note is None:
        return None  # The tool returns not_found.

    try:
        page = get_page(note.data, params.get('page_id'))
    except NotePageConflict as exc:
        return _rejection(CODE_PAGE_CONFLICT, str(exc), requires_reread=True)

    current_revision = int(page.get('revision', 0) or 0)
    bound_revision = next(
        (
            int(read.get('revision') or 0)
            for read in manifest.get('note_reads') or []
            if read.get('note_id') == note_id
            and read.get('page_id') == page['id']
            and (not read.get('user_id') or read.get('user_id') == user_id)
        ),
        None,
    )
    if bound_revision is None:
        # The pause happened without a server-bound view_note read for this page.
        return _rejection(CODE_READ_REQUIRED, 'Read this page with view_note before editing')
    if bound_revision != current_revision:
        return _rejection(
            CODE_PAGE_CONFLICT,
            f'Page changed since you read it (read revision {bound_revision}, '
            f'current revision {current_revision}). Use view_note again before editing',
            requires_reread=True,
            bound_revision=bound_revision,
            current_revision=current_revision,
        )
    return None


async def _verify_skill_resource(manifest: dict, params: dict) -> dict | None:
    skill_id = params.get('id')
    if not isinstance(skill_id, str) or not skill_id:
        return None

    try:
        skill = await Skills.get_skill_by_id(skill_id)
    except Exception:
        log.exception('approval_context: failed to reload skill %s', skill_id)
        skill = None
    if skill is None:
        return None  # The tool's authorized_skill returns 404/403.

    bound_version_id = next(
        (read.get('version_id') for read in manifest.get('skill_reads') or [] if read.get('skill_id') == skill_id),
        None,
    )
    if not bound_version_id:
        return _rejection(
            CODE_READ_REQUIRED,
            {'code': CODE_SKILL_CONFLICT, 'message': 'Read this skill with view_skill before updating it.'},
        )
    if bound_version_id != skill.version_id:
        return _rejection(
            CODE_SKILL_CONFLICT,
            {
                'code': CODE_SKILL_CONFLICT,
                'message': 'Skill changed. Call view_skill again and reapply the edit.',
                'bound_version_id': bound_version_id,
                'current_version_id': skill.version_id,
            },
            requires_reread=True,
        )
    return None


async def _verify_target_resource(*, manifest: dict, item: dict, user_id: str | None) -> dict | None:
    """Re-check the exact resource the resumed call writes against its bound read."""
    params = _call_params(item)
    name = item.get('name') or ''
    if name == 'replace_note_content':
        return await _verify_note_resource(manifest, params, user_id)
    if name == 'update_skill_files':
        return await _verify_skill_resource(manifest, params)
    return None


def _principal_ids(metadata: dict | None, user: Any) -> tuple[str | None, str | None]:
    user_id = getattr(user, 'id', None)
    if user_id is None and isinstance(user, dict):
        user_id = user.get('id')
    if user_id is None and isinstance(metadata, dict):
        user_id = metadata.get('user_id')
    chat_id = metadata.get('chat_id') if isinstance(metadata, dict) else None
    return user_id, chat_id


def _verify_binding_identity(manifest: dict, item: dict, metadata: dict | None, user: Any) -> dict | None:
    if manifest.get('schema') != APPROVAL_CONTEXT_SCHEMA:
        return _rejection(
            CODE_CONTEXT_INVALID,
            'Approval context is unsupported; re-read the resource and try again.',
            requires_reread=True,
        )

    call_id = item.get('call_id') or item.get('id')
    if manifest.get('call_id') and call_id and manifest['call_id'] != call_id:
        return _rejection(
            CODE_CONTEXT_INVALID,
            'Approval context does not match this tool call; re-read the resource and try again.',
            requires_reread=True,
        )

    user_id, chat_id = _principal_ids(metadata, user)
    chat_id = chat_id or manifest.get('chat_id')

    if manifest.get('chat_id') and chat_id and manifest['chat_id'] != chat_id:
        return _rejection(
            CODE_CONTEXT_FORBIDDEN,
            'Approval context is bound to a different conversation; re-read and try again.',
        )
    if manifest.get('user_id') and user_id and manifest['user_id'] != user_id:
        return _rejection(
            CODE_CONTEXT_FORBIDDEN,
            'Approval context is bound to a different user; re-read and try again.',
        )
    return None


async def _verify_entity_versions(manifest: dict, chat_id: str | None, user_id: str | None) -> dict | None:
    # Chat version: a concurrent conversation change after the pause invalidates
    # the bound turn context.  Approval resolution only rewrites message output
    # and does not bump Chat.updated_at.
    bound_chat_updated_at = (manifest.get('chat') or {}).get('updated_at')
    if bound_chat_updated_at is not None and is_saved_chat_id(chat_id):
        try:
            current_chat = await Chats.get_chat_by_id(chat_id)
        except Exception:
            log.exception('approval_context: chat version re-check failed for %s', chat_id)
            current_chat = None
        if current_chat is None or current_chat.updated_at != bound_chat_updated_at:
            return _rejection(
                'chat_version_changed',
                'The conversation changed after this tool call was paused. Re-read the context and try again.',
                requires_reread=True,
                bound_version=bound_chat_updated_at,
            )

    # User version: profile/settings/role changes must not ride along with a
    # stale approval binding.
    bound_user_updated_at = (manifest.get('user') or {}).get('updated_at')
    if bound_user_updated_at is not None and user_id:
        try:
            current_user = await Users.get_user_by_id(user_id)
        except Exception:
            log.exception('approval_context: user version re-check failed for %s', user_id)
            current_user = None
        if current_user is None or current_user.updated_at != bound_user_updated_at:
            return _rejection(
                'user_version_changed',
                'Your account changed after this approval was bound. Re-read and try again.',
                requires_reread=True,
                bound_version=bound_user_updated_at,
            )
    return None


def _verify_tool_version(manifest: dict, metadata: dict | None, item: dict) -> dict | None:
    tools = metadata.get('tools') if isinstance(metadata, dict) else None
    tool = tools.get(item.get('name') or '') if isinstance(tools, dict) else None
    current_tool_fp = tool_definition_fingerprint(tool)
    bound_tool_fp = manifest.get('tool_fingerprint')
    if bound_tool_fp and current_tool_fp and bound_tool_fp != current_tool_fp:
        return _rejection(
            'tool_version_changed',
            'The tool definition changed since this call was approved. Review the call and approve again.',
            requires_reread=True,
        )
    return None


async def verify_resumed_approval_context(*, request: Any, metadata: dict | None, user: Any, item: dict) -> dict | None:
    """Verify a resumed approved call's server-bound context.

    Returns ``None`` when the call may execute (and the read versions have been
    restored into the resume run).  Returns a tool-result error dict when the
    context is missing, forged, bound to another principal, or any stamped
    version drifted; in that case the caller must not invoke the write tool.
    Calls persisted before this mechanism (no manifest) keep the legacy path.
    """
    manifest = item.get(APPROVAL_CONTEXT_KEY) if isinstance(item, dict) else None
    if not isinstance(manifest, dict):
        return None

    identity_error = _verify_binding_identity(manifest, item, metadata, user)
    if identity_error is not None:
        return identity_error

    user_id, chat_id = _principal_ids(metadata, user)
    chat_id = chat_id or manifest.get('chat_id')

    entity_error = await _verify_entity_versions(manifest, chat_id, user_id)
    if entity_error is not None:
        return entity_error

    tool_error = _verify_tool_version(manifest, metadata, item)
    if tool_error is not None:
        return tool_error

    # Identity and definition bindings are current: restore the server-bound
    # read versions so the write tools' own checks see the exact read revision.
    _restore_read_versions(request=request, metadata=metadata, manifest=manifest)

    # Resource version: the decisive optimistic-concurrency check for the
    # concrete write target.  A mismatch rejects before the tool is called.
    resource_error = await _verify_target_resource(manifest=manifest, item=item, user_id=user_id)
    if resource_error is not None:
        log.warning(
            'approval_context: rejecting resumed %s call %s: code=%s',
            item.get('name'),
            item.get('call_id') or item.get('id'),
            resource_error.get('code'),
        )
    return resource_error

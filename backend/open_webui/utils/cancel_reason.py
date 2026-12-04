"""Validated cancellation reasons for chat/Pipe task termination.

A Pipe can be cancelled from two different user intents that must not be
confused:

* ``stop``     - the user pressed **Stop** (or an API/admin cancel). The Pipe
                 must terminate its external long-running task and release
                 resources.
* ``send_now`` - the user pressed **Send now** on a queued question while the
                 current reply is still running. The current turn is interrupted
                 so the appended question can be sent immediately; the Pipe's end
                 hook should persist/checkpoint progress instead of destroying
                 the external work.

The vocabulary is a closed, server-validated set. A reason supplied by a client
is accepted only when it is one of the controlled values; a missing/blank reason
falls back to :data:`DEFAULT_CANCEL_REASON` so older clients keep the safe
historical behaviour (a hard stop). The validated reason is keyed by the
server-generated task id, travels inside the task-stop notification, and is
removed together with the task, so it cannot be forged by another user or
reused across chats.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Final

CANCEL_REASON_STOP: Final[str] = 'stop'
CANCEL_REASON_SEND_NOW: Final[str] = 'send_now'

# Extend only when the Pipe termination contract gains a new controlled intent.
CANCEL_REASONS: Final[frozenset[str]] = frozenset(
    {
        CANCEL_REASON_STOP,
        CANCEL_REASON_SEND_NOW,
    }
)

# Safe default for old clients and internal callers that do not carry a reason.
# It preserves the pre-feature semantics: every cancellation was a hard stop.
DEFAULT_CANCEL_REASON: Final[str] = CANCEL_REASON_STOP

# Process-local registry: tracked task_id -> validated reason for its
# termination. Only the process that owns the asyncio task writes an entry
# (directly for the in-memory stop path, or from the Redis command listener on
# the owning instance). Entries are cleared by task cleanup.
_cancel_reasons: dict[str, str] = {}


class InvalidCancelReason(ValueError):
    """A client supplied a cancellation reason outside the controlled vocabulary."""


def normalize_cancel_reason(reason: str | None) -> str:
    """Validate and canonicalize a client-supplied cancellation reason.

    ``None`` or a blank string resolves to :data:`DEFAULT_CANCEL_REASON`
    (backward-compatible safe default for old clients). Any other value that is
    not in :data:`CANCEL_REASONS` raises :class:`InvalidCancelReason` so the API
    can reject the request before cancelling anything.
    """
    if reason is None:
        return DEFAULT_CANCEL_REASON
    if not isinstance(reason, str):
        raise InvalidCancelReason(f'Invalid cancellation reason: {reason!r}')

    reason = reason.strip()
    if not reason:
        return DEFAULT_CANCEL_REASON
    if reason not in CANCEL_REASONS:
        allowed = ', '.join(sorted(CANCEL_REASONS))
        raise InvalidCancelReason(f'Invalid cancellation reason {reason!r}; allowed values: {allowed}')
    return reason


def set_cancel_reason(task_id: str | None, reason: str | None) -> str:
    """Record the validated reason for a task's pending termination."""
    normalized = normalize_cancel_reason(reason)
    if task_id:
        _cancel_reasons[task_id] = normalized
    return normalized


def get_cancel_reason(task_id: str | None) -> str:
    """Read the reason recorded for a task; the safe default when absent."""
    if not task_id:
        return DEFAULT_CANCEL_REASON
    return _cancel_reasons.get(task_id, DEFAULT_CANCEL_REASON)


def clear_cancel_reason(task_id: str) -> None:
    """Remove a task's reason during cleanup so it cannot be reused."""
    _cancel_reasons.pop(task_id, None)


def get_current_task_cancel_reason() -> str:
    """Return the cancellation reason for the asyncio task currently running.

    Lets a Pipe read the reason from its end hook without knowing the server
    task id: the tracked chat task object is matched against the task registry.
    Returns the safe default when the current task is not a tracked chat task.
    """
    current = asyncio.current_task()
    # Imported lazily to keep the dependency graph acyclic (tasks.py imports
    # this module).
    from open_webui import tasks as tasks_module

    task_id = tasks_module.task_id_by_task.get(current)
    if task_id:
        return get_cancel_reason(task_id)
    for candidate_id, task in tasks_module.tasks.items():
        if task is current:
            return get_cancel_reason(candidate_id)
    return DEFAULT_CANCEL_REASON


@dataclass
class PipeCancelContext:
    """Live cancellation context handed to ``Pipe.pipe`` as
    ``__cancel_context__``.

    The :attr:`reason` property is resolved at read time rather than captured
    when the Pipe starts, because the stop request (and therefore the reason)
    arrives while the long-running Pipe is already awaiting external work. A
    Pipe reads it from its end hook — ``finally`` or an
    ``except asyncio.CancelledError`` block — to decide whether to terminate
    the external task (``stop``) or checkpoint progress (``send_now``).
    """

    task_id: str | None = None
    chat_id: str | None = None
    message_id: str | None = None

    @property
    def reason(self) -> str:
        return get_cancel_reason(self.task_id)

    @property
    def is_stop(self) -> bool:
        return self.reason == CANCEL_REASON_STOP

    @property
    def is_send_now(self) -> bool:
        return self.reason == CANCEL_REASON_SEND_NOW

    @property
    def cancel_requested(self) -> bool:
        """Whether a validated stop notification has been recorded for this task."""
        return bool(self.task_id) and self.task_id in _cancel_reasons

    def to_dict(self) -> dict:
        return {
            'task_id': self.task_id,
            'chat_id': self.chat_id,
            'message_id': self.message_id,
            'reason': self.reason,
            'cancel_requested': self.cancel_requested,
        }

    def __repr__(self) -> str:
        return f'PipeCancelContext({self.to_dict()!r})'

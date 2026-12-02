"""Asynchronous execution of delegated runs.

Each admitted run is executed as an ``asyncio.Task`` registered here.  The
executor:

* re-checks the live approval/connection pin immediately before calling the
  provider (closing the queued->running race with revocation);
* records ``running`` -> terminal transitions exactly once;
* propagates cancellation (user cancel or assistant revocation) into the
  httpx provider call so the upstream connection is aborted;
* always leaves the run in one of the explicit terminal states
  (``succeeded`` / ``failed`` / ``cancelled``) with timing and usage.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import datetime, timezone
from typing import Optional

from open_webui.delegation.db import session_scope
from open_webui.delegation.errors import DelegationError
from open_webui.delegation.models import (
    AUDIT_RUN_TERMINAL,
    RUN_CANCELLED,
    RUN_FAILED,
    RUN_RUNNING,
    RUN_SUCCEEDED,
    STATUS_APPROVED,
    TERMINAL_RUN_STATUSES,
    DelegationAssistant,
    DelegationRun,
    DelegationConnection,
)
from open_webui.delegation.permissions import record_audit
from open_webui.delegation.provider import DelegationProviderClient

log = logging.getLogger('open_webui.delegation.runner')

_tasks: dict[str, asyncio.Task] = {}
_provider = DelegationProviderClient()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def schedule_run(run_id: str) -> Optional[asyncio.Task]:
    """Schedule *run_id* on the running event loop.

    Must be called from inside a running loop (the FastAPI request loop).
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        log.error('Cannot schedule run %s without a running event loop', run_id)
        return None
    task = loop.create_task(_execute_run(run_id))
    _tasks[run_id] = task
    task.add_done_callback(lambda t: _tasks.pop(run_id, None))
    return task


def cancel_run_task(run_id: str) -> bool:
    """Request cancellation of a live executor task. Returns whether one existed."""
    task = _tasks.get(run_id)
    if task is not None and not task.done():
        task.cancel()
        return True
    return False


def cancel_run_tasks(run_ids: list[str]) -> None:
    for run_id in run_ids:
        cancel_run_task(run_id)


def active_task_count() -> int:
    return sum(1 for t in _tasks.values() if not t.done())


async def shutdown_all() -> None:
    for task in list(_tasks.values()):
        if not task.done():
            task.cancel()
    if _tasks:
        await asyncio.gather(*list(_tasks.values()), return_exceptions=True)


def _finalize_cancelled(run_id: str) -> None:
    try:
        with session_scope() as db:
            run = db.get(DelegationRun, run_id)
            if run is None or run.status in TERMINAL_RUN_STATUSES:
                return
            run.status = RUN_CANCELLED
            run.finished_at = _now()
            if run.cancel_reason == 'assistant_revoked':
                run.error_code = 'ASSISTANT_REVOKED'
                run.error_message = 'Approval revoked while the request was in flight; provider call aborted'
            else:
                run.error_code = 'RUN_CANCELLED'
                run.error_message = 'Run cancelled by the runner or an administrator'
            record_audit(
                db,
                None,
                AUDIT_RUN_TERMINAL,
                'run',
                run.id,
                detail={'status': RUN_CANCELLED, 'reason': run.cancel_reason, 'error_code': run.error_code},
            )
    except Exception:  # pragma: no cover - terminal bookkeeping must not raise
        log.exception('Failed to finalize cancelled run %s', run_id)


def _finalize_failed(run_id: str, code: str, message: str) -> None:
    try:
        with session_scope() as db:
            run = db.get(DelegationRun, run_id)
            if run is None or run.status in TERMINAL_RUN_STATUSES:
                return
            run.status = RUN_FAILED
            run.finished_at = _now()
            run.error_code = code
            run.error_message = message[:2000]
            record_audit(
                db,
                None,
                AUDIT_RUN_TERMINAL,
                'run',
                run.id,
                detail={'status': RUN_FAILED, 'error_code': code},
            )
    except Exception:  # pragma: no cover
        log.exception('Failed to finalize failed run %s', run_id)


async def _execute_run(run_id: str) -> None:
    try:
        await _pipeline(run_id)
    except asyncio.CancelledError:
        # Revocation / user cancel propagated into the provider call.
        _finalize_cancelled(run_id)
        raise
    except DelegationError as exc:
        _finalize_failed(run_id, exc.code, exc.message)
    except Exception as exc:  # noqa: BLE001 - boundary: every run reaches a terminal state
        log.exception('Delegation run %s crashed', run_id)
        _finalize_failed(run_id, 'INTERNAL_ERROR', f'{type(exc).__name__}: {exc}')


async def _cancel_flag_watcher(run_id: str, interval: float = 0.25) -> None:
    """Poll the run row's ``cancel_requested`` flag.

    The in-process task registry cancels executor tasks immediately, but with
    multiple API workers a revoke/cancel request may land in another process;
    the committed flag is the cross-process cancellation channel.
    """
    while True:
        await asyncio.sleep(interval)
        try:
            with session_scope() as db:
                run = db.get(DelegationRun, run_id)
                if run is not None and run.cancel_requested:
                    return
        except Exception:  # noqa: BLE001 - a transient poll failure must not kill the watcher
            log.debug('cancel watcher poll failed for run %s', run_id, exc_info=True)


async def _invoke_provider_until_cancelled(
    *,
    run_id: str,
    connection: DelegationConnection,
    model: str,
    messages: list[dict[str, str]],
    system_prompt: str | None,
    temperature: float | None,
    max_tokens: int | None,
):
    """Call the provider, aborting early if the run's cancel flag is set."""
    provider_task = asyncio.create_task(
        _provider.chat_completion(
            connection=connection,
            model=model,
            messages=messages,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    )
    watcher_task = asyncio.create_task(_cancel_flag_watcher(run_id))
    try:
        done, _pending = await asyncio.wait({provider_task, watcher_task}, return_when=asyncio.FIRST_COMPLETED)
        if watcher_task in done and provider_task not in done:
            provider_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, DelegationError):
                await provider_task
            raise asyncio.CancelledError()
        watcher_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher_task
        # Propagate the provider result or its DelegationError.
        return provider_task.result()
    except asyncio.CancelledError:
        # The executor task itself was cancelled (in-process registry path).
        provider_task.cancel()
        watcher_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(provider_task, watcher_task)
        raise


async def _pipeline(run_id: str) -> None:
    with session_scope() as db:
        run = db.get(DelegationRun, run_id)
        if run is None:
            return
        if run.status in TERMINAL_RUN_STATUSES:
            return

        assistant = db.get(DelegationAssistant, run.assistant_id)
        connection = db.get(DelegationConnection, run.connection_id)

        # Live re-admission at execution start.  Admission was checked when the
        # run was created; this closes the window where approval changed while
        # the run sat queued.  Revocation also cancels the task directly.
        if (
            assistant is None
            or assistant.approval_status != STATUS_APPROVED
            or connection is None
            or connection.status != 'active'
            or run.model not in (connection.allowed_models or [])
        ):
            run.status = RUN_CANCELLED
            run.finished_at = _now()
            run.error_code = 'ASSISTANT_REVOKED'
            run.error_message = 'Approval or pinned connection is no longer valid at execution time'
            run.cancel_reason = run.cancel_reason or 'approval_invalid'
            record_audit(
                db,
                None,
                AUDIT_RUN_TERMINAL,
                'run',
                run.id,
                detail={'status': RUN_CANCELLED, 'reason': 'live_readmission_failed'},
            )
            return

        run.status = RUN_RUNNING
        run.started_at = run.started_at or _now()
        db.commit()

        # All values are loaded; the request session stays open for the
        # synchronous settlement afterwards.  The provider client decrypts
        # the key itself.  The call is raced against the cancel-flag watcher.
        result = await _invoke_provider_until_cancelled(
            run_id=run_id,
            connection=connection,
            model=run.model,
            messages=list(run.request_messages or []),
            system_prompt=assistant.system_prompt,
            temperature=run.temperature,
            max_tokens=run.max_tokens,
        )

        # Successful provider response: settle usage against the ACTUAL
        # funding connection captured on the run row.  This synchronous block
        # cannot be interrupted by cancellation once the provider returned.
        run.status = RUN_SUCCEEDED
        run.finished_at = _now()
        run.provider_request_id = result.provider_request_id
        run.finish_reason = result.finish_reason
        run.response_text = (result.content or '')[:20000]
        run.prompt_tokens = result.prompt_tokens
        run.completion_tokens = result.completion_tokens
        run.total_tokens = result.total_tokens or (result.prompt_tokens + result.completion_tokens)
        run.billing_recorded = True
        run.error_code = None
        run.error_message = None
        record_audit(
            db,
            None,
            AUDIT_RUN_TERMINAL,
            'run',
            run.id,
            detail={
                'status': RUN_SUCCEEDED,
                'connection_id': run.connection_id,
                'model': run.model,
                'total_tokens': run.total_tokens,
                'provider_request_id': run.provider_request_id,
            },
        )
        db.commit()

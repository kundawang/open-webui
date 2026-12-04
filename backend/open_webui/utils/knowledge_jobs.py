"""Runtime manager for persistent knowledge-file processing jobs.

The :class:`KnowledgeJobManager` owns the single worker loop per process:

1. on start it runs startup recovery — expired leases from a previous
   incarnation (crash / restart) are requeued;
2. every poll tick it asks the repository for due jobs within the configured
   concurrency cap (the cap is enforced in SQL against unexpired leases, so it
   also holds across processes);
3. each claimed job runs the same ingestion pipeline as the legacy upload
   background task, with a periodic lease heartbeat and token-fenced
   completion / failure transitions.

The module-level :data:`knowledge_job_manager` is started from the FastAPI
lifespan. Request handlers may also enqueue jobs and (for the synchronous
``process_in_background=false`` path) run one job inline.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from contextlib import suppress
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional

from starlette.requests import Request

from open_webui.env import INSTANCE_ID
from open_webui.models.knowledge import Knowledges
from open_webui.models.knowledge_jobs import (
    JOB_FAILED,
    JOB_RETRYING,
    JOB_SUCCEEDED,
    KnowledgeFileJobModel,
    KnowledgeFileJobs,
)
from open_webui.models.users import Users

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- settings


def _env_int(name: str, default: int, *, minimum: int | None = None, maximum: int | None = None) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _env_float(name: str, default: float, *, minimum: float | None = None) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    if minimum is not None:
        value = max(minimum, value)
    return value


@dataclass(frozen=True)
class JobSettings:
    enabled: bool
    concurrency: int
    lease_seconds: int
    poll_interval: float
    max_attempts: int
    backoff_base_seconds: float
    execution_timeout_seconds: float

    def backoff_for(self, attempts: int) -> int:
        """Exponential backoff (seconds) after the ``attempts``-th claim fails."""
        delay = self.backoff_base_seconds * (2 ** max(0, attempts - 1))
        return int(min(delay, 120))


def get_settings() -> JobSettings:
    return JobSettings(
        enabled=os.getenv('KNOWLEDGE_JOB_ENABLED', 'true').strip().lower() not in ('0', 'false', 'no', 'off'),
        concurrency=_env_int('KNOWLEDGE_JOB_CONCURRENCY', 2, minimum=1, maximum=16),
        lease_seconds=_env_int('KNOWLEDGE_JOB_LEASE_SECONDS', 60, minimum=2, maximum=3600),
        poll_interval=_env_float('KNOWLEDGE_JOB_POLL_INTERVAL', 1.0, minimum=0.05),
        max_attempts=_env_int('KNOWLEDGE_JOB_MAX_ATTEMPTS', 3, minimum=1, maximum=20),
        backoff_base_seconds=_env_float('KNOWLEDGE_JOB_BACKOFF_BASE', 2.0, minimum=0.0),
        execution_timeout_seconds=_env_float('KNOWLEDGE_JOB_EXECUTION_TIMEOUT', 0.0, minimum=0.0),
    )


# Errors that can never succeed on retry (bad content / duplicate of another
# file / unsupported type). Everything else — timeouts, connection failures,
# transient parser/embedding errors — is retried within the attempt budget.
_NON_RETRYABLE_MARKERS = (
    'duplicate content',
    'empty content',
    'is not supported for processing',
    'is not allowed',
    'file type ',
)


def is_retryable_error(error: BaseException | str) -> bool:
    if isinstance(error, (asyncio.TimeoutError, TimeoutError, ConnectionError, OSError)):
        return True
    text = str(error if isinstance(error, str) else getattr(error, 'detail', None) or error)
    lowered = text.lower()
    if any(marker in lowered for marker in _NON_RETRYABLE_MARKERS):
        return False
    # External parser / embedding services commonly surface HTTP 4xx/5xx text.
    if 'timeout' in lowered or 'timed out' in lowered or 'connection' in lowered:
        return True
    return True


# ------------------------------------------------------------- synthetic request


def build_job_request(app: Any | None) -> Request:
    """Build a minimal ASGI Request bound to the real FastAPI app.

    The processing pipeline only needs ``request.app.state`` (embedding
    function / shared state), ``request.client.host`` for loader metadata and
    the event sinks. Mirrors the synthetic request used by the lifespan
    startup routines.
    """
    state = getattr(app, 'state', None)
    if state is None:
        app = SimpleNamespace(state=SimpleNamespace(ef=None, EMBEDDING_FUNCTION=None))
    scope = {
        'type': 'http',
        'asgi': {'version': '3.0', 'spec_version': '2.3'},
        'http_version': '1.1',
        'method': 'PUT',
        'path': '/internal/knowledge-job',
        'raw_path': b'/internal/knowledge-job',
        'query_string': b'',
        'headers': [],
        'client': ('127.0.0.1', 0),
        'server': ('127.0.0.1', 80),
        'scheme': 'http',
        'app': app,
    }
    return Request(scope)


# ------------------------------------------------------------------- executor


async def execute_job(job: KnowledgeFileJobModel, *, app: Any | None = None) -> str:
    """Run one claimed job to a terminal transition. Never raises: every
    failure is recorded on the job and mirrored onto the file status."""
    settings = get_settings()

    # Lazy import: routers.files imports router modules that import this package
    # only from request handlers, so a module-level import here would cycle.
    from open_webui.routers.files import process_knowledge_file_pipeline

    from open_webui.models.files import Files

    file = await Files.get_file_by_id(job.file_id)
    if file is None:
        await KnowledgeFileJobs.mark_failed_terminal(job.id, f'File {job.file_id} no longer exists')
        return JOB_FAILED

    knowledge = await Knowledges.get_knowledge_by_id(job.knowledge_id)
    if knowledge is None:
        await KnowledgeFileJobs.mark_failed_terminal(
            job.id, f'Knowledge base {job.knowledge_id} no longer exists'
        )
        return JOB_FAILED

    user = await Users.get_user_by_id(job.user_id)
    if user is None:
        await KnowledgeFileJobs.mark_failed_terminal(job.id, f'Uploader {job.user_id} no longer exists')
        return JOB_FAILED

    request = build_job_request(app)

    # The upload stored the original form metadata under file.meta['data'].
    metadata: dict[str, Any] = dict((file.meta or {}).get('data') or {})
    metadata['knowledge_id'] = job.knowledge_id
    if job.directory_id:
        metadata['directory_id'] = job.directory_id

    raw_content_type = (file.meta or {}).get('content_type')
    content_type = raw_content_type if isinstance(raw_content_type, str) else None

    await KnowledgeFileJobs.set_stage(job.id, job.lease_token or '', 'parse')
    await Files.update_file_data_by_id(file.id, {'status': 'processing', 'error': None})

    try:
        pipeline = process_knowledge_file_pipeline(
            request,
            file_item=file,
            content_type=content_type,
            file_path=file.path,
            file_metadata=metadata,
            user=user,
            db=None,
        )
        if settings.execution_timeout_seconds > 0:
            await asyncio.wait_for(pipeline, timeout=settings.execution_timeout_seconds)
        else:
            await pipeline
    except asyncio.TimeoutError:
        error = f'Knowledge file processing timed out after {settings.execution_timeout_seconds:g}s'
        log.warning('Job %s (%s) hit execution timeout', job.id, job.file_id)
        new_status = await KnowledgeFileJobs.fail_attempt(
            job.id,
            job.lease_token or '',
            error,
            max_attempts=settings.max_attempts,
            backoff_seconds=settings.backoff_for(job.attempts),
            retryable=True,
        )
        await _sync_file_status_after_failure(file.id, error, new_status)
        return new_status
    except Exception as e:  # noqa: BLE001 - the job queue must never die on one file
        error = str(getattr(e, 'detail', None) or e) or e.__class__.__name__
        retryable = is_retryable_error(e)
        log.warning(
            'Knowledge job %s failed (attempt %s/%s, retryable=%s): %s',
            job.id,
            job.attempts,
            settings.max_attempts,
            retryable,
            error,
            exc_info=True,
        )
        new_status = await KnowledgeFileJobs.fail_attempt(
            job.id,
            job.lease_token or '',
            error,
            max_attempts=settings.max_attempts,
            backoff_seconds=settings.backoff_for(job.attempts),
            retryable=retryable,
        )
        await _sync_file_status_after_failure(file.id, error, new_status)
        return new_status

    fenced = await KnowledgeFileJobs.complete(job.id, job.lease_token or '')
    if not fenced:
        # The lease expired and another worker reclaimed the job; do not touch
        # the terminal job state or the file status — the current owner owns it.
        log.warning('Job %s completion was fenced out (lease lost)', job.id)
        return JOB_RETRYING

    await Files.update_file_data_by_id(file.id, {'status': 'completed', 'error': None})
    await _publish_job_event(request, 'knowledge_file_job_succeeded', job, user)
    log.info('Knowledge job %s succeeded for file %s in KB %s', job.id, job.file_id, job.knowledge_id)
    return JOB_SUCCEEDED


async def _sync_file_status_after_failure(file_id: str, error: str, job_status: str) -> None:
    """Mirror the job outcome onto ``file.data.status`` for the legacy
    pending/process-status endpoints. A job waiting for retry is shown as
    queued (``pending``); a terminal failure is ``failed``."""
    from open_webui.models.files import Files

    try:
        if job_status == JOB_FAILED:
            await Files.update_file_data_by_id(file_id, {'status': 'failed', 'error': error})
        else:
            await Files.update_file_data_by_id(file_id, {'status': 'pending', 'error': error})
    except Exception:
        log.exception('Failed to sync file status for %s', file_id)


async def _publish_job_event(request: Request, event_name: str, job: KnowledgeFileJobModel, user: Any) -> None:
    try:
        from open_webui.events import EVENTS, publish_event

        event = getattr(EVENTS, event_name.upper(), None) or event_name
        await publish_event(
            request,
            event,
            actor=user,
            subject_id=job.file_id,
            data={'knowledge_id': job.knowledge_id, 'job_id': job.id, 'status': job.status},
        )
    except Exception:
        log.debug('Could not publish knowledge job event %s', event_name, exc_info=True)


# ------------------------------------------------------------------- manager


class KnowledgeJobManager:
    """Process-local worker. One instance per FastAPI process (the module
    singleton is wired into the lifespan)."""

    def __init__(self, *, owner_id: Optional[str] = None) -> None:
        # A fresh owner identity per manager generation; a process restart
        # constructs a new manager and therefore a new owner.
        self.owner_id = owner_id or f'{INSTANCE_ID}:{uuid.uuid4().hex[:12]}'
        self.app: Any | None = None
        self._loop_task: asyncio.Task | None = None
        self._job_tasks: set[asyncio.Task] = set()
        self._heartbeat_tasks: dict[str, asyncio.Task] = {}
        self._wake: Optional[asyncio.Event] = None

    @property
    def is_running(self) -> bool:
        return self._loop_task is not None and not self._loop_task.done()

    def start(self, app: Any | None = None) -> asyncio.Task:
        if app is not None:
            self.app = app
        if self.is_running:
            return self._loop_task  # type: ignore[return-value]
        self._wake = asyncio.Event()
        self._loop_task = asyncio.create_task(self._loop(), name='knowledge-file-job-loop')
        log.info('Knowledge file job worker started (owner=%s)', self.owner_id)
        return self._loop_task

    def kick(self) -> None:
        """Wake the loop immediately after an enqueue / manual retry."""
        if self._wake is not None:
            self._wake.set()

    async def stop(self, *, release_leases: bool = True) -> None:
        """Cancel the loop and in-flight executions.

        With ``release_leases=True`` (graceful shutdown) this worker's leases
        are handed back to the queue immediately. Pass ``False`` to simulate a
        hard crash / killed process where leases must expire and be reaped.
        """
        loop_task = self._loop_task
        if loop_task is not None:
            loop_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await loop_task
        self._loop_task = None

        for hb in list(self._heartbeat_tasks.values()):
            hb.cancel()
        for hb in list(self._heartbeat_tasks.values()):
            with suppress(asyncio.CancelledError, Exception):
                await hb
        self._heartbeat_tasks.clear()

        for task in list(self._job_tasks):
            task.cancel()
        for task in list(self._job_tasks):
            with suppress(asyncio.CancelledError, Exception):
                await task
        self._job_tasks.clear()

        if release_leases:
            try:
                released = await KnowledgeFileJobs.release_owner_leases(self.owner_id)
                if released:
                    log.info('Released %s knowledge job lease(s) on shutdown', released)
            except Exception:
                log.exception('Failed to release knowledge job leases on shutdown')

    async def recover_on_startup(self) -> list[str]:
        return await KnowledgeFileJobs.reap_stale_leases()

    async def _loop(self) -> None:
        # Startup recovery: any lease still marked active from a dead previous
        # incarnation whose window has passed is requeued before new claims.
        try:
            reclaimed = await KnowledgeFileJobs.reap_stale_leases()
            if reclaimed:
                log.info('Startup recovery reclaimed %s lost knowledge job(s)', len(reclaimed))
        except Exception:
            log.exception('Knowledge job startup recovery failed')

        while True:
            settings = get_settings()
            try:
                claimed = await KnowledgeFileJobs.claim_due(
                    owner_id=self.owner_id,
                    lease_seconds=settings.lease_seconds,
                    max_active=settings.concurrency,
                )
                for job in claimed:
                    task = asyncio.create_task(self._run_claimed_job(job), name=f'kf-job-{job.id[:8]}')
                    self._job_tasks.add(task)
                    task.add_done_callback(self._job_tasks.discard)
                    self.kick()  # no-op for the current tick; keeps event semantics
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception('Knowledge job claim tick failed')

            assert self._wake is not None
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=settings.poll_interval)
                self._wake.clear()
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(settings.poll_interval)

    async def _run_claimed_job(self, job: KnowledgeFileJobModel) -> None:
        settings = get_settings()
        hb_task = asyncio.create_task(
            self._heartbeat(job.id, job.lease_token or '', settings.lease_seconds),
            name=f'kf-hb-{job.id[:8]}',
        )
        self._heartbeat_tasks[job.id] = hb_task
        try:
            await execute_job(job, app=self.app)
        except asyncio.CancelledError:
            # Process shutdown / restart: the lease release or expiry handles it.
            raise
        except Exception:  # noqa: BLE001 - execute_job already records failures
            log.exception('Knowledge job task crashed unexpectedly: %s', job.id)
        finally:
            hb_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await hb_task
            self._heartbeat_tasks.pop(job.id, None)

    async def _heartbeat(self, job_id: str, token: str, lease_seconds: int) -> None:
        interval = max(1.0, lease_seconds / 3)
        while True:
            await asyncio.sleep(interval)
            try:
                alive = await KnowledgeFileJobs.heartbeat(job_id, token, lease_seconds=lease_seconds)
                if not alive:
                    log.warning('Knowledge job %s lost its lease; stopping heartbeat', job_id)
                    return
            except asyncio.CancelledError:
                raise
            except Exception:
                log.debug('Heartbeat failed for knowledge job %s', job_id, exc_info=True)

    async def run_job_now(self, app: Any | None, job_id: str) -> Optional[KnowledgeFileJobModel]:
        """Claim and execute one job inline (synchronous upload mode / tests).

        Returns the job's final state model. A job that is already terminal is
        returned without running.
        """
        if app is not None:
            self.app = app
        settings = get_settings()
        job = await KnowledgeFileJobs.claim_job_by_id(
            job_id, owner_id=self.owner_id, lease_seconds=max(settings.lease_seconds, 300)
        )
        if job is None:
            return await KnowledgeFileJobs.get_by_id(job_id)
        await self._run_claimed_job(job)
        return await KnowledgeFileJobs.get_by_id(job_id)


# Process-wide singleton wired into the FastAPI lifespan and used by handlers.
knowledge_job_manager = KnowledgeJobManager()


async def enqueue_knowledge_job(
    *,
    knowledge_id: str,
    file_id: str,
    user_id: str,
    directory_id: Optional[str] = None,
) -> KnowledgeFileJobModel:
    settings = get_settings()
    return await KnowledgeFileJobs.enqueue(
        knowledge_id=knowledge_id,
        file_id=file_id,
        user_id=user_id,
        directory_id=directory_id,
        max_attempts=settings.max_attempts,
    )


def get_knowledge_job_manager() -> KnowledgeJobManager:
    return knowledge_job_manager

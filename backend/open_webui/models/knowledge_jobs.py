"""Persistent, recoverable processing jobs for knowledge-base files.

A knowledge file upload returns to the caller as soon as the ``file`` row is
durable; parsing (often against a slow external document parser), chunking,
embedding and ingestion into the knowledge collection happen asynchronously.
This table is the durable work queue for that pipeline:

* every upload / add-to-knowledge request enqueues one job per
  ``(knowledge_id, file_id)`` pair (idempotent);
* workers claim due jobs with a compare-and-set transition and a time-bounded
  *lease* carrying an opaque token and the owning worker instance;
* each claim increments ``attempts``; failures are retried with exponential
  backoff until ``max_attempts``, after which the job reaches the terminal
  ``failed`` state;
* leases that expire (worker crash, process restart, hung parser) are requeued
  by the startup recovery pass and the periodic reaper — only lost leases are
  reclaimed; healthy leases are never stolen;
* completion/failure transitions are fenced by the lease token, so a zombie
  worker that lost its lease cannot overwrite the current owner's result.

The execution pipeline itself is idempotent (scoped replacement of a file's
vectors and deterministic chunk ids), so a job that runs twice — the normal
case after a restart reclaim — never produces duplicate chunks.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import (
    BigInteger,
    Column,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    delete,
    func,
    or_,
    select,
    update,
)
from sqlalchemy.ext.asyncio import AsyncSession

from open_webui.internal.db import Base, get_async_db_context

log = logging.getLogger(__name__)

# --- Job lifecycle statuses (stored in ``KnowledgeFileJob.status``) ---------

# Queued, never claimed, or requeued after a lost lease / manual retry.
JOB_PENDING = 'pending'
# Claimed by a worker; a lease (owner + token + expiry) is held.
JOB_LEASED = 'leased'
# An attempt failed but retries remain; waiting for ``next_run_at``.
JOB_RETRYING = 'retrying'
# Terminal: pipeline completed and the file is ingested.
JOB_SUCCEEDED = 'succeeded'
# Terminal: all attempts exhausted (or a non-retryable error).
JOB_FAILED = 'failed'

TERMINAL_STATUSES = frozenset({JOB_SUCCEEDED, JOB_FAILED})
ACTIVE_STATUSES = frozenset({JOB_PENDING, JOB_LEASED, JOB_RETRYING})

# --- User-facing state buckets ---------------------------------------------
# The API exposes both the raw lifecycle ``status`` and this coarse ``state``
# so the UI can render 待处理 / 重试 / 处理中 / 终态 without knowing the
# internal lease machinery.

STATE_PENDING = 'pending'
STATE_PROCESSING = 'processing'
STATE_RETRY = 'retry'
STATE_SUCCEEDED = 'succeeded'
STATE_FAILED = 'failed'


def job_state(status: Optional[str]) -> str:
    """Map a raw job status to the user-visible state bucket."""
    return {
        JOB_PENDING: STATE_PENDING,
        JOB_LEASED: STATE_PROCESSING,
        JOB_RETRYING: STATE_RETRY,
        JOB_SUCCEEDED: STATE_SUCCEEDED,
        JOB_FAILED: STATE_FAILED,
    }.get(status or JOB_PENDING, STATE_PENDING)


class KnowledgeFileJob(Base):
    __tablename__ = 'knowledge_file_job'

    id = Column(Text, unique=True, primary_key=True)

    # The knowledge base and file this job ingests. The pair is unique so a
    # file attached to a KB has exactly one durable job (retries reuse it).
    knowledge_id = Column(Text, nullable=False, index=True)
    file_id = Column(Text, nullable=False, index=True)
    user_id = Column(Text, nullable=False)
    directory_id = Column(Text, nullable=True)

    status = Column(Text, nullable=False, default=JOB_PENDING, index=True)

    # Execution accounting. ``attempts`` is incremented on every claim.
    attempts = Column(Integer, nullable=False, default=0)
    max_attempts = Column(Integer, nullable=False, default=3)

    # Lease / claiming. ``lease_token`` is a fencing token: every terminal
    # transition must match the token of the lease the worker currently holds.
    lease_owner = Column(Text, nullable=True)
    lease_token = Column(Text, nullable=True)
    lease_expires_at = Column(BigInteger, nullable=True)  # epoch seconds
    next_run_at = Column(BigInteger, nullable=True)  # epoch seconds (backoff)

    # Observability / diagnostics.
    stage = Column(Text, nullable=True)
    last_error = Column(Text, nullable=True)
    last_error_at = Column(BigInteger, nullable=True)

    created_at = Column(BigInteger, nullable=False)
    updated_at = Column(BigInteger, nullable=False)
    completed_at = Column(BigInteger, nullable=True)

    __table_args__ = (
        UniqueConstraint('knowledge_id', 'file_id', name='uq_knowledge_file_job_knowledge_file'),
        Index('ix_knowledge_file_job_dispatch', 'status', 'next_run_at'),
        Index('ix_knowledge_file_job_lease', 'status', 'lease_expires_at'),
        Index('ix_knowledge_file_job_knowledge_status', 'knowledge_id', 'status'),
    )


class KnowledgeFileJobModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    knowledge_id: str
    file_id: str
    user_id: str
    directory_id: Optional[str] = None

    status: str
    state: str = STATE_PENDING

    attempts: int = 0
    max_attempts: int = 3

    lease_owner: Optional[str] = None
    lease_token: Optional[str] = None
    lease_expires_at: Optional[int] = None
    next_run_at: Optional[int] = None

    stage: Optional[str] = None
    last_error: Optional[str] = None
    last_error_at: Optional[int] = None

    created_at: int
    updated_at: int
    completed_at: Optional[int] = None

    # Joined read-only display fields (not columns).
    filename: Optional[str] = None
    content_type: Optional[str] = None
    file_size: Optional[int] = None


class KnowledgeFileJobListResponse(BaseModel):
    items: list[KnowledgeFileJobModel] = Field(default_factory=list)
    total: int = 0
    counts: dict[str, int] = Field(default_factory=dict)


def _now() -> int:
    return int(time.time())


def to_job_model(row: KnowledgeFileJob, *, filename: Optional[str] = None,
                 content_type: Optional[str] = None, file_size: Optional[int] = None) -> KnowledgeFileJobModel:
    return KnowledgeFileJobModel(
        id=row.id,
        knowledge_id=row.knowledge_id,
        file_id=row.file_id,
        user_id=row.user_id,
        directory_id=row.directory_id,
        status=row.status,
        state=job_state(row.status),
        attempts=row.attempts or 0,
        max_attempts=row.max_attempts or 3,
        lease_owner=row.lease_owner,
        lease_token=row.lease_token,
        lease_expires_at=row.lease_expires_at,
        next_run_at=row.next_run_at,
        stage=row.stage,
        last_error=row.last_error,
        last_error_at=row.last_error_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
        completed_at=row.completed_at,
        filename=filename,
        content_type=content_type,
        file_size=file_size,
    )


class KnowledgeFileJobTable:
    """Durable queue operations. All methods use short-lived sessions unless
    an explicit ``db`` is supplied (request-scoped transaction)."""

    # ------------------------------------------------------------------ enqueue

    async def enqueue(
        self,
        *,
        knowledge_id: str,
        file_id: str,
        user_id: str,
        directory_id: Optional[str] = None,
        max_attempts: int = 3,
        db: Optional[AsyncSession] = None,
    ) -> KnowledgeFileJobModel:
        """Create the job for a (knowledge, file) pair, or return the existing
        one.

        A terminal ``failed`` job is reopened for a fresh attempt budget (the
        caller explicitly re-submitted the file). Live / waiting jobs are
        deduplicated so repeated upload notifications cannot create parallel
        work. ``succeeded`` jobs are returned untouched — ingestion is
        idempotent and the chunks already exist.
        """
        now = _now()
        async with get_async_db_context(db) as session:
            row = await self._get_row(knowledge_id, file_id, session)
            if row is not None:
                if row.status == JOB_FAILED:
                    row.status = JOB_PENDING
                    row.attempts = 0
                    row.max_attempts = max_attempts
                    row.lease_owner = None
                    row.lease_token = None
                    row.lease_expires_at = None
                    row.next_run_at = now
                    row.stage = None
                    row.last_error = None
                    row.last_error_at = None
                    row.completed_at = None
                    if directory_id is not None:
                        row.directory_id = directory_id
                    row.updated_at = now
                    await session.commit()
                    await session.refresh(row)
                elif directory_id is not None and row.directory_id != directory_id:
                    row.directory_id = directory_id
                    row.updated_at = now
                    await session.commit()
                    await session.refresh(row)
                return to_job_model(row)

            job = KnowledgeFileJob(
                id=str(uuid.uuid4()),
                knowledge_id=knowledge_id,
                file_id=file_id,
                user_id=user_id,
                directory_id=directory_id,
                status=JOB_PENDING,
                attempts=0,
                max_attempts=max_attempts,
                next_run_at=now,
                created_at=now,
                updated_at=now,
            )
            session.add(job)
            try:
                await session.commit()
            except Exception:
                # Concurrent enqueue of the same pair loses the unique race;
                # re-read the winner instead of failing the upload.
                await session.rollback()
                row = await self._get_row(knowledge_id, file_id, session)
                if row is not None:
                    return to_job_model(row)
                raise
            await session.refresh(job)
            return to_job_model(job)

    # -------------------------------------------------------------------- reads

    async def _get_row(
        self, knowledge_id: str, file_id: str, db: AsyncSession
    ) -> Optional[KnowledgeFileJob]:
        result = await db.execute(
            select(KnowledgeFileJob).filter_by(knowledge_id=knowledge_id, file_id=file_id)
        )
        return result.scalars().first()

    async def get_by_id(self, job_id: str, db: Optional[AsyncSession] = None) -> Optional[KnowledgeFileJobModel]:
        async with get_async_db_context(db) as session:
            row = await session.get(KnowledgeFileJob, job_id)
            return to_job_model(row) if row else None

    async def get_row_by_id(self, job_id: str, db: Optional[AsyncSession] = None) -> Optional[KnowledgeFileJob]:
        async with get_async_db_context(db) as session:
            return await session.get(KnowledgeFileJob, job_id)

    async def get_by_file(
        self, knowledge_id: str, file_id: str, db: Optional[AsyncSession] = None
    ) -> Optional[KnowledgeFileJobModel]:
        async with get_async_db_context(db) as session:
            row = await self._get_row(knowledge_id, file_id, session)
            return to_job_model(row) if row else None

    async def list_for_knowledge(
        self,
        knowledge_id: str,
        *,
        status: Optional[str] = None,
        state: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        db: Optional[AsyncSession] = None,
    ) -> tuple[list[KnowledgeFileJobModel], int, dict[str, int]]:
        async with get_async_db_context(db) as session:
            stmt = select(KnowledgeFileJob).where(KnowledgeFileJob.knowledge_id == knowledge_id)
            count_stmt = select(func.count()).select_from(KnowledgeFileJob).where(
                KnowledgeFileJob.knowledge_id == knowledge_id
            )
            if status:
                stmt = stmt.where(KnowledgeFileJob.status == status)
                count_stmt = count_stmt.where(KnowledgeFileJob.status == status)
            if state:
                raw_statuses = [s for s, bucket in _STATE_TO_STATUSES.items() if bucket == state]
                stmt = stmt.where(KnowledgeFileJob.status.in_(raw_statuses))
                count_stmt = count_stmt.where(KnowledgeFileJob.status.in_(raw_statuses))

            total = (await session.execute(count_stmt)).scalar_one()
            result = await session.execute(
                stmt.order_by(
                    KnowledgeFileJob.created_at.desc(),
                    KnowledgeFileJob.id.asc(),
                ).limit(max(1, min(int(limit), 500))).offset(max(0, int(offset)))
            )
            rows = result.scalars().all()

            counts = await self.counts_for_knowledge(knowledge_id, session=session)

            # Join display metadata from the file table in one query.
            file_ids = [row.file_id for row in rows]
            file_info: dict[str, tuple[Optional[str], Optional[str], Optional[int]]] = {}
            if file_ids:
                from open_webui.models.files import File

                file_rows = await session.execute(
                    select(File.id, File.filename, File.meta).where(File.id.in_(file_ids))
                )
                for fid, filename, meta in file_rows.all():
                    meta = meta if isinstance(meta, dict) else {}
                    file_info[fid] = (
                        filename,
                        (meta.get('content_type') if isinstance(meta.get('content_type'), str) else None),
                        meta.get('size') if isinstance(meta.get('size'), int) else None,
                    )

            items = [
                to_job_model(
                    row,
                    filename=file_info.get(row.file_id, (None, None, None))[0],
                    content_type=file_info.get(row.file_id, (None, None, None))[1],
                    file_size=file_info.get(row.file_id, (None, None, None))[2],
                )
                for row in rows
            ]
            return items, int(total), counts

    async def counts_for_knowledge(
        self, knowledge_id: str, *, session: Optional[AsyncSession] = None, db: Optional[AsyncSession] = None
    ) -> dict[str, int]:
        async with get_async_db_context(session or db) as db_session:
            result = await db_session.execute(
                select(KnowledgeFileJob.status, func.count(KnowledgeFileJob.id))
                .where(KnowledgeFileJob.knowledge_id == knowledge_id)
                .group_by(KnowledgeFileJob.status)
            )
            raw = {status: int(count) for status, count in result.all()}
            counts = {
                JOB_PENDING: raw.get(JOB_PENDING, 0),
                JOB_LEASED: raw.get(JOB_LEASED, 0),
                JOB_RETRYING: raw.get(JOB_RETRYING, 0),
                JOB_SUCCEEDED: raw.get(JOB_SUCCEEDED, 0),
                JOB_FAILED: raw.get(JOB_FAILED, 0),
            }
            # Coarse buckets for the UI.
            counts[STATE_PENDING] = counts[JOB_PENDING]
            counts[STATE_PROCESSING] = counts[JOB_LEASED]
            counts[STATE_RETRY] = counts[JOB_RETRYING]
            counts[STATE_SUCCEEDED] = counts[JOB_SUCCEEDED]
            counts[STATE_FAILED] = counts[JOB_FAILED]
            counts['total'] = sum(raw.values())
            return counts

    # ------------------------------------------------------------------- claim

    async def claim_due(
        self,
        *,
        owner_id: str,
        lease_seconds: int,
        max_active: int,
        now: Optional[int] = None,
        limit: Optional[int] = None,
        db: Optional[AsyncSession] = None,
    ) -> list[KnowledgeFileJobModel]:
        """Atomically claim due jobs up to the concurrency cap.

        The cap is computed from unexpired leases in the table, so it holds
        across processes/workers sharing the database. Each row is flipped with
        a conditional UPDATE (compare-and-set); the rowcount guard means a
        competing claim can never hand the same job to two owners.
        """
        now = now or _now()
        lease_seconds = max(1, int(lease_seconds))
        max_active = max(1, int(max_active))

        async with get_async_db_context(db) as session:
            active = await session.scalar(
                select(func.count())
                .select_from(KnowledgeFileJob)
                .where(
                    KnowledgeFileJob.status == JOB_LEASED,
                    KnowledgeFileJob.lease_expires_at > now,
                )
            ) or 0
            slots = max(0, max_active - int(active))
            if slots <= 0:
                return []
            batch_limit = min(slots, int(limit or slots))

            candidate_stmt = (
                select(KnowledgeFileJob)
                .where(
                    KnowledgeFileJob.status.in_([JOB_PENDING, JOB_RETRYING]),
                    or_(
                        KnowledgeFileJob.next_run_at.is_(None),
                        KnowledgeFileJob.next_run_at <= now,
                    ),
                )
                .order_by(KnowledgeFileJob.created_at.asc(), KnowledgeFileJob.id.asc())
                .limit(batch_limit)
            )
            # PostgreSQL: row-level lock so concurrent claimers block instead
            # of selecting the same rows; the CAS update remains the guard on
            # SQLite and across the board.
            if session.bind is not None and session.bind.dialect.name == 'postgresql':
                candidate_stmt = candidate_stmt.with_for_update(skip_locked=True)

            rows = (await session.execute(candidate_stmt)).scalars().all()
            claimed: list[KnowledgeFileJobModel] = []
            for row in rows:
                token = uuid.uuid4().hex
                expires_at = now + lease_seconds
                result = await session.execute(
                    update(KnowledgeFileJob)
                    .where(
                        KnowledgeFileJob.id == row.id,
                        KnowledgeFileJob.status.in_([JOB_PENDING, JOB_RETRYING]),
                        or_(
                            KnowledgeFileJob.next_run_at.is_(None),
                            KnowledgeFileJob.next_run_at <= now,
                        ),
                    )
                    .values(
                        status=JOB_LEASED,
                        attempts=KnowledgeFileJob.attempts + 1,
                        lease_owner=owner_id,
                        lease_token=token,
                        lease_expires_at=expires_at,
                        next_run_at=None,
                        stage='claimed',
                        updated_at=now,
                    )
                )
                if result.rowcount != 1:
                    continue
                await session.commit()
                fresh = await session.get(KnowledgeFileJob, row.id)
                if fresh is not None and fresh.lease_token == token and fresh.status == JOB_LEASED:
                    claimed.append(to_job_model(fresh))
            return claimed

    async def claim_job_by_id(
        self,
        job_id: str,
        *,
        owner_id: str,
        lease_seconds: int,
        now: Optional[int] = None,
        db: Optional[AsyncSession] = None,
    ) -> Optional[KnowledgeFileJobModel]:
        """Claim one specific job (used by synchronous request paths and
        tests). Forces a waiting/retrying job to become due immediately."""
        now = now or _now()
        async with get_async_db_context(db) as session:
            row = await session.get(KnowledgeFileJob, job_id)
            if row is None:
                return None
            if row.status == JOB_SUCCEEDED:
                return to_job_model(row)
            if row.status == JOB_LEASED:
                # An active lease (possibly our own re-entry) is not stolen.
                return None
            token = uuid.uuid4().hex
            result = await session.execute(
                update(KnowledgeFileJob)
                .where(
                    KnowledgeFileJob.id == job_id,
                    KnowledgeFileJob.status.in_([JOB_PENDING, JOB_RETRYING]),
                )
                .values(
                    status=JOB_LEASED,
                    attempts=KnowledgeFileJob.attempts + 1,
                    lease_owner=owner_id,
                    lease_token=token,
                    lease_expires_at=now + max(1, int(lease_seconds)),
                    next_run_at=None,
                    stage='claimed',
                    updated_at=now,
                )
            )
            if result.rowcount != 1:
                await session.rollback()
                return None
            await session.commit()
            fresh = await session.get(KnowledgeFileJob, job_id)
            return to_job_model(fresh) if fresh else None

    # ------------------------------------------------------------- lease keepalive

    async def heartbeat(
        self,
        job_id: str,
        token: str,
        *,
        lease_seconds: int,
        now: Optional[int] = None,
        db: Optional[AsyncSession] = None,
    ) -> bool:
        """Extend the lease. Returns False if the lease was lost (reclaimed)."""
        now = now or _now()
        async with get_async_db_context(db) as session:
            result = await session.execute(
                update(KnowledgeFileJob)
                .where(
                    KnowledgeFileJob.id == job_id,
                    KnowledgeFileJob.lease_token == token,
                    KnowledgeFileJob.status == JOB_LEASED,
                )
                .values(lease_expires_at=now + max(1, int(lease_seconds)), updated_at=now)
            )
            await session.commit()
            return result.rowcount == 1

    async def set_stage(
        self, job_id: str, token: str, stage: str, db: Optional[AsyncSession] = None
    ) -> bool:
        async with get_async_db_context(db) as session:
            result = await session.execute(
                update(KnowledgeFileJob)
                .where(
                    KnowledgeFileJob.id == job_id,
                    KnowledgeFileJob.lease_token == token,
                    KnowledgeFileJob.status == JOB_LEASED,
                )
                .values(stage=stage, updated_at=_now())
            )
            await session.commit()
            return result.rowcount == 1

    # ------------------------------------------------------------ transitions

    async def complete(
        self, job_id: str, token: str, *, db: Optional[AsyncSession] = None
    ) -> bool:
        """Mark the job succeeded. Fenced by the lease token."""
        now = _now()
        async with get_async_db_context(db) as session:
            result = await session.execute(
                update(KnowledgeFileJob)
                .where(
                    KnowledgeFileJob.id == job_id,
                    KnowledgeFileJob.lease_token == token,
                    KnowledgeFileJob.status == JOB_LEASED,
                )
                .values(
                    status=JOB_SUCCEEDED,
                    stage='done',
                    lease_owner=None,
                    lease_token=None,
                    lease_expires_at=None,
                    next_run_at=None,
                    last_error=None,
                    completed_at=now,
                    updated_at=now,
                )
            )
            await session.commit()
            return result.rowcount == 1

    async def fail_attempt(
        self,
        job_id: str,
        token: str,
        error: str,
        *,
        max_attempts: int,
        backoff_seconds: int,
        retryable: bool = True,
        now: Optional[int] = None,
        db: Optional[AsyncSession] = None,
    ) -> str:
        """Record a failed attempt and either schedule a retry or terminate.

        Returns the resulting status (``retrying`` or ``failed``). The transition
        is fenced by the lease token.
        """
        now = now or _now()
        error = (error or 'Unknown processing error')[:4000]
        async with get_async_db_context(db) as session:
            row = await session.get(KnowledgeFileJob, job_id)
            if row is None or row.lease_token != token or row.status != JOB_LEASED:
                # Lease lost: the current owner will reconcile the row.
                return row.status if row else JOB_FAILED

            attempts = int(row.attempts or 1)
            if not retryable or attempts >= max(1, int(max_attempts)):
                row.status = JOB_FAILED
                row.stage = 'failed'
                row.lease_owner = None
                row.lease_token = None
                row.lease_expires_at = None
                row.next_run_at = None
                row.last_error = error
                row.last_error_at = now
                row.completed_at = now
                row.updated_at = now
                await session.commit()
                return JOB_FAILED

            row.status = JOB_RETRYING
            row.stage = 'retry-wait'
            row.lease_owner = None
            row.lease_token = None
            row.lease_expires_at = None
            row.next_run_at = now + max(0, int(backoff_seconds))
            row.last_error = error
            row.last_error_at = now
            row.updated_at = now
            await session.commit()
            return JOB_RETRYING

    async def mark_failed_terminal(
        self, job_id: str, error: str, *, now: Optional[int] = None, db: Optional[AsyncSession] = None
    ) -> None:
        """Force a job to the terminal failed state (e.g. missing file/KB)."""
        now = now or _now()
        async with get_async_db_context(db) as session:
            row = await session.get(KnowledgeFileJob, job_id)
            if row is None or row.status == JOB_SUCCEEDED:
                return
            row.status = JOB_FAILED
            row.stage = 'failed'
            row.lease_owner = None
            row.lease_token = None
            row.lease_expires_at = None
            row.next_run_at = None
            row.last_error = (error or 'Unknown processing error')[:4000]
            row.last_error_at = now
            row.completed_at = now
            row.updated_at = now
            await session.commit()

    # --------------------------------------------------------------- recovery

    async def reap_stale_leases(
        self, *, now: Optional[int] = None, db: Optional[AsyncSession] = None
    ) -> list[str]:
        """Requeue jobs whose lease has expired (crashed / restarted worker).

        Only *lost* leases are touched: rows still inside their lease window
        belong to a possibly-live worker and are left alone. Returns the
        requeued job ids.
        """
        now = now or _now()
        requeued: list[str] = []
        async with get_async_db_context(db) as session:
            rows = (
                await session.execute(
                    select(KnowledgeFileJob).where(
                        KnowledgeFileJob.status == JOB_LEASED,
                        KnowledgeFileJob.lease_expires_at.is_not(None),
                        KnowledgeFileJob.lease_expires_at <= now,
                    )
                )
            ).scalars().all()
            for row in rows:
                result = await session.execute(
                    update(KnowledgeFileJob)
                    .where(
                        KnowledgeFileJob.id == row.id,
                        KnowledgeFileJob.status == JOB_LEASED,
                        KnowledgeFileJob.lease_expires_at <= now,
                    )
                    .values(
                        status=JOB_PENDING,
                        lease_owner=None,
                        lease_token=None,
                        lease_expires_at=None,
                        next_run_at=now,
                        stage='recovered',
                        updated_at=now,
                    )
                )
                if result.rowcount == 1:
                    requeued.append(row.id)
            await session.commit()
            if requeued:
                log.warning('Reclaimed %s expired knowledge-file lease(s): %s', len(requeued), requeued)
            return requeued

    async def release_owner_leases(self, owner_id: str, *, db: Optional[AsyncSession] = None) -> int:
        """Graceful shutdown: hand this worker's in-flight leases back to the
        queue immediately so a restart does not wait for lease expiry."""
        now = _now()
        async with get_async_db_context(db) as session:
            result = await session.execute(
                update(KnowledgeFileJob)
                .where(
                    KnowledgeFileJob.status == JOB_LEASED,
                    KnowledgeFileJob.lease_owner == owner_id,
                )
                .values(
                    status=JOB_PENDING,
                    lease_owner=None,
                    lease_token=None,
                    lease_expires_at=None,
                    next_run_at=now,
                    stage='shutdown-release',
                    updated_at=now,
                )
            )
            await session.commit()
            return int(result.rowcount or 0)

    async def reset_for_retry(
        self, job_id: str, *, now: Optional[int] = None, db: Optional[AsyncSession] = None
    ) -> Optional[KnowledgeFileJobModel]:
        """Manual retry of a terminal-failed or waiting job: fresh attempt
        budget and immediate eligibility."""
        now = now or _now()
        async with get_async_db_context(db) as session:
            row = await session.get(KnowledgeFileJob, job_id)
            if row is None:
                return None
            if row.status == JOB_LEASED:
                # A running job must be stopped / allowed to finish first.
                return None
            row.status = JOB_PENDING
            row.attempts = 0
            row.lease_owner = None
            row.lease_token = None
            row.lease_expires_at = None
            row.next_run_at = now
            row.stage = 'manual-retry'
            row.last_error = None
            row.last_error_at = None
            row.completed_at = None
            row.updated_at = now
            await session.commit()
            await session.refresh(row)
            return to_job_model(row)

    async def delete_job(self, job_id: str, db: Optional[AsyncSession] = None) -> bool:
        async with get_async_db_context(db) as session:
            await session.execute(delete(KnowledgeFileJob).where(KnowledgeFileJob.id == job_id))
            await session.commit()
            return True


# Reverse map for state filtering.
_STATE_TO_STATUSES = {
    STATE_PENDING: [JOB_PENDING],
    STATE_PROCESSING: [JOB_LEASED],
    STATE_RETRY: [JOB_RETRYING],
    STATE_SUCCEEDED: [JOB_SUCCEEDED],
    STATE_FAILED: [JOB_FAILED],
}


KnowledgeFileJobs = KnowledgeFileJobTable()

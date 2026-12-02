"""ORM models for restricted inference delegation.

Four tables:

* ``delegation_connection`` — department-funded provider connections
  (base URL + sealed key + allow-listed models).  The key never leaves the
  server in plaintext.
* ``delegation_assistant`` — a published assistant pinned to one connection
  and one model, with an administrator approval state machine.
* ``delegation_run`` — one delegated inference request with the resolved
  identities (creator / runner / funding connection), terminal status and
  provider usage.  This is the billing/audit record.
* ``delegation_audit_log`` — management and security events.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import JSON

from open_webui.delegation.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_id(prefix: str) -> str:
    return f'{prefix}_{uuid.uuid4().hex[:24]}'


# Assistant approval states -------------------------------------------------
STATUS_PENDING = 'pending'  # created by employee, awaiting admin approval
STATUS_APPROVED = 'approved'  # admin-approved; runners may invoke
STATUS_REVOKED = 'revoked'  # approval withdrawn; new runs rejected
STATUS_REJECTED = 'rejected'  # admin rejected the publication

APPROVAL_STATUSES = (STATUS_PENDING, STATUS_APPROVED, STATUS_REVOKED, STATUS_REJECTED)

# Run lifecycle states -------------------------------------------------------
RUN_QUEUED = 'queued'
RUN_RUNNING = 'running'
RUN_SUCCEEDED = 'succeeded'
RUN_FAILED = 'failed'
RUN_CANCELLED = 'cancelled'

RUN_STATUSES = (RUN_QUEUED, RUN_RUNNING, RUN_SUCCEEDED, RUN_FAILED, RUN_CANCELLED)
TERMINAL_RUN_STATUSES = (RUN_SUCCEEDED, RUN_FAILED, RUN_CANCELLED)

# Connection lifecycle -------------------------------------------------------
CONNECTION_ACTIVE = 'active'
CONNECTION_DISABLED = 'disabled'

# Audit actions --------------------------------------------------------------
AUDIT_CONNECTION_CREATE = 'connection.create'
AUDIT_CONNECTION_UPDATE = 'connection.update'
AUDIT_ASSISTANT_CREATE = 'assistant.create'
AUDIT_ASSISTANT_UPDATE = 'assistant.update'
AUDIT_ASSISTANT_DELETE = 'assistant.delete'
AUDIT_APPROVE = 'approval.approve'
AUDIT_REVOKE = 'approval.revoke'
AUDIT_REJECT = 'approval.reject'
AUDIT_RUN_CREATE = 'run.create'
AUDIT_RUN_CANCEL = 'run.cancel'
AUDIT_RUN_TERMINAL = 'run.terminal'
AUDIT_RUN_DENIED = 'run.denied'

AUDIT_ACTIONS = (
    AUDIT_CONNECTION_CREATE,
    AUDIT_CONNECTION_UPDATE,
    AUDIT_ASSISTANT_CREATE,
    AUDIT_ASSISTANT_UPDATE,
    AUDIT_ASSISTANT_DELETE,
    AUDIT_APPROVE,
    AUDIT_REVOKE,
    AUDIT_REJECT,
    AUDIT_RUN_CREATE,
    AUDIT_RUN_CANCEL,
    AUDIT_RUN_TERMINAL,
    AUDIT_RUN_DENIED,
)


class DelegationConnection(Base):
    """A server-side funded provider connection (the department's quota)."""

    __tablename__ = 'delegation_connection'

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id('conn'))
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    provider: Mapped[str] = mapped_column(String(64), default='openai_compatible', nullable=False)
    base_url: Mapped[str] = mapped_column(String(500), nullable=False)
    api_key_encrypted: Mapped[str] = mapped_column(Text, nullable=False)
    api_key_masked: Mapped[str] = mapped_column(String(64), default='', nullable=False)
    # Models this funded connection is permitted to serve (底层模型权限).
    allowed_models: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    owner_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    owner_name: Mapped[str] = mapped_column(String(200), default='', nullable=False)
    status: Mapped[str] = mapped_column(String(32), default=CONNECTION_ACTIVE, nullable=False, index=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class DelegationAssistant(Base):
    """An employee-published assistant pinned to one funded connection+model."""

    __tablename__ = 'delegation_assistant'

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id('asst'))
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Creator identity (创建者权限 is judged against this).
    creator_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    creator_name: Mapped[str] = mapped_column(String(200), default='', nullable=False)

    # The immutable-for-a-version delegation pin: exactly one connection and
    # one model.  Runners can never supply or override these.
    connection_id: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    model: Mapped[str] = mapped_column(String(200), nullable=False)
    system_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Admin approval state machine.
    approval_status: Mapped[str] = mapped_column(String(32), default=STATUS_PENDING, nullable=False, index=True)
    approver_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    approver_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoke_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    reject_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class DelegationRun(Base):
    """One delegated inference request and its billing/audit record."""

    __tablename__ = 'delegation_run'

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id('run'))
    assistant_id: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    assistant_name: Mapped[str] = mapped_column(String(200), nullable=False)

    # Identity snapshots: the three separately-judged principals.
    creator_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    creator_name: Mapped[str] = mapped_column(String(200), default='', nullable=False)
    runner_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    runner_name: Mapped[str] = mapped_column(String(200), default='', nullable=False)

    # The ACTUAL funding connection used — resolved server-side from the
    # assistant pin, never from the request.
    connection_id: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    connection_name: Mapped[str] = mapped_column(String(200), default='', nullable=False)
    provider_base_url: Mapped[str] = mapped_column(String(500), nullable=False)
    model: Mapped[str] = mapped_column(String(200), nullable=False, index=True)

    # Request payload (only runner-supplied messages + bounded sampling).
    request_messages: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Lifecycle.
    status: Mapped[str] = mapped_column(String(32), default=RUN_QUEUED, nullable=False, index=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    cancel_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    # Provider result / usage (billing against the funding connection).
    provider_request_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    finish_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    response_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    billing_recorded: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Error / denial details and the per-check authorization snapshot.
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    authz_detail: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class DelegationAuditLog(Base):
    """Append-only management/security audit trail."""

    __tablename__ = 'delegation_audit_log'

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id('audit'))
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)
    actor_id: Mapped[str] = mapped_column(String(64), default='', nullable=False, index=True)
    actor_name: Mapped[str] = mapped_column(String(200), default='', nullable=False)
    actor_role: Mapped[str] = mapped_column(String(32), default='', nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    target_type: Mapped[str] = mapped_column(String(32), default='', nullable=False)
    target_id: Mapped[str] = mapped_column(String(40), default='', nullable=False, index=True)
    result: Mapped[str] = mapped_column(String(16), default='success', nullable=False)  # success | denied
    detail: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

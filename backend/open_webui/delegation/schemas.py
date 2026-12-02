"""Pydantic request/response schemas and ORM serializers."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from open_webui.delegation.models import (
    DelegationAssistant,
    DelegationAuditLog,
    DelegationConnection,
    DelegationRun,
)


# ---------------------------------------------------------------------------
# Funding connections
# ---------------------------------------------------------------------------


class ConnectionCreate(BaseModel):
    model_config = ConfigDict(extra='forbid')

    name: str = Field(min_length=1, max_length=200)
    base_url: str = Field(
        min_length=1, max_length=500, description='Provider base URL, e.g. https://api.example.com/v1'
    )
    api_key: str = Field(
        min_length=1, max_length=500, description='Funded provider key; sealed at rest, never returned'
    )
    allowed_models: list[str] = Field(min_length=1)
    provider: Literal['openai_compatible'] = 'openai_compatible'
    note: str | None = None

    @field_validator('base_url')
    @classmethod
    def _validate_base_url(cls, v: str) -> str:
        v = v.strip().rstrip('/')
        if not (v.startswith('http://') or v.startswith('https://')):
            raise ValueError('base_url must be an http(s) URL')
        return v

    @field_validator('allowed_models')
    @classmethod
    def _validate_models(cls, v: list[str]) -> list[str]:
        models = [m.strip() for m in v if m and m.strip()]
        if not models:
            raise ValueError('allowed_models must contain at least one model')
        if len(set(models)) != len(models):
            raise ValueError('allowed_models must not contain duplicates')
        return models


class ConnectionUpdate(BaseModel):
    model_config = ConfigDict(extra='forbid')

    name: str | None = Field(default=None, min_length=1, max_length=200)
    base_url: str | None = Field(default=None, min_length=1, max_length=500)
    api_key: str | None = Field(default=None, min_length=1, max_length=500)
    allowed_models: list[str] | None = None
    status: Literal['active', 'disabled'] | None = None
    note: str | None = None

    @field_validator('base_url')
    @classmethod
    def _validate_base_url(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip().rstrip('/')
        if not (v.startswith('http://') or v.startswith('https://')):
            raise ValueError('base_url must be an http(s) URL')
        return v

    @field_validator('allowed_models')
    @classmethod
    def _validate_models(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return v
        models = [m.strip() for m in v if m and m.strip()]
        if not models:
            raise ValueError('allowed_models must contain at least one model')
        return models


class ConnectionOut(BaseModel):
    id: str
    name: str
    provider: str
    base_url: str
    allowed_models: list[str]
    owner_id: str
    owner_name: str
    status: str
    note: str | None = None
    api_key_masked: str
    created_by: str
    created_at: datetime
    updated_at: datetime


class ConnectionCatalogItem(BaseModel):
    """Creator-facing catalog: enough to choose a pin, never any credential."""

    id: str
    name: str
    provider: str
    base_url: str
    allowed_models: list[str]
    status: str


def connection_out(row: DelegationConnection) -> ConnectionOut:
    return ConnectionOut(
        id=row.id,
        name=row.name,
        provider=row.provider,
        base_url=row.base_url,
        allowed_models=list(row.allowed_models or []),
        owner_id=row.owner_id,
        owner_name=row.owner_name,
        status=row.status,
        note=row.note,
        api_key_masked=row.api_key_masked,
        created_by=row.created_by,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def catalog_item(row: DelegationConnection) -> ConnectionCatalogItem:
    return ConnectionCatalogItem(
        id=row.id,
        name=row.name,
        provider=row.provider,
        base_url=row.base_url,
        allowed_models=list(row.allowed_models or []),
        status=row.status,
    )


# ---------------------------------------------------------------------------
# Published assistants
# ---------------------------------------------------------------------------


class AssistantCreate(BaseModel):
    model_config = ConfigDict(extra='forbid')

    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=4000)
    connection_id: str = Field(min_length=1, max_length=40)
    model: str = Field(min_length=1, max_length=200)
    system_prompt: str | None = Field(default=None, max_length=20000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=200000)


class AssistantUpdate(BaseModel):
    model_config = ConfigDict(extra='forbid')

    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=4000)
    connection_id: str | None = Field(default=None, min_length=1, max_length=40)
    model: str | None = Field(default=None, min_length=1, max_length=200)
    system_prompt: str | None = Field(default=None, max_length=20000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=200000)


class ApprovalAction(BaseModel):
    model_config = ConfigDict(extra='forbid')

    action: Literal['approve', 'revoke', 'reject']
    reason: str | None = Field(default=None, max_length=2000)


class AssistantOut(BaseModel):
    id: str
    name: str
    description: str | None = None
    creator_id: str
    creator_name: str
    connection_id: str
    model: str
    system_prompt: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    approval_status: str
    approver_id: str | None = None
    approver_name: str | None = None
    approved_at: datetime | None = None
    revoked_by: str | None = None
    revoked_at: datetime | None = None
    revoke_reason: str | None = None
    reject_reason: str | None = None
    version: int
    created_at: datetime
    updated_at: datetime
    # Embedded, non-secret connection summary.
    connection: ConnectionCatalogItem | None = None


def assistant_out(row: DelegationAssistant, connection: DelegationConnection | None = None) -> AssistantOut:
    return AssistantOut(
        id=row.id,
        name=row.name,
        description=row.description,
        creator_id=row.creator_id,
        creator_name=row.creator_name,
        connection_id=row.connection_id,
        model=row.model,
        system_prompt=row.system_prompt,
        temperature=row.temperature,
        max_tokens=row.max_tokens,
        approval_status=row.approval_status,
        approver_id=row.approver_id,
        approver_name=row.approver_name,
        approved_at=row.approved_at,
        revoked_by=row.revoked_by,
        revoked_at=row.revoked_at,
        revoke_reason=row.revoke_reason,
        reject_reason=row.reject_reason,
        version=row.version,
        created_at=row.created_at,
        updated_at=row.updated_at,
        connection=catalog_item(connection) if connection is not None else None,
    )


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra='forbid')

    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=100000)


class RunCreate(BaseModel):
    """Runner request.

    Deliberately has **no** model/base_url/api_key/connection fields and
    forbids extra keys: the invocation target is always the assistant's saved
    pin.  Any attempt to supply an override is a 422 rather than a silent
    fallback.
    """

    model_config = ConfigDict(extra='forbid')

    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=200000)


class RunOut(BaseModel):
    """Run record returned to clients.

    The raw runner messages are stored server-side for audit/replay but are
    not echoed in this DTO; the resolved sampling parameters are included so
    clients can see the assistant-pinned configuration that was applied.
    """

    id: str
    assistant_id: str
    assistant_name: str
    creator_id: str
    creator_name: str
    runner_id: str
    runner_name: str
    connection_id: str
    connection_name: str
    provider_base_url: str
    model: str
    temperature: float | None = None
    max_tokens: int | None = None
    status: str
    cancel_requested: bool
    cancel_reason: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    provider_request_id: str | None = None
    finish_reason: str | None = None
    response_text: str | None = None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    billing_recorded: bool
    error_code: str | None = None
    error_message: str | None = None
    authz_detail: dict[str, Any] = Field(default_factory=dict)


def run_out(row: DelegationRun) -> RunOut:
    return RunOut(
        id=row.id,
        assistant_id=row.assistant_id,
        assistant_name=row.assistant_name,
        creator_id=row.creator_id,
        creator_name=row.creator_name,
        runner_id=row.runner_id,
        runner_name=row.runner_name,
        connection_id=row.connection_id,
        connection_name=row.connection_name,
        provider_base_url=row.provider_base_url,
        model=row.model,
        temperature=row.temperature,
        max_tokens=row.max_tokens,
        status=row.status,
        cancel_requested=row.cancel_requested,
        cancel_reason=row.cancel_reason,
        created_at=row.created_at,
        started_at=row.started_at,
        finished_at=row.finished_at,
        provider_request_id=row.provider_request_id,
        finish_reason=row.finish_reason,
        response_text=row.response_text,
        prompt_tokens=row.prompt_tokens,
        completion_tokens=row.completion_tokens,
        total_tokens=row.total_tokens,
        billing_recorded=row.billing_recorded,
        error_code=row.error_code,
        error_message=row.error_message,
        authz_detail=row.authz_detail or {},
    )


# ---------------------------------------------------------------------------
# Audit + usage reports
# ---------------------------------------------------------------------------


class AuditOut(BaseModel):
    id: str
    ts: datetime
    actor_id: str
    actor_name: str
    actor_role: str
    action: str
    target_type: str
    target_id: str
    result: str
    detail: dict[str, Any] = Field(default_factory=dict)


def audit_out(row: DelegationAuditLog) -> AuditOut:
    return AuditOut(
        id=row.id,
        ts=row.ts,
        actor_id=row.actor_id,
        actor_name=row.actor_name,
        actor_role=row.actor_role,
        action=row.action,
        target_type=row.target_type,
        target_id=row.target_id,
        result=row.result,
        detail=row.detail or {},
    )


class UsageGroup(BaseModel):
    key: str
    label: str = ''
    runs: int = 0
    succeeded_runs: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class UsageReport(BaseModel):
    total_runs: int
    succeeded_runs: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    by_connection: list[UsageGroup]
    by_assistant: list[UsageGroup]
    by_runner: list[UsageGroup]

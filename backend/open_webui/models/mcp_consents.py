"""Persisted per-user / per-App / per-Connection read-only MCP consent grants
and the redacted consent audit trail.

The decision logic lives in :mod:`open_webui.utils.mcp_consent` (stdlib-only
and fully tested); this module only persists its grant snapshots and audit
events.  The audit table intentionally has no argument/parameter columns:
consent audit events record tool names and risk *codes*, never call values.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Mapping
from typing import Any

from open_webui.internal.db import Base, get_async_db_context
from open_webui.utils.mcp_consent import (
    SCOPE_READ_ONLY,
    AuditEvent,
    ConsentGrant,
    ConsentScope,
    ToolDescriptor,
    build_readonly_snapshot,
    inventory_fingerprint,
)
from sqlalchemy import JSON, BigInteger, Column, Index, Text, select
from sqlalchemy.ext.asyncio import AsyncSession

log = logging.getLogger(__name__)


class MCPToolConsentGrantRow(Base):
    __tablename__ = 'mcp_tool_consent_grant'

    id = Column(Text, primary_key=True)
    user_id = Column(Text, nullable=False)
    app_id = Column(Text, nullable=False)
    connection_id = Column(Text, nullable=False)
    mode = Column(Text, nullable=False, default=SCOPE_READ_ONLY)
    version = Column(BigInteger, nullable=False, default=1)
    status = Column(Text, nullable=False, default='active')  # active | revoked | superseded
    source = Column(Text, nullable=False, default='user_prompt')
    # Snapshot: {tool_name: {name, fingerprint, classification, classification_source}}
    tools = Column(JSON, nullable=False, default=dict)
    inventory_fingerprint = Column(Text, nullable=False, default='')
    created_at = Column(BigInteger, nullable=False)
    updated_at = Column(BigInteger, nullable=False)
    revoked_at = Column(BigInteger, nullable=True)
    revoke_reason = Column(Text, nullable=True)

    __table_args__ = (Index('idx_mcp_consent_scope', 'user_id', 'app_id', 'connection_id', 'status'),)


class MCPToolConsentAuditRow(Base):
    __tablename__ = 'mcp_tool_consent_audit'

    id = Column(Text, primary_key=True)
    ts = Column(BigInteger, nullable=False)
    event_type = Column(Text, nullable=False)
    user_id = Column(Text, nullable=False)
    app_id = Column(Text, nullable=False)
    connection_id = Column(Text, nullable=False)
    session_id = Column(Text, nullable=True)
    tool_name = Column(Text, nullable=True)
    grant_id = Column(Text, nullable=True)
    decision = Column(Text, nullable=False)
    reason = Column(Text, nullable=False)
    risk_codes = Column(JSON, nullable=False, default=list)
    tool_names = Column(JSON, nullable=False, default=list)

    __table_args__ = (
        Index('idx_mcp_consent_audit_user_ts', 'user_id', 'ts'),
        Index('idx_mcp_consent_audit_type', 'event_type'),
    )


def _epoch_seconds() -> int:
    return int(time.time())


def row_to_grant(row: MCPToolConsentGrantRow) -> ConsentGrant:
    return ConsentGrant.from_dict(
        {
            'id': row.id,
            'scope': {
                'user_id': row.user_id,
                'app_id': row.app_id,
                'connection_id': row.connection_id,
            },
            'mode': row.mode,
            'version': int(row.version or 1),
            'status': row.status,
            'source': row.source,
            'inventory_fingerprint': row.inventory_fingerprint or '',
            'tools': row.tools or {},
            'created_at': float(row.created_at or _epoch_seconds()),
            'updated_at': float(row.updated_at or _epoch_seconds()),
            'revoked_at': float(row.revoked_at) if row.revoked_at else None,
            'revoke_reason': row.revoke_reason,
        }
    )


class MCPToolConsentsTable:
    async def create_grant(
        self,
        scope: ConsentScope,
        inventory: Mapping[str, ToolDescriptor],
        *,
        source: str = 'user_prompt',
        db: AsyncSession | None = None,
    ) -> ConsentGrant:
        """Snapshot the current read-only tools and activate a new grant.

        Any prior active grant for the exact scope is superseded so the new
        fingerprint snapshot takes effect on the next call.  Grants are
        always scoped to one user x app x connection triple.
        """
        now = _epoch_seconds()
        snapshot = build_readonly_snapshot(inventory)
        snapshot_json = {name: tool.to_dict() for name, tool in snapshot.items()}

        async with get_async_db_context(db) as db:
            previous = await db.scalars(
                select(MCPToolConsentGrantRow)
                .where(
                    MCPToolConsentGrantRow.user_id == scope.user_id,
                    MCPToolConsentGrantRow.app_id == scope.app_id,
                    MCPToolConsentGrantRow.connection_id == scope.connection_id,
                    MCPToolConsentGrantRow.status == 'active',
                )
                .order_by(MCPToolConsentGrantRow.created_at.desc())
            )
            previous_rows = list(previous)
            version = (int(previous_rows[0].version) + 1) if previous_rows else 1
            for old in previous_rows:
                old.status = 'superseded'
                old.revoked_at = now
                old.revoke_reason = 'replaced_by_refreshed_grant'
                old.updated_at = now

            row = MCPToolConsentGrantRow(
                id=uuid.uuid4().hex,
                user_id=scope.user_id,
                app_id=scope.app_id,
                connection_id=scope.connection_id,
                mode=SCOPE_READ_ONLY,
                version=version,
                status='active',
                source=source,
                tools=snapshot_json,
                inventory_fingerprint=inventory_fingerprint(inventory),
                created_at=now,
                updated_at=now,
            )
            db.add(row)
            await db.commit()
            await db.refresh(row)
            return row_to_grant(row)

    async def _get_row(
        self,
        db: AsyncSession,
        user_id: str,
        app_id: str,
        connection_id: str,
        *,
        active_only: bool,
    ) -> MCPToolConsentGrantRow | None:
        conditions = [
            MCPToolConsentGrantRow.user_id == user_id,
            MCPToolConsentGrantRow.app_id == app_id,
            MCPToolConsentGrantRow.connection_id == connection_id,
        ]
        if active_only:
            conditions.append(MCPToolConsentGrantRow.status == 'active')
        result = await db.scalars(
            select(MCPToolConsentGrantRow)
            .where(*conditions)
            .order_by(MCPToolConsentGrantRow.created_at.desc())
            .limit(1)
        )
        return result.first()

    async def get_active_grant(
        self,
        user_id: str,
        app_id: str,
        connection_id: str,
        db: AsyncSession | None = None,
    ) -> ConsentGrant | None:
        async with get_async_db_context(db) as db:
            row = await self._get_row(db, user_id, app_id, connection_id, active_only=True)
            return row_to_grant(row) if row else None

    async def get_latest_grant(
        self,
        user_id: str,
        app_id: str,
        connection_id: str,
        db: AsyncSession | None = None,
    ) -> ConsentGrant | None:
        async with get_async_db_context(db) as db:
            row = await self._get_row(db, user_id, app_id, connection_id, active_only=False)
            return row_to_grant(row) if row else None

    async def revoke_grant(
        self,
        grant_id: str,
        *,
        user_id: str | None = None,
        reason: str = 'user_revoked',
        db: AsyncSession | None = None,
    ) -> bool:
        """Revoke a grant by id.  With ``user_id`` the row must belong to it."""
        now = _epoch_seconds()
        async with get_async_db_context(db) as db:
            row = await db.get(MCPToolConsentGrantRow, grant_id)
            if row is None or row.status != 'active':
                return False
            if user_id is not None and row.user_id != user_id:
                return False
            row.status = 'revoked'
            row.revoked_at = now
            row.revoke_reason = reason
            row.updated_at = now
            await db.commit()
            await self.append_audit(
                AuditEvent(
                    event_type='mcp_consent.revoked',
                    user_id=row.user_id,
                    app_id=row.app_id,
                    connection_id=row.connection_id,
                    decision='confirm',
                    reason='grant_revoked',
                    grant_id=row.id,
                    ts=float(now),
                ),
                db=db,
            )
            return True

    async def revoke_scope(
        self,
        user_id: str,
        app_id: str,
        connection_id: str,
        *,
        reason: str = 'user_revoked',
        db: AsyncSession | None = None,
    ) -> ConsentGrant | None:
        now = _epoch_seconds()
        async with get_async_db_context(db) as db:
            row = await self._get_row(db, user_id, app_id, connection_id, active_only=True)
            if row is None:
                return None
            row.status = 'revoked'
            row.revoked_at = now
            row.revoke_reason = reason
            row.updated_at = now
            await db.commit()
            await self.append_audit(
                AuditEvent(
                    event_type='mcp_consent.revoked',
                    user_id=user_id,
                    app_id=app_id,
                    connection_id=connection_id,
                    decision='confirm',
                    reason='grant_revoked',
                    grant_id=row.id,
                    ts=float(now),
                ),
                db=db,
            )
            return row_to_grant(row)

    async def list_grants(
        self,
        user_id: str,
        *,
        app_id: str | None = None,
        connection_id: str | None = None,
        active_only: bool = True,
        db: AsyncSession | None = None,
    ) -> list[dict[str, Any]]:
        async with get_async_db_context(db) as db:
            conditions = [MCPToolConsentGrantRow.user_id == user_id]
            if active_only:
                conditions.append(MCPToolConsentGrantRow.status == 'active')
            if app_id:
                conditions.append(MCPToolConsentGrantRow.app_id == app_id)
            if connection_id:
                conditions.append(MCPToolConsentGrantRow.connection_id == connection_id)
            rows = await db.scalars(
                select(MCPToolConsentGrantRow).where(*conditions).order_by(MCPToolConsentGrantRow.updated_at.desc())
            )
            return [row_to_grant(row).to_dict() for row in rows.all()]

    async def append_audit(
        self,
        event: AuditEvent | Mapping[str, Any],
        db: AsyncSession | None = None,
    ) -> None:
        """Persist a redacted audit event.  Never accepts argument values."""
        data = event.to_dict() if isinstance(event, AuditEvent) else dict(event)
        try:
            async with get_async_db_context(db) as db:
                row = MCPToolConsentAuditRow(
                    id=str(data.get('id') or uuid.uuid4().hex),
                    ts=int(float(data.get('ts') or time.time())),
                    event_type=str(data.get('event_type') or ''),
                    user_id=str(data.get('user_id') or ''),
                    app_id=str(data.get('app_id') or ''),
                    connection_id=str(data.get('connection_id') or ''),
                    session_id=data.get('session_id'),
                    tool_name=data.get('tool_name'),
                    grant_id=data.get('grant_id'),
                    decision=str(data.get('decision') or ''),
                    reason=str(data.get('reason') or ''),
                    risk_codes=list(data.get('risk_codes') or []),
                    tool_names=list(data.get('tool_names') or []),
                )
                db.add(row)
                await db.commit()
        except Exception as exc:  # audit failures must never break a tool call
            log.warning('Failed to persist MCP consent audit event: %s', exc)

    async def list_audit(
        self,
        user_id: str,
        *,
        limit: int = 100,
        db: AsyncSession | None = None,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit or 100), 500))
        async with get_async_db_context(db) as db:
            rows = await db.scalars(
                select(MCPToolConsentAuditRow)
                .where(MCPToolConsentAuditRow.user_id == user_id)
                .order_by(MCPToolConsentAuditRow.ts.desc())
                .limit(limit)
            )
            return [
                {
                    'id': row.id,
                    'ts': row.ts,
                    'event_type': row.event_type,
                    'user_id': row.user_id,
                    'app_id': row.app_id,
                    'connection_id': row.connection_id,
                    'session_id': row.session_id,
                    'tool_name': row.tool_name,
                    'grant_id': row.grant_id,
                    'decision': row.decision,
                    'reason': row.reason,
                    'risk_codes': list(row.risk_codes or []),
                    'tool_names': list(row.tool_names or []),
                }
                for row in rows.all()
            ]


MCPToolConsents = MCPToolConsentsTable()

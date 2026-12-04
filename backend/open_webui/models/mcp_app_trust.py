"""Persistent, short-lived trust grants and one-time approvals for MCP App calls.

A trust grant is scoped to one authenticated user, one chat, one rendered App
instance (embed), one server/app-tool binding and one called tool, and records
the exact argument/tool-definition fingerprints plus a short expiry. Revocation
is an immediate ``revoked_at`` update; the policy matcher never treats a revoked
row as usable.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Optional

from open_webui.internal.db import Base, get_async_db_context
from open_webui.utils.mcp.app_trust import GrantSnapshot
from pydantic import BaseModel, ConfigDict
from sqlalchemy import BigInteger, Column, Index, Text, select
from sqlalchemy.ext.asyncio import AsyncSession

log = logging.getLogger(__name__)

KIND_TRUST = 'trust'
KIND_ONCE = 'once'


class MCPAppTrustGrant(Base):
    __tablename__ = 'mcp_app_trust_grant'

    id = Column(Text, primary_key=True)
    kind = Column(Text, nullable=False)  # 'trust' (standing, TTL) | 'once' (single call)
    user_id = Column(Text, nullable=False, index=True)
    chat_id = Column(Text, nullable=False, default='')
    instance_id = Column(Text, nullable=False, default='')
    server_id = Column(Text, nullable=False)
    app_tool_name = Column(Text, nullable=False)
    binding = Column(Text, nullable=False, default='')
    tool_name = Column(Text, nullable=False)
    args_fingerprint = Column(Text, nullable=False)
    tool_fingerprint = Column(Text, nullable=False, default='')
    readonly_source = Column(Text, nullable=True)  # server_policy | connection_config
    ttl_seconds = Column(BigInteger, nullable=False, default=0)
    created_at = Column(BigInteger, nullable=False)
    expires_at = Column(BigInteger, nullable=False)
    last_used_at = Column(BigInteger, nullable=True)
    consumed_at = Column(BigInteger, nullable=True)
    revoked_at = Column(BigInteger, nullable=True)

    __table_args__ = (
        Index('idx_mcp_app_trust_scope', 'user_id', 'chat_id', 'instance_id', 'server_id', 'tool_name'),
        Index('idx_mcp_app_trust_expiry', 'expires_at'),
    )


class MCPAppTrustGrantModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    kind: str
    user_id: str
    chat_id: str
    instance_id: str
    server_id: str
    app_tool_name: str
    binding: str = ''
    tool_name: str
    args_fingerprint: str
    tool_fingerprint: str = ''
    readonly_source: Optional[str] = None
    ttl_seconds: int = 0
    created_at: int
    expires_at: int
    last_used_at: Optional[int] = None
    consumed_at: Optional[int] = None
    revoked_at: Optional[int] = None


def to_snapshot(row: MCPAppTrustGrant | MCPAppTrustGrantModel) -> GrantSnapshot:
    return GrantSnapshot(
        id=row.id,
        kind=row.kind,
        user_id=row.user_id,
        chat_id=row.chat_id or '',
        instance_id=row.instance_id or '',
        server_id=row.server_id,
        app_tool_name=row.app_tool_name,
        binding=row.binding or '',
        tool_name=row.tool_name,
        args_fingerprint=row.args_fingerprint,
        tool_fingerprint=row.tool_fingerprint or '',
        expires_at=row.expires_at,
        revoked_at=row.revoked_at,
        consumed_at=getattr(row, 'consumed_at', None),
    )


class MCPAppTrustGrantsTable:
    async def create_grant(
        self,
        *,
        user_id: str,
        chat_id: str,
        instance_id: str,
        server_id: str,
        app_tool_name: str,
        binding: str,
        tool_name: str,
        args_fingerprint: str,
        tool_fingerprint: str,
        ttl_seconds: int,
        readonly_source: str,
        kind: str = KIND_TRUST,
        now: int | None = None,
        db: Optional[AsyncSession] = None,
    ) -> MCPAppTrustGrantModel:
        current = int(time.time()) if now is None else int(now)
        grant_id = str(uuid.uuid4())
        row = MCPAppTrustGrant(
            id=grant_id,
            kind=kind,
            user_id=user_id,
            chat_id=chat_id or '',
            instance_id=instance_id or '',
            server_id=server_id,
            app_tool_name=app_tool_name,
            binding=binding or '',
            tool_name=tool_name,
            args_fingerprint=args_fingerprint,
            tool_fingerprint=tool_fingerprint or '',
            readonly_source=readonly_source,
            ttl_seconds=int(ttl_seconds),
            created_at=current,
            expires_at=current + int(ttl_seconds),
            last_used_at=None,
            consumed_at=None,
            revoked_at=None,
        )
        async with get_async_db_context(db) as session:
            session.add(row)
            await session.commit()
            await session.refresh(row)
            return MCPAppTrustGrantModel.model_validate(row)

    async def list_for_user(
        self,
        user_id: str,
        *,
        include_expired: bool = True,
        db: Optional[AsyncSession] = None,
    ) -> list[MCPAppTrustGrantModel]:
        """All credentials for the user.

        Expired/revoked/consumed rows are intentionally returned too: the pure
        scope matcher uses them to report the precise re-confirmation reason
        (``expired`` / ``revoked`` / ``args_changed`` ...). The active-only
        listing for the Revoke UI is :meth:`list_for_instance`.
        """
        async with get_async_db_context(db) as session:
            stmt = select(MCPAppTrustGrant).filter(MCPAppTrustGrant.user_id == user_id)
            if not include_expired:
                now = int(time.time())
                stmt = stmt.filter(MCPAppTrustGrant.expires_at > now)
            rows = (await session.execute(stmt.order_by(MCPAppTrustGrant.created_at.desc()))).scalars().all()
            return [MCPAppTrustGrantModel.model_validate(row) for row in rows]

    async def list_for_instance(
        self,
        user_id: str,
        chat_id: str,
        instance_id: str,
        *,
        active_only: bool = True,
        db: Optional[AsyncSession] = None,
    ) -> list[MCPAppTrustGrantModel]:
        async with get_async_db_context(db) as session:
            stmt = select(MCPAppTrustGrant).filter(
                MCPAppTrustGrant.user_id == user_id,
                MCPAppTrustGrant.chat_id == (chat_id or ''),
                MCPAppTrustGrant.instance_id == (instance_id or ''),
            )
            if active_only:
                now = int(time.time())
                stmt = stmt.filter(
                    MCPAppTrustGrant.expires_at > now,
                    MCPAppTrustGrant.revoked_at.is_(None),
                    MCPAppTrustGrant.consumed_at.is_(None),
                )
            rows = (await session.execute(stmt.order_by(MCPAppTrustGrant.created_at.desc()))).scalars().all()
            return [MCPAppTrustGrantModel.model_validate(row) for row in rows]

    async def get_by_id(
        self, grant_id: str, user_id: str, *, db: Optional[AsyncSession] = None
    ) -> Optional[MCPAppTrustGrantModel]:
        async with get_async_db_context(db) as session:
            row = await session.get(MCPAppTrustGrant, grant_id)
            if row is None or row.user_id != user_id:
                return None
            return MCPAppTrustGrantModel.model_validate(row)

    async def revoke_by_id(
        self, grant_id: str, user_id: str, *, now: int | None = None, db: Optional[AsyncSession] = None
    ) -> bool:
        current = int(time.time()) if now is None else int(now)
        async with get_async_db_context(db) as session:
            row = await session.get(MCPAppTrustGrant, grant_id)
            if row is None or row.user_id != user_id:
                return False
            if row.revoked_at is None:
                row.revoked_at = current
                await session.commit()
            return True

    async def revoke_instance(
        self,
        user_id: str,
        chat_id: str,
        instance_id: str,
        *,
        now: int | None = None,
        db: Optional[AsyncSession] = None,
    ) -> int:
        """Revoke every standing grant/approval for one App instance."""
        current = int(time.time()) if now is None else int(now)
        async with get_async_db_context(db) as session:
            rows = (
                (
                    await session.execute(
                        select(MCPAppTrustGrant).filter(
                            MCPAppTrustGrant.user_id == user_id,
                            MCPAppTrustGrant.chat_id == (chat_id or ''),
                            MCPAppTrustGrant.instance_id == (instance_id or ''),
                            MCPAppTrustGrant.revoked_at.is_(None),
                        )
                    )
                )
                .scalars()
                .all()
            )
            for row in rows:
                row.revoked_at = current
            await session.commit()
            return len(rows)

    async def mark_used(self, grant_id: str, *, now: int | None = None, db: Optional[AsyncSession] = None) -> None:
        current = int(time.time()) if now is None else int(now)
        try:
            async with get_async_db_context(db) as session:
                row = await session.get(MCPAppTrustGrant, grant_id)
                if row is not None and row.revoked_at is None:
                    row.last_used_at = current
                    if row.kind == KIND_ONCE:
                        row.consumed_at = current
                    await session.commit()
        except Exception:  # usage telemetry must never break a tool call
            log.debug('Failed to mark MCP app trust grant %s used', grant_id, exc_info=True)

    async def purge_expired(self, *, now: int | None = None, db: Optional[AsyncSession] = None) -> int:
        """Delete expired/consumed/revoked rows. Safe to run periodically."""
        current = int(time.time()) if now is None else int(now)
        async with get_async_db_context(db) as session:
            rows = (
                (
                    await session.execute(
                        select(MCPAppTrustGrant).filter(
                            (MCPAppTrustGrant.expires_at <= current)
                            | (MCPAppTrustGrant.consumed_at.is_not(None))
                            | (MCPAppTrustGrant.revoked_at.is_not(None))
                        )
                    )
                )
                .scalars()
                .all()
            )
            for row in rows:
                await session.delete(row)
            await session.commit()
            return len(rows)


MCPAppTrustGrants = MCPAppTrustGrantsTable()

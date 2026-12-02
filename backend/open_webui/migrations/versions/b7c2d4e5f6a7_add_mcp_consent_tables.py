"""Add mcp_tool_consent_grant and mcp_tool_consent_audit tables

Revision ID: b7c2d4e5f6a7
Revises: 5e7a2c9d4b13
Create Date: 2026-12-03 12:00:00.000000

Revocable per-user / per-App / per-Connection read-only MCP tool grants and
their redacted audit events (no parameter values are stored).
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from open_webui.migrations.util import get_existing_tables

revision: str = 'b7c2d4e5f6a7'
down_revision: str | None = '5e7a2c9d4b13'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    existing_tables = set(get_existing_tables())

    if 'mcp_tool_consent_grant' not in existing_tables:
        op.create_table(
            'mcp_tool_consent_grant',
            sa.Column('id', sa.Text(), nullable=False, primary_key=True),
            sa.Column('user_id', sa.Text(), nullable=False),
            sa.Column('app_id', sa.Text(), nullable=False),
            sa.Column('connection_id', sa.Text(), nullable=False),
            sa.Column('mode', sa.Text(), nullable=False, server_default='read_only'),
            sa.Column('version', sa.BigInteger(), nullable=False, server_default='1'),
            sa.Column('status', sa.Text(), nullable=False, server_default='active'),
            sa.Column('source', sa.Text(), nullable=False, server_default='user_prompt'),
            sa.Column('tools', sa.JSON(), nullable=False),
            sa.Column('inventory_fingerprint', sa.Text(), nullable=False, server_default=''),
            sa.Column('created_at', sa.BigInteger(), nullable=False),
            sa.Column('updated_at', sa.BigInteger(), nullable=False),
            sa.Column('revoked_at', sa.BigInteger(), nullable=True),
            sa.Column('revoke_reason', sa.Text(), nullable=True),
        )
        op.create_index(
            'idx_mcp_consent_scope',
            'mcp_tool_consent_grant',
            ['user_id', 'app_id', 'connection_id', 'status'],
        )

    if 'mcp_tool_consent_audit' not in existing_tables:
        op.create_table(
            'mcp_tool_consent_audit',
            sa.Column('id', sa.Text(), nullable=False, primary_key=True),
            sa.Column('ts', sa.BigInteger(), nullable=False),
            sa.Column('event_type', sa.Text(), nullable=False),
            sa.Column('user_id', sa.Text(), nullable=False),
            sa.Column('app_id', sa.Text(), nullable=False),
            sa.Column('connection_id', sa.Text(), nullable=False),
            sa.Column('session_id', sa.Text(), nullable=True),
            sa.Column('tool_name', sa.Text(), nullable=True),
            sa.Column('grant_id', sa.Text(), nullable=True),
            sa.Column('decision', sa.Text(), nullable=False),
            sa.Column('reason', sa.Text(), nullable=False),
            sa.Column('risk_codes', sa.JSON(), nullable=False),
            sa.Column('tool_names', sa.JSON(), nullable=False),
        )
        op.create_index(
            'idx_mcp_consent_audit_user_ts',
            'mcp_tool_consent_audit',
            ['user_id', 'ts'],
        )
        op.create_index(
            'idx_mcp_consent_audit_type',
            'mcp_tool_consent_audit',
            ['event_type'],
        )


def downgrade() -> None:
    existing_tables = set(get_existing_tables())
    if 'mcp_tool_consent_audit' in existing_tables:
        op.drop_index('idx_mcp_consent_audit_type', table_name='mcp_tool_consent_audit')
        op.drop_index('idx_mcp_consent_audit_user_ts', table_name='mcp_tool_consent_audit')
        op.drop_table('mcp_tool_consent_audit')
    if 'mcp_tool_consent_grant' in existing_tables:
        op.drop_index('idx_mcp_consent_scope', table_name='mcp_tool_consent_grant')
        op.drop_table('mcp_tool_consent_grant')

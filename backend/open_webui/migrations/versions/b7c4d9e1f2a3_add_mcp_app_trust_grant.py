"""Add mcp_app_trust_grant table

Revision ID: b7c4d9e1f2a3
Revises: 9f6c2a8d1b43
Create Date: 2026-12-05 10:00:00.000000

Restricted short-lived trust for MCP App polling tools. Each row binds a
standing grant (or a one-time approval) to one user/chat/App-instance/server/
tool and to exact argument/tool-definition fingerprints.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from open_webui.migrations.util import get_existing_tables

revision: str = 'b7c4d9e1f2a3'
down_revision: Union[str, None] = '9f6c2a8d1b43'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    existing_tables = set(get_existing_tables())

    if 'mcp_app_trust_grant' not in existing_tables:
        op.create_table(
            'mcp_app_trust_grant',
            sa.Column('id', sa.Text(), nullable=False, primary_key=True),
            sa.Column('kind', sa.Text(), nullable=False),
            sa.Column('user_id', sa.Text(), nullable=False),
            sa.Column('chat_id', sa.Text(), nullable=False, server_default=''),
            sa.Column('instance_id', sa.Text(), nullable=False, server_default=''),
            sa.Column('server_id', sa.Text(), nullable=False),
            sa.Column('app_tool_name', sa.Text(), nullable=False),
            sa.Column('binding', sa.Text(), nullable=False, server_default=''),
            sa.Column('tool_name', sa.Text(), nullable=False),
            sa.Column('args_fingerprint', sa.Text(), nullable=False),
            sa.Column('tool_fingerprint', sa.Text(), nullable=False, server_default=''),
            sa.Column('readonly_source', sa.Text(), nullable=True),
            sa.Column('ttl_seconds', sa.BigInteger(), nullable=False, server_default='0'),
            sa.Column('created_at', sa.BigInteger(), nullable=False),
            sa.Column('expires_at', sa.BigInteger(), nullable=False),
            sa.Column('last_used_at', sa.BigInteger(), nullable=True),
            sa.Column('consumed_at', sa.BigInteger(), nullable=True),
            sa.Column('revoked_at', sa.BigInteger(), nullable=True),
        )
        op.create_index('idx_mcp_app_trust_user', 'mcp_app_trust_grant', ['user_id'])
        op.create_index(
            'idx_mcp_app_trust_scope',
            'mcp_app_trust_grant',
            ['user_id', 'chat_id', 'instance_id', 'server_id', 'tool_name'],
        )
        op.create_index('idx_mcp_app_trust_expiry', 'mcp_app_trust_grant', ['expires_at'])


def downgrade() -> None:
    existing_tables = set(get_existing_tables())
    if 'mcp_app_trust_grant' in existing_tables:
        op.drop_index('idx_mcp_app_trust_expiry', table_name='mcp_app_trust_grant')
        op.drop_index('idx_mcp_app_trust_scope', table_name='mcp_app_trust_grant')
        op.drop_index('idx_mcp_app_trust_user', table_name='mcp_app_trust_grant')
        op.drop_table('mcp_app_trust_grant')

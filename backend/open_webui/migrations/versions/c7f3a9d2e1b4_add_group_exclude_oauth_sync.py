"""Add group.exclude_oauth_sync flag

Revision ID: c7f3a9d2e1b4
Revises: 5e7a2c9d4b13
Create Date: 2026-12-03 04:20:00.000000

"""

import sqlalchemy as sa
from alembic import op

revision = 'c7f3a9d2e1b4'
down_revision = '5e7a2c9d4b13'
branch_labels = None
depends_on = None


def _has_column(table_name: str, column_name: str) -> bool:
    inspector = sa.inspect(op.get_bind())
    return column_name in {column['name'] for column in inspector.get_columns(table_name)}


def upgrade():
    # The marker defaults to False: every existing group keeps being
    # reconciled by OAuth/LDAP group sync unless an admin opts it out.
    if not _has_column('group', 'exclude_oauth_sync'):
        op.add_column(
            'group',
            sa.Column(
                'exclude_oauth_sync',
                sa.Boolean(),
                nullable=False,
                server_default=sa.sql.expression.false(),
            ),
        )


def downgrade():
    if _has_column('group', 'exclude_oauth_sync'):
        op.drop_column('group', 'exclude_oauth_sync')

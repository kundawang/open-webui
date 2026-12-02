"""Add absolute_expires_at to auth_session for browser session lifetime caps."""

import sqlalchemy as sa
from alembic import op

revision = 'f3a9c7d2e5b1'
down_revision = '8bc7e5a902d1'
branch_labels = None
depends_on = None


def upgrade():
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    if 'auth_session' not in inspector.get_table_names():
        # Fresh databases build the table from the current model metadata
        # (including this column); nothing to backfill.
        return
    columns = {column['name'] for column in inspector.get_columns('auth_session')}
    if 'absolute_expires_at' not in columns:
        op.add_column('auth_session', sa.Column('absolute_expires_at', sa.BigInteger(), nullable=True))


def downgrade():
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    if 'auth_session' not in inspector.get_table_names():
        return
    columns = {column['name'] for column in inspector.get_columns('auth_session')}
    if 'absolute_expires_at' in columns:
        op.drop_column('auth_session', 'absolute_expires_at')

"""Add model-mention toggle and inbound event table to channel webhook

Revision ID: c7a1f9d2e4b3
Revises: 5e7a2c9d4b13
"""

import sqlalchemy as sa
from alembic import op

revision = 'c7a1f9d2e4b3'
down_revision = '5e7a2c9d4b13'
branch_labels = None
depends_on = None


def upgrade():
    conn = op.get_bind()
    inspector = sa.inspect(conn)

    webhook_columns = [col['name'] for col in inspector.get_columns('channel_webhook')]
    if 'enable_model_mentions' not in webhook_columns:
        op.add_column(
            'channel_webhook',
            sa.Column(
                'enable_model_mentions',
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            ),
        )

    existing_tables = inspector.get_table_names()
    if 'channel_webhook_event' not in existing_tables:
        op.create_table(
            'channel_webhook_event',
            sa.Column('event_key', sa.Text(), nullable=False),
            sa.Column('webhook_id', sa.Text(), nullable=False),
            sa.Column('channel_id', sa.Text(), nullable=False),
            sa.Column('message_id', sa.Text(), nullable=True),
            sa.Column('created_at', sa.BigInteger(), nullable=False),
            sa.PrimaryKeyConstraint('event_key'),
            sa.UniqueConstraint('event_key'),
        )


def downgrade():
    op.drop_table('channel_webhook_event')
    op.drop_column('channel_webhook', 'enable_model_mentions')

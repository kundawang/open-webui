"""Add knowledge_file_job table

Persistent, recoverable queue for knowledge-base file parsing/ingestion:
durable jobs with attempts, leases (owner + token + expiry), backoff retries
and terminal states. The worker claims due rows with compare-and-set updates
and reclaims expired leases after restart.

Revision ID: c7f2a91d4e68
Revises: 55f1302ac17c
Create Date: 2026-12-05 03:00:00.000000

"""

import sqlalchemy as sa
from alembic import op

revision = 'c7f2a91d4e68'
down_revision = '55f1302ac17c'
branch_labels = None
depends_on = None


def upgrade():
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    existing_tables = set(inspector.get_table_names())

    if 'knowledge_file_job' not in existing_tables:
        op.create_table(
            'knowledge_file_job',
            sa.Column('id', sa.Text(), nullable=False, primary_key=True, unique=True),
            sa.Column('knowledge_id', sa.Text(), nullable=False),
            sa.Column('file_id', sa.Text(), nullable=False),
            sa.Column('user_id', sa.Text(), nullable=False),
            sa.Column('directory_id', sa.Text(), nullable=True),
            sa.Column('status', sa.Text(), nullable=False, server_default='pending'),
            sa.Column('attempts', sa.Integer(), nullable=False, server_default='0'),
            sa.Column('max_attempts', sa.Integer(), nullable=False, server_default='3'),
            sa.Column('lease_owner', sa.Text(), nullable=True),
            sa.Column('lease_token', sa.Text(), nullable=True),
            sa.Column('lease_expires_at', sa.BigInteger(), nullable=True),
            sa.Column('next_run_at', sa.BigInteger(), nullable=True),
            sa.Column('stage', sa.Text(), nullable=True),
            sa.Column('last_error', sa.Text(), nullable=True),
            sa.Column('last_error_at', sa.BigInteger(), nullable=True),
            sa.Column('created_at', sa.BigInteger(), nullable=False),
            sa.Column('updated_at', sa.BigInteger(), nullable=False),
            sa.Column('completed_at', sa.BigInteger(), nullable=True),
            sa.UniqueConstraint('knowledge_id', 'file_id', name='uq_knowledge_file_job_knowledge_file'),
        )
        op.create_index('ix_knowledge_file_job_knowledge_id', 'knowledge_file_job', ['knowledge_id'])
        op.create_index('ix_knowledge_file_job_file_id', 'knowledge_file_job', ['file_id'])
        op.create_index('ix_knowledge_file_job_status', 'knowledge_file_job', ['status'])
        op.create_index(
            'ix_knowledge_file_job_dispatch', 'knowledge_file_job', ['status', 'next_run_at']
        )
        op.create_index(
            'ix_knowledge_file_job_lease', 'knowledge_file_job', ['status', 'lease_expires_at']
        )
        op.create_index(
            'ix_knowledge_file_job_knowledge_status',
            'knowledge_file_job',
            ['knowledge_id', 'status'],
        )


def downgrade():
    op.drop_index('ix_knowledge_file_job_knowledge_status', table_name='knowledge_file_job')
    op.drop_index('ix_knowledge_file_job_lease', table_name='knowledge_file_job')
    op.drop_index('ix_knowledge_file_job_dispatch', table_name='knowledge_file_job')
    op.drop_index('ix_knowledge_file_job_status', table_name='knowledge_file_job')
    op.drop_index('ix_knowledge_file_job_file_id', table_name='knowledge_file_job')
    op.drop_index('ix_knowledge_file_job_knowledge_id', table_name='knowledge_file_job')
    op.drop_table('knowledge_file_job')

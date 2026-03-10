"""Initial schema

Revision ID: 001
Revises:
Create Date: 2025-01-01 00:00:00.000000
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '001'
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'users',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('email', sa.String(255), nullable=False),
        sa.Column('api_key', sa.String(64), nullable=False),
        sa.Column('rate_limit', sa.Integer(), default=60),
        sa.Column('created_at', sa.DateTime(), server_default=sa.text('NOW()')),
        sa.Column('is_active', sa.Boolean(), default=True),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('email'),
        sa.UniqueConstraint('api_key'),
    )

    op.create_table(
        'images',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), sa.ForeignKey('users.id'), nullable=True),
        sa.Column('filename', sa.String(512), nullable=False),
        sa.Column('storage_path', sa.String(1024), nullable=False),
        sa.Column('thumb_path', sa.String(1024), nullable=True),
        sa.Column('width', sa.Integer(), nullable=True),
        sa.Column('height', sa.Integer(), nullable=True),
        sa.Column('file_size', sa.BigInteger(), nullable=True),
        sa.Column('mime_type', sa.String(64), nullable=True),
        sa.Column('face_count', sa.Integer(), default=0),
        sa.Column('status', sa.String(32), default='pending'),
        sa.Column('created_at', sa.DateTime(), server_default=sa.text('NOW()')),
        sa.Column('indexed_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('idx_images_status', 'images', ['status'])
    op.create_index('idx_images_user', 'images', ['user_id'])

    op.create_table(
        'embeddings',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('image_id', sa.Integer(), sa.ForeignKey('images.id', ondelete='CASCADE'), nullable=False),
        sa.Column('model_type', sa.String(32), nullable=False),
        sa.Column('vector', sa.LargeBinary(), nullable=False),
        sa.Column('dimension', sa.Integer(), nullable=False),
        sa.Column('faiss_idx', sa.Integer(), nullable=True),
        sa.Column('created_at', sa.DateTime(), server_default=sa.text('NOW()')),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('image_id', 'model_type'),
    )
    op.create_index('idx_embeddings_image_model', 'embeddings', ['image_id', 'model_type'])

    op.create_table(
        'faces',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('image_id', sa.Integer(), sa.ForeignKey('images.id', ondelete='CASCADE'), nullable=False),
        sa.Column('face_index', sa.Integer(), nullable=False),
        sa.Column('bbox', postgresql.JSONB(), nullable=False),
        sa.Column('landmarks', postgresql.JSONB(), nullable=True),
        sa.Column('embedding', sa.LargeBinary(), nullable=False),
        sa.Column('det_score', sa.Float(), nullable=True),
        sa.Column('age', sa.Integer(), nullable=True),
        sa.Column('gender', sa.String(1), nullable=True),
        sa.Column('faiss_idx', sa.Integer(), nullable=True),
        sa.Column('created_at', sa.DateTime(), server_default=sa.text('NOW()')),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('idx_faces_image', 'faces', ['image_id'])

    op.create_table(
        'search_history',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), sa.ForeignKey('users.id'), nullable=True),
        sa.Column('query_image_id', sa.Integer(), sa.ForeignKey('images.id'), nullable=True),
        sa.Column('models_used', postgresql.ARRAY(sa.String(128)), nullable=True),
        sa.Column('top_k', sa.Integer(), nullable=True),
        sa.Column('threshold', sa.Float(), nullable=True),
        sa.Column('result_count', sa.Integer(), nullable=True),
        sa.Column('processing_ms', sa.Integer(), nullable=True),
        sa.Column('created_at', sa.DateTime(), server_default=sa.text('NOW()')),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('idx_search_user_date', 'search_history', ['user_id', 'created_at'])


def downgrade() -> None:
    op.drop_table('search_history')
    op.drop_table('faces')
    op.drop_table('embeddings')
    op.drop_table('images')
    op.drop_table('users')

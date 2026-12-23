"""time zones on the video times, NOT NULL where the models say so

videos.created_at and processed_at had no time zone, so the API returned local
times of the database server without saying which. Existing values are read as
that server's local time. The frame counts and created_at were nullable in the
tables but not in the models.

Revision ID: 004
Revises: 003
Create Date: 2026-12-23 00:00:00
"""
from alembic import op
import sqlalchemy as sa


revision = "004"
down_revision = "003"
branch_labels = None
depends_on = None

COUNTS = ("n_vehicles", "n_pedestrians")


def upgrade() -> None:
    op.execute("UPDATE videos SET created_at = now() WHERE created_at IS NULL")
    op.alter_column("videos", "created_at", existing_type=sa.DateTime(), type_=sa.DateTime(timezone=True),
                    existing_server_default=sa.text("now()"), nullable=False)
    op.alter_column("videos", "processed_at", existing_type=sa.DateTime(), type_=sa.DateTime(timezone=True))
    for column in COUNTS:
        op.execute(f"UPDATE frame_results SET {column} = 0 WHERE {column} IS NULL")
        op.alter_column("frame_results", column, existing_type=sa.Integer(),
                        existing_server_default="0", nullable=False)


def downgrade() -> None:
    for column in COUNTS:
        op.alter_column("frame_results", column, existing_type=sa.Integer(),
                        existing_server_default="0", nullable=True)
    op.alter_column("videos", "processed_at", existing_type=sa.DateTime(timezone=True), type_=sa.DateTime())
    op.alter_column("videos", "created_at", existing_type=sa.DateTime(timezone=True), type_=sa.DateTime(),
                    existing_server_default=sa.text("now()"), nullable=True)

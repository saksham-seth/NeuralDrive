"""drop scene_type / lane_status and the LANE_DRIFT event type

Both columns held hand-written heuristics that were removed from the
pipeline: a scene label from segmentation pixel fractions (it labelled
highways "URBAN"), and a "lane" status computed from the centroid of the
road mask, which never looked at lane markings.

Revision ID: 002
Revises: 001
Create Date: 2026-12-21 00:00:00
"""
from alembic import op
import sqlalchemy as sa


revision = "002"
down_revision = "001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DELETE FROM events WHERE event_type = 'LANE_DRIFT'")

    # batch mode: plain ALTERs on Postgres, table rebuild on SQLite
    with op.batch_alter_table("frame_results") as batch:
        batch.drop_column("scene_type")
        batch.drop_column("lane_status")

    # Postgres cannot drop a label from an enum type, so rebuild the type.
    if op.get_bind().dialect.name == "postgresql":
        op.execute("ALTER TYPE eventtype RENAME TO eventtype_old")
        op.execute("CREATE TYPE eventtype AS ENUM "
                   "('HIGH_RISK', 'CLOSE_FOLLOWING', 'PEDESTRIAN_ALERT')")
        op.execute("ALTER TABLE events ALTER COLUMN event_type TYPE eventtype "
                   "USING event_type::text::eventtype")
        op.execute("DROP TYPE eventtype_old")


def downgrade() -> None:
    # Restores the schema only; deleted LANE_DRIFT events and the dropped
    # column values are not recoverable.
    if op.get_bind().dialect.name == "postgresql":
        op.execute("ALTER TYPE eventtype ADD VALUE IF NOT EXISTS 'LANE_DRIFT'")

    with op.batch_alter_table("frame_results") as batch:
        batch.add_column(sa.Column("scene_type", sa.String(50), nullable=True))
        batch.add_column(sa.Column("lane_status", sa.String(50), nullable=True))

"""replace the risk score with the forward-collision warning

frame_results.risk_score held a hand-tuned score (object counts and a
distance ramp, never validated) that the pipeline no longer computes. It is
replaced by the forward-collision warning level and the TTC of the object it
is about (inference/fcw.py). HIGH_RISK events, derived from that score, are
deleted, and the event type becomes FCW_WARNING.

Revision ID: 003
Revises: 002
Create Date: 2026-12-21 00:00:00
"""
from alembic import op
import sqlalchemy as sa


revision = "003"
down_revision = "002"
branch_labels = None
depends_on = None


def _rebuild_event_type(labels):
    # Postgres cannot drop a label from an enum type, so rebuild the type.
    if op.get_bind().dialect.name == "postgresql":
        op.execute("ALTER TYPE eventtype RENAME TO eventtype_old")
        op.execute("CREATE TYPE eventtype AS ENUM (" + ", ".join(f"'{l}'" for l in labels) + ")")
        op.execute("ALTER TABLE events ALTER COLUMN event_type TYPE eventtype "
                   "USING event_type::text::eventtype")
        op.execute("DROP TYPE eventtype_old")


def upgrade() -> None:
    op.execute("DELETE FROM events WHERE event_type = 'HIGH_RISK'")
    _rebuild_event_type(('FCW_WARNING', 'CLOSE_FOLLOWING', 'PEDESTRIAN_ALERT'))

    # batch mode: plain ALTERs on Postgres, table rebuild on SQLite
    with op.batch_alter_table("frame_results") as batch:
        batch.add_column(sa.Column("fcw_level", sa.String(8), nullable=False, server_default="clear"))
        batch.add_column(sa.Column("lead_ttc_s", sa.Float(), nullable=True))
        batch.drop_column("risk_score")


def downgrade() -> None:
    # Restores the schema only: the old risk scores and HIGH_RISK events are
    # not recoverable, and FCW_WARNING events are deleted.
    op.execute("DELETE FROM events WHERE event_type = 'FCW_WARNING'")
    _rebuild_event_type(('HIGH_RISK', 'CLOSE_FOLLOWING', 'PEDESTRIAN_ALERT'))
    with op.batch_alter_table("frame_results") as batch:
        batch.add_column(sa.Column("risk_score", sa.Float(), nullable=False, server_default="0"))
        batch.drop_column("lead_ttc_s")
        batch.drop_column("fcw_level")

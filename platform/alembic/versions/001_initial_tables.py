"""initial tables

Revision ID: 001
Revises:
Create Date: 2025-01-01 00:00:00
"""
from alembic import op
import sqlalchemy as sa


revision = "001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── videos ───────────────────────────────────────────────────────────────
    op.create_table(
        "videos",
        sa.Column("id",            sa.Integer(),    nullable=False),
        sa.Column("filename",      sa.String(255),  nullable=False),
        sa.Column("original_name", sa.String(255),  nullable=True),
        sa.Column("file_path",     sa.String(512),  nullable=False),
        sa.Column("duration_s",    sa.Float(),      nullable=True),
        sa.Column("fps",           sa.Float(),      nullable=True),
        sa.Column("width",         sa.Integer(),    nullable=True),
        sa.Column("height",        sa.Integer(),    nullable=True),
        sa.Column("status",        sa.Enum("pending", "processing", "complete", "failed",
                                           name="videostatus"), nullable=False, server_default="pending"),
        sa.Column("error_msg",     sa.String(1024), nullable=True),
        sa.Column("created_at",    sa.DateTime(),   server_default=sa.text("now()")),
        sa.Column("processed_at",  sa.DateTime(),   nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_videos"),
    )

    # ── frame_results ─────────────────────────────────────────────────────────
    op.create_table(
        "frame_results",
        sa.Column("id",            sa.Integer(), nullable=False),
        sa.Column("video_id",      sa.Integer(), nullable=False),
        sa.Column("frame_idx",     sa.Integer(), nullable=False),
        sa.Column("timestamp_s",   sa.Float(),   nullable=False),
        sa.Column("risk_score",    sa.Float(),   nullable=False),
        sa.Column("scene_type",    sa.String(50), nullable=True),
        sa.Column("lane_status",   sa.String(50), nullable=True),
        sa.Column("n_vehicles",    sa.Integer(), server_default="0"),
        sa.Column("n_pedestrians", sa.Integer(), server_default="0"),
        sa.PrimaryKeyConstraint("id", name="pk_frame_results"),
        sa.ForeignKeyConstraint(["video_id"], ["videos.id"],
                                name="fk_frame_results_video_id_videos",
                                ondelete="CASCADE"),
    )
    op.create_index("ix_frame_results_video_id", "frame_results", ["video_id"])

    # ── detections ────────────────────────────────────────────────────────────
    op.create_table(
        "detections",
        sa.Column("id",          sa.Integer(), nullable=False),
        sa.Column("frame_id",    sa.Integer(), nullable=False),
        sa.Column("class_name",  sa.String(50), nullable=False),
        sa.Column("confidence",  sa.Float(),   nullable=False),
        sa.Column("distance_m",  sa.Float(),   nullable=True),
        sa.Column("track_id",    sa.Integer(), nullable=True),
        sa.Column("world_x",     sa.Float(),   nullable=True),
        sa.Column("world_z",     sa.Float(),   nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_detections"),
        sa.ForeignKeyConstraint(["frame_id"], ["frame_results.id"],
                                name="fk_detections_frame_id_frame_results",
                                ondelete="CASCADE"),
    )
    op.create_index("ix_detections_frame_id", "detections", ["frame_id"])

    # ── events ────────────────────────────────────────────────────────────────
    op.create_table(
        "events",
        sa.Column("id",          sa.Integer(), nullable=False),
        sa.Column("video_id",    sa.Integer(), nullable=False),
        sa.Column("event_type",  sa.Enum("HIGH_RISK", "CLOSE_FOLLOWING",
                                         "PEDESTRIAN_ALERT", "LANE_DRIFT",
                                         name="eventtype"), nullable=False),
        sa.Column("severity",    sa.Enum("low", "medium", "high",
                                         name="eventseverity"), nullable=False),
        sa.Column("start_s",     sa.Float(), nullable=False),
        sa.Column("end_s",       sa.Float(), nullable=False),
        sa.Column("peak_value",  sa.Float(), nullable=True),
        sa.Column("details",     sa.JSON(),  nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_events"),
        sa.ForeignKeyConstraint(["video_id"], ["videos.id"],
                                name="fk_events_video_id_videos",
                                ondelete="CASCADE"),
    )
    op.create_index("ix_events_video_id",   "events", ["video_id"])
    op.create_index("ix_events_event_type", "events", ["event_type"])


def downgrade() -> None:
    op.drop_table("events")
    op.drop_table("detections")
    op.drop_table("frame_results")
    op.drop_table("videos")
    op.execute("DROP TYPE IF EXISTS videostatus")
    op.execute("DROP TYPE IF EXISTS eventtype")
    op.execute("DROP TYPE IF EXISTS eventseverity")
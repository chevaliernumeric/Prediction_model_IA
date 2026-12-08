"""Reference closing price source, other closing prices, task runs.

- bets.closing_source: where bets.closing_price comes from. From this version,
  bets.closing_price is the football-data closing average with the margin
  removed (both strategies), filled when football-data publishes it.
- bet_closings: same bookmaker / Betfair Exchange / live closing prices, for
  information.
- job_runs: one row per scheduled task run (or missed planned run).

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-07
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("bets") as batch:
        batch.add_column(sa.Column("closing_source", sa.String(length=50), nullable=True))
    op.create_table(
        "bet_closings",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("bet_id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("price", sa.Float(), nullable=False),
        sa.Column("source", sa.String(length=50), nullable=False),
        sa.Column("captured_at", sa.DateTime(), nullable=True),
        sa.Column("recorded_at", sa.DateTime(), nullable=False),
        sa.CheckConstraint(
            "kind IN ('same_bookmaker', 'exchange', 'live')", name="ck_bet_closings_kind"
        ),
        sa.CheckConstraint("price > 1", name="ck_bet_closings_price"),
        sa.ForeignKeyConstraint(["bet_id"], ["bets.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("bet_id", "kind", name="uq_bet_closings"),
    )
    op.create_index("ix_bet_closings_bet_id", "bet_closings", ["bet_id"])
    op.create_table(
        "job_runs",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("job", sa.String(length=20), nullable=False),
        sa.Column("key", sa.String(length=60), nullable=False),
        sa.Column("scheduled_for", sa.DateTime(), nullable=True),
        sa.Column("started_at", sa.DateTime(), nullable=True),
        sa.Column("finished_at", sa.DateTime(), nullable=True),
        sa.Column("status", sa.String(length=10), nullable=False),
        sa.Column("detail", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "status IN ('running', 'ok', 'failed', 'missed')", name="ck_job_runs_status"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_job_runs_job_started", "job_runs", ["job", "started_at"])
    op.create_index("ix_job_runs_key", "job_runs", ["key"])


def downgrade() -> None:
    op.drop_index("ix_job_runs_key", table_name="job_runs")
    op.drop_index("ix_job_runs_job_started", table_name="job_runs")
    op.drop_table("job_runs")
    op.drop_index("ix_bet_closings_bet_id", table_name="bet_closings")
    op.drop_table("bet_closings")
    with op.batch_alter_table("bets") as batch:
        batch.drop_column("closing_source")

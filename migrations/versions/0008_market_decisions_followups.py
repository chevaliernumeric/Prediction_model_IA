"""Weekly market decisions, gap follow-up snapshots, research strategy.

- market_decisions: weekly decision of the alert gate per strategy x market
  (n, mean reference CLV, bootstrap CI, state observation/active/abandoned).
- gap_followups: price and Pinnacle fair probability + 5 / + 15 min after a
  gap paper bet (does the gap persist?).
- bets.strategy: new value gap_research (pinnacle_gap rules in the research
  leagues, own bankroll).

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-07
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NEW = "strategy IN ('model', 'pinnacle_gap', 'gap_research')"
OLD = "strategy IN ('model', 'pinnacle_gap')"


def upgrade() -> None:
    with op.batch_alter_table("bets") as batch:
        batch.drop_constraint("ck_bets_strategy", type_="check")
        batch.create_check_constraint("ck_bets_strategy", NEW)
    op.create_table(
        "market_decisions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("strategy", sa.String(length=20), nullable=False),
        sa.Column("market", sa.String(length=10), nullable=False),
        sa.Column("week", sa.String(length=8), nullable=False),
        sa.Column("decided_at", sa.DateTime(), nullable=False),
        sa.Column("n_bets", sa.Integer(), nullable=False),
        sa.Column("mean_clv", sa.Float(), nullable=True),
        sa.Column("ci_low", sa.Float(), nullable=True),
        sa.Column("ci_high", sa.Float(), nullable=True),
        sa.Column("state", sa.String(length=12), nullable=False),
        sa.CheckConstraint(
            "state IN ('observation', 'active', 'abandoned')", name="ck_market_decisions_state"
        ),
        sa.CheckConstraint(NEW, name="ck_market_decisions_strategy"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("strategy", "market", "week", name="uq_market_decisions"),
    )
    op.create_table(
        "gap_followups",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("bet_id", sa.Integer(), nullable=False),
        sa.Column("delay_minutes", sa.Integer(), nullable=False),
        sa.Column("planned_at", sa.DateTime(), nullable=False),
        sa.Column("captured_at", sa.DateTime(), nullable=True),
        sa.Column("price", sa.Float(), nullable=True),
        sa.Column("fair_p", sa.Float(), nullable=True),
        sa.Column("value", sa.Float(), nullable=True),
        sa.Column("status", sa.String(length=10), nullable=False),
        sa.Column("detail", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "status IN ('measured', 'missing', 'skipped')", name="ck_gap_followups_status"
        ),
        sa.ForeignKeyConstraint(["bet_id"], ["bets.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("bet_id", "delay_minutes", name="uq_gap_followups"),
    )
    op.create_index("ix_gap_followups_bet_id", "gap_followups", ["bet_id"])


def downgrade() -> None:
    op.drop_index("ix_gap_followups_bet_id", table_name="gap_followups")
    op.drop_table("gap_followups")
    op.drop_table("market_decisions")
    with op.batch_alter_table("bets") as batch:
        batch.drop_constraint("ck_bets_strategy", type_="check")
        batch.create_check_constraint("ck_bets_strategy", OLD)

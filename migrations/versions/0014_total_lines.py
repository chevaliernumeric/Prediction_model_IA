"""total_lines: totals lines other than 2,5 (The Odds API), read only by the
Pinnacle-anchored forecasts; score_forecasts.model_version widened to 100
("goals_ht-0.1/dixon_coles-0.2+pinnacle-0.1+ou_marche" has 51 characters).

Revision ID: 0014
Revises: 0013
Create Date: 2026-12-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0014"
down_revision: str | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "total_lines",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("match_id", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(length=50), nullable=False),
        sa.Column("bookmaker", sa.String(length=50), nullable=False),
        sa.Column("line", sa.Float(), nullable=False),
        sa.Column("over", sa.Float(), nullable=False),
        sa.Column("under", sa.Float(), nullable=False),
        sa.Column("captured_at", sa.DateTime(), nullable=False),
        sa.CheckConstraint("line > 0", name="ck_total_lines_line"),
        sa.CheckConstraint('"over" > 1 AND under > 1', name="ck_total_lines_prices"),
        sa.ForeignKeyConstraint(["match_id"], ["matches.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "match_id", "source", "bookmaker", "line", "captured_at", name="uq_total_lines_snapshot"
        ),
    )
    with op.batch_alter_table("score_forecasts") as batch:
        batch.alter_column("model_version", existing_type=sa.String(50), type_=sa.String(100),
                           existing_nullable=False)  # fmt: skip


def downgrade() -> None:
    # Fails on PostgreSQL while versions longer than 50 characters are stored.
    with op.batch_alter_table("score_forecasts") as batch:
        batch.alter_column("model_version", existing_type=sa.String(100), type_=sa.String(50),
                           existing_nullable=False)  # fmt: skip
    op.drop_table("total_lines")

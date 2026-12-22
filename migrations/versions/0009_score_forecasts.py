"""Information-only forecasts: full score matrix of goals (later corners).

- score_forecasts: one row per match, kind, model version and computation
  time; matrix = JSON P(home = i, away = j). Never used for paper bets.

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-09
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "score_forecasts",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("match_id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=10), nullable=False),
        sa.Column("model_version", sa.String(length=50), nullable=False),
        sa.Column("computed_at", sa.DateTime(), nullable=False),
        sa.Column("lambda_home", sa.Float(), nullable=False),
        sa.Column("lambda_away", sa.Float(), nullable=False),
        sa.Column("rho", sa.Float(), nullable=True),
        sa.Column("matrix", sa.Text(), nullable=False),
        sa.CheckConstraint("kind IN ('goals', 'corners')", name="ck_score_forecasts_kind"),
        sa.CheckConstraint("lambda_home > 0 AND lambda_away > 0", name="ck_score_forecasts_lambda"),
        sa.ForeignKeyConstraint(["match_id"], ["matches.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "match_id", "kind", "model_version", "computed_at", name="uq_score_forecasts_run"
        ),
    )
    op.create_index("ix_score_forecasts_match_id", "score_forecasts", ["match_id"])
    op.create_index("ix_score_forecasts_computed", "score_forecasts", ["computed_at"])


def downgrade() -> None:
    op.drop_index("ix_score_forecasts_computed", table_name="score_forecasts")
    op.drop_index("ix_score_forecasts_match_id", table_name="score_forecasts")
    op.drop_table("score_forecasts")

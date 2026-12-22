"""match_stats: half-time score (football-data HTHG / HTAG);
score_forecasts.kind: new value goals_ht (first-half goals).

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = ["ht_goals_home", "ht_goals_away"]
NEW = "kind IN ('goals', 'corners', 'yellows', 'reds', 'goals_ht')"
OLD = "kind IN ('goals', 'corners', 'yellows', 'reds')"


def upgrade() -> None:
    for name in COLUMNS:
        op.add_column("match_stats", sa.Column(name, sa.Integer(), nullable=True))
    with op.batch_alter_table("score_forecasts") as batch:
        batch.drop_constraint("ck_score_forecasts_kind", type_="check")
        batch.create_check_constraint("ck_score_forecasts_kind", NEW)


def downgrade() -> None:
    with op.batch_alter_table("score_forecasts") as batch:
        batch.drop_constraint("ck_score_forecasts_kind", type_="check")
        batch.create_check_constraint("ck_score_forecasts_kind", OLD)
    with op.batch_alter_table("match_stats") as batch:
        for name in reversed(COLUMNS):
            batch.drop_column(name)

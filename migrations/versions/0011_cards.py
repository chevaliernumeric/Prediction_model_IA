"""match_stats: yellow and red cards (football-data HY / AY / HR / AR);
score_forecasts.kind: new values yellows and reds.

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-13
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = ["yellow_home", "yellow_away", "red_home", "red_away"]
NEW = "kind IN ('goals', 'corners', 'yellows', 'reds')"
OLD = "kind IN ('goals', 'corners')"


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

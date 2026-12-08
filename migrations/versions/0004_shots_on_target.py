"""match_stats: shots on target (football-data HST / AST).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-04
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = ["shots_on_target_home", "shots_on_target_away"]


def upgrade() -> None:
    for name in COLUMNS:
        op.add_column("match_stats", sa.Column(name, sa.Integer(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("match_stats") as batch:
        for name in reversed(COLUMNS):
            batch.drop_column(name)

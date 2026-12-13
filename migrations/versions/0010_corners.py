"""match_stats: corners (football-data HC / AC).

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-09
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = ["corners_home", "corners_away"]


def upgrade() -> None:
    for name in COLUMNS:
        op.add_column("match_stats", sa.Column(name, sa.Integer(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("match_stats") as batch:
        for name in reversed(COLUMNS):
            batch.drop_column(name)

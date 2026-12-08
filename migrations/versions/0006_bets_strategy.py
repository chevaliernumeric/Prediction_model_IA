"""bets.strategy: model or pinnacle_gap; uniqueness per strategy.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-05
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("bets") as batch:
        batch.add_column(
            sa.Column("strategy", sa.String(length=20), server_default="model", nullable=False)
        )
        batch.drop_constraint("uq_bets_selection", type_="unique")
        batch.create_unique_constraint(
            "uq_bets_selection", ["match_id", "market", "selection", "strategy"]
        )
        batch.create_check_constraint("ck_bets_strategy", "strategy IN ('model', 'pinnacle_gap')")


def downgrade() -> None:
    with op.batch_alter_table("bets") as batch:
        batch.drop_constraint("ck_bets_strategy", type_="check")
        batch.drop_constraint("uq_bets_selection", type_="unique")
        batch.create_unique_constraint("uq_bets_selection", ["match_id", "market", "selection"])
        batch.drop_column("strategy")

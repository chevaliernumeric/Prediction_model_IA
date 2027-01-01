"""combos: fictitious high-odds combos (study only), kept out of bets.

Revision ID: 0015
Revises: 0014
Create Date: 2027-01-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0015"
down_revision: str | None = "0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "combos",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("computed_at", sa.DateTime(), nullable=False),
        sa.Column("probability", sa.Float(), nullable=False),
        sa.Column("odds", sa.Float(), nullable=False),
        sa.Column("legs", sa.Text(), nullable=False),
        sa.CheckConstraint("kind IN ('draws', 'favourites')", name="ck_combos_kind"),
        sa.CheckConstraint("probability > 0 AND probability < 1", name="ck_combos_probability"),
        sa.CheckConstraint("odds > 1", name="ck_combos_odds"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("day", "kind", name="uq_combos_day_kind"),
    )


def downgrade() -> None:
    op.drop_table("combos")

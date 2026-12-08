"""Bets: bookmaker, odds source and capture time, model probability, staking method.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-04
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = [
    ("bookmaker", sa.String(length=50)),
    ("odds_source", sa.String(length=50)),
    ("odds_captured_at", sa.DateTime()),
    ("p_model", sa.Float()),
    ("p_source", sa.String(length=10)),
    ("staking_method", sa.String(length=10)),
]


def upgrade() -> None:
    for name, type_ in COLUMNS:
        op.add_column("bets", sa.Column(name, type_, nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("bets") as batch:
        for name, _ in reversed(COLUMNS):
            batch.drop_column(name)

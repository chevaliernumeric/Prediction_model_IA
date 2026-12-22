"""matches.meeting: repeated meetings of the same pair in one season (Scottish
split, Belgian and Greek play-offs); uq_matches_fixture includes it.

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD = ["league", "season", "home_team_id", "away_team_id"]


def upgrade() -> None:
    op.add_column("matches", sa.Column("meeting", sa.Integer(), nullable=False, server_default="1"))
    with op.batch_alter_table("matches") as batch:
        batch.drop_constraint("uq_matches_fixture", type_="unique")
        batch.create_unique_constraint("uq_matches_fixture", [*OLD, "meeting"])


def downgrade() -> None:
    # Fails while repeated meetings exist (meeting > 1): delete them first.
    with op.batch_alter_table("matches") as batch:
        batch.drop_constraint("uq_matches_fixture", type_="unique")
        batch.create_unique_constraint("uq_matches_fixture", OLD)
        batch.drop_column("meeting")

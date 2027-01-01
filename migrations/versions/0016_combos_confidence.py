"""combos.kind: new value confidence (small "Confiance" ticket).

Revision ID: 0016
Revises: 0015
Create Date: 2027-01-01
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0016"
down_revision: str | None = "0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NEW = "kind IN ('draws', 'favourites', 'confidence')"
OLD = "kind IN ('draws', 'favourites')"


def _replace(condition: str) -> None:
    with op.batch_alter_table("combos") as batch:
        batch.drop_constraint("ck_combos_kind", type_="check")
        batch.create_check_constraint("ck_combos_kind", condition)


def upgrade() -> None:
    _replace(NEW)


def downgrade() -> None:
    op.execute("DELETE FROM combos WHERE kind = 'confidence'")
    _replace(OLD)

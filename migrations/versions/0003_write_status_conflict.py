"""The `conflict` write state (spec 0009): one CHECK swap.

`ck_claim_decision_write_status` allows `pending`, `written`, `stale` and the
new `conflict`. The column is text with a named CHECK (spec 0002), so adding a
value is a drop and an add of that constraint under the same name, never an
`ALTER TYPE`. The value lists below must match `WriteStatus`; a test compares
them, and the catalog, so the enum and the database cannot drift.

The downgrade refuses while any decision is in `conflict`, because the old
CHECK could not hold that row.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-10 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLE = "claim_decision"
CONSTRAINT = "ck_claim_decision_write_status"
OLD_VALUES = ("pending", "written", "stale")
NEW_VALUES = ("pending", "written", "stale", "conflict")


def _condition(values: Sequence[str]) -> str:
    return "write_status IN (" + ", ".join(f"'{value}'" for value in values) + ")"


def upgrade() -> None:
    """Allow `conflict`."""
    op.drop_constraint(op.f(CONSTRAINT), TABLE, type_="check")
    op.create_check_constraint(op.f(CONSTRAINT), TABLE, _condition(NEW_VALUES))


def downgrade() -> None:
    """Restore the old set, unless a decision is in `conflict`."""
    held = (
        op.get_bind()
        .execute(sa.text("SELECT count(*) FROM claim_decision WHERE write_status = 'conflict'"))
        .scalar_one()
    )
    if held:
        raise RuntimeError(
            "refusing to downgrade: decisions are in write_status 'conflict'; resolve them first"
        )
    op.drop_constraint(op.f(CONSTRAINT), TABLE, type_="check")
    op.create_check_constraint(op.f(CONSTRAINT), TABLE, _condition(OLD_VALUES))

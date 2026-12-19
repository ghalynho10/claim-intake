"""The `unproven_reason` column on `extracted_field` (spec 0011).

Additive only: one nullable text column and two named CHECKs.
`ck_extracted_field_unproven_reason` limits the column to the seven
`UnprovenReason` words (a null passes an `IN` check), and
`ck_extracted_field_unproven_only_absent` allows a reason only on an `absent`
row. The value list below must match `UnprovenReason`; a test compares them,
and the catalog, so the enum and the database cannot drift.

The downgrade drops the column and both CHECKs, so it loses every stored
reason; the rows themselves stay `absent`.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-19 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLE = "extracted_field"
COLUMN = "unproven_reason"
REASON_CHECK = "ck_extracted_field_unproven_reason"
ONLY_ABSENT_CHECK = "ck_extracted_field_unproven_only_absent"
VALUES = (
    "uncited_value",
    "value_not_in_citation",
    "not_allowed_value",
    "all_citations_dropped",
    "repeated_field",
    "state_without_citation",
    "cited_line_mimics_answer",
)


def upgrade() -> None:
    """Add the column and its two CHECKs."""
    op.add_column(TABLE, sa.Column(COLUMN, sa.String(length=32), nullable=True))
    op.create_check_constraint(
        op.f(REASON_CHECK),
        TABLE,
        f"{COLUMN} IN (" + ", ".join(f"'{value}'" for value in VALUES) + ")",
    )
    op.create_check_constraint(
        op.f(ONLY_ABSENT_CHECK),
        TABLE,
        f"{COLUMN} IS NULL OR evidence_status = 'absent'",
    )


def downgrade() -> None:
    """Drop both CHECKs and the column."""
    op.drop_constraint(op.f(ONLY_ABSENT_CHECK), TABLE, type_="check")
    op.drop_constraint(op.f(REASON_CHECK), TABLE, type_="check")
    op.drop_column(TABLE, COLUMN)

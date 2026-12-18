"""The answer key, derived from what the document asserts.

One pure function builds `expected`, so no label is ever written by hand and a
change to the claims is a change to the key. The rules are spec 0010's
Derivation table: a field's claims and their marks decide its status.
"""

from claim_intake.db.states import EvidenceStatus
from claim_intake.fields import FieldName
from claim_intake.generator.models import Claim, ClaimMark, EvidenceLine, ExpectedField, Scenario

# The key status a field takes from the mark of its planted claim (AC-37).
MARK_STATUS: dict[ClaimMark, EvidenceStatus] = {
    ClaimMark.WRONG: EvidenceStatus.FOUND,
    ClaimMark.CONFLICTING: EvidenceStatus.CONFLICTING,
    ClaimMark.AMBIGUOUS: EvidenceStatus.AMBIGUOUS,
    ClaimMark.UNREADABLE: EvidenceStatus.UNREADABLE,
}
# The marks that need a second, unmarked claim for the same field.
PAIRED_MARKS = frozenset({ClaimMark.CONFLICTING, ClaimMark.AMBIGUOUS})


def _evidence(claims: list[Claim]) -> list[EvidenceLine]:
    """Every claim's lines in line order, each once."""
    by_index = {line.index: line for claim in claims for line in claim.evidence}
    return [by_index[index] for index in sorted(by_index)]


def _entry(field: FieldName, claims: list[Claim]) -> ExpectedField:
    if not claims:
        return ExpectedField(field=field, status=EvidenceStatus.ABSENT, value=None, evidence=[])
    if len(claims) == 1:
        claim = claims[0]
        if claim.mark is None or claim.mark is ClaimMark.WRONG:
            status = EvidenceStatus.FOUND
        elif claim.mark is ClaimMark.UNREADABLE:
            status = EvidenceStatus.UNREADABLE
        else:
            raise ValueError(f"field {field} has a {claim.mark} claim with no second claim")
        value = claim.value if status is EvidenceStatus.FOUND else None
        return ExpectedField(field=field, status=status, value=value, evidence=claim.evidence)
    marked = [claim.mark for claim in claims if claim.mark is not None]
    if len(claims) == 2 and len(marked) == 1 and marked[0] in PAIRED_MARKS:
        return ExpectedField(
            field=field, status=MARK_STATUS[marked[0]], value=None, evidence=_evidence(claims)
        )
    raise ValueError(f"field {field} has claims the derivation table does not allow")


def derive_expected(scenario: Scenario, claims: list[Claim]) -> list[ExpectedField]:
    """One entry per field in `FieldName` order, by spec 0010's Derivation table.

    `scenario` is part of the signature because the key is defined from both the
    world and the document; the rules need only the claims. Claims the table
    does not allow (more than two, two marked, a lone `conflicting`) raise.
    """
    del scenario  # the rules read only the claims
    return [_entry(field, [c for c in claims if c.field is field]) for field in FieldName]

"""The write contract's formats and the saved record (spec 0009, AC-11,
AC-12). The payload, the hash and the key keep the format spec 0005 set; these
tests pin it, so a change to `payload.py` or the key shows up here first.

The expected canonical text is written by hand from the RFC 8785 rules for a
payload of strings and nulls: keys sorted, no white space, UTF 8 text kept as
is, and only `"`, `\\` and control characters escaped, a control character
without a short form as a lower case `\\u00XX`. No serializer and no new
dependency is used to build it.
"""

import hashlib
import re
import uuid

from sqlalchemy.orm import Session, sessionmaker

from claim_intake.claims_system.client import PostgresClaimsSystem
from claim_intake.db.review import approve_claim
from claim_intake.fields import FieldName
from claim_intake.graph.save import SaveOutcome, save_approved
from claim_intake.payload import build_payload, payload_hash
from review_helpers import decisions, make_pending_claim, records

VALUES: dict[FieldName, str | None] = dict.fromkeys(FieldName, "")
VALUES.update(
    {
        FieldName.POLICY_NUMBER: "P-100",
        FieldName.REPORTER_NAME: "Zoë Ruiz",
        FieldName.REPORTER_CONTACT: None,
        FieldName.REPORTER_RELATIONSHIP: "self",
        FieldName.LOSS_DATE: "2026-01-02",
        FieldName.LOSS_TIME: "14:30",
        FieldName.LOSS_LOCATION: 'Main St "north" \\ exit',
        FieldName.LOSS_DESCRIPTION: "Hit from behind.\nNo tow.\t\x01",
        FieldName.VEHICLE_YEAR: "2019",
        FieldName.VEHICLE_MAKE: "Škoda",
        FieldName.INJURIES_REPORTED: "no",
        FieldName.POLICE_REPORT_FILED: "no",
    }
)

# RFC 8785 by hand: the 19 keys in code point order, which for these ASCII
# names is also the UTF 16 order the RFC asks for.
CANONICAL = (
    '{"driver_name":null,"injuries_reported":"no","injuries_who":null,'
    '"loss_date":"2026-01-02","loss_description":"Hit from behind.\\nNo tow.\\t\\u0001",'
    '"loss_location":"Main St \\"north\\" \\\\ exit","loss_time":"14:30",'
    '"other_party_insurer":null,"other_party_name":null,"other_party_vehicle":null,'
    '"police_report_filed":"no","police_report_number":null,"policy_number":"P-100",'
    '"reporter_contact":null,"reporter_name":"Zoë Ruiz","reporter_relationship":"self",'
    '"vehicle_make":"Škoda","vehicle_model":null,"vehicle_year":"2019"}'
)
# The SHA 256 of CANONICAL as UTF 8, fixed: a change here is a format change.
HASH_VECTOR = "601c5dd104738d78d34abee3d237444a17f3e8be0b2d6181c360989fa97bcb2a"

UUID_TEXT = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def test_the_payload_is_the_19_names_in_field_order_with_empty_as_null() -> None:
    # covers: spec 0009 AC-12
    payload = build_payload(VALUES)
    assert list(payload) == [name.value for name in FieldName]
    assert payload["vehicle_model"] is None  # sent empty
    assert payload["reporter_contact"] is None  # sent as None
    assert payload["reporter_name"] == "Zoë Ruiz"


def test_the_hash_of_a_fixed_payload_is_the_fixed_vector() -> None:
    # covers: spec 0009 AC-12
    assert payload_hash(build_payload(VALUES)) == HASH_VECTOR


def test_the_hash_is_the_sha256_of_the_rfc_8785_text() -> None:
    # covers: spec 0009 AC-12
    assert hashlib.sha256(CANONICAL.encode("utf-8")).hexdigest() == HASH_VECTOR
    assert payload_hash(build_payload(VALUES)) == (
        hashlib.sha256(CANONICAL.encode("utf-8")).hexdigest()
    )


def test_the_key_is_the_decision_id_as_text(
    db_session: Session, sessions: sessionmaker[Session]
) -> None:
    # covers: spec 0009 AC-12
    claim_id = make_pending_claim(db_session)
    approval = approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)

    assert save_approved(sessions, PostgresClaimsSystem(), claim_id) is SaveOutcome.SAVED

    [record] = records(db_session, claim_id)
    assert record.idempotency_key == str(approval.decision_id)
    assert UUID_TEXT.fullmatch(record.idempotency_key)
    assert uuid.UUID(record.idempotency_key) == approval.decision_id


def test_the_saved_record_equals_the_decision(
    db_session: Session, sessions: sessionmaker[Session]
) -> None:
    """AC-11: version, payload and hash are the decision's, and the hash equals
    the one recomputed from the payload as the claims system stores it."""
    # covers: spec 0009 AC-11
    claim_id = make_pending_claim(db_session)
    approve_claim(db_session, claim_id, "Dana", {FieldName.VEHICLE_MAKE: "Škoda"}, seen_version=1)

    assert save_approved(sessions, PostgresClaimsSystem(), claim_id) is SaveOutcome.SAVED

    [decision] = decisions(db_session, claim_id)
    [record] = records(db_session, claim_id)
    assert record.claim_version == decision.claim_version == 1
    assert record.payload == decision.payload
    assert record.payload_hash == decision.payload_hash
    # jsonb keeps no key order; the canonical form sorts, so the hash holds.
    assert payload_hash(dict(record.payload)) == record.payload_hash

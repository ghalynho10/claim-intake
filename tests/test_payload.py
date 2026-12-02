"""The approved payload and its hash: pure functions, no fakes (spec 0005, AC-3, AC-4)."""

import hashlib

import pytest

from claim_intake.fields import FieldName
from claim_intake.payload import build_payload, payload_hash


def _values(**overrides: str | None) -> dict[FieldName, str | None]:
    values: dict[FieldName, str | None] = {name: f"v-{name.value}" for name in FieldName}
    for key, value in overrides.items():
        values[FieldName(key)] = value
    return values


def test_payload_lists_all_19_names_in_field_order() -> None:
    payload = build_payload(_values())
    assert list(payload) == [name.value for name in FieldName]
    assert payload["policy_number"] == "v-policy_number"


def test_an_empty_or_missing_value_becomes_none() -> None:
    payload = build_payload(_values(policy_number=None, vehicle_year=""))
    assert payload["policy_number"] is None
    assert payload["vehicle_year"] is None


def test_a_missing_field_is_refused() -> None:
    values = _values()
    del values[FieldName.LOSS_DATE]
    with pytest.raises(ValueError, match="exactly one value per field"):
        build_payload(values)


def test_an_extra_field_is_refused() -> None:
    """covers: AC-3 (the payload holds exactly the 19 names)."""
    values: dict[object, str | None] = dict(_values())
    values["not_a_field"] = "x"
    with pytest.raises(ValueError, match="exactly one value per field"):
        build_payload(values)  # type: ignore[arg-type]


def test_hash_is_sha256_of_the_canonical_json() -> None:
    payload = {"b": "2", "a": None}
    expected = hashlib.sha256(b'{"a":null,"b":"2"}').hexdigest()
    assert payload_hash(payload) == expected


def test_hash_ignores_key_order() -> None:
    payload = build_payload(_values())
    reordered = dict(reversed(list(payload.items())))
    assert payload_hash(reordered) == payload_hash(payload)


def test_hash_keeps_non_ascii_text_as_utf8() -> None:
    payload = {"reporter_name": "Zoë"}
    expected = hashlib.sha256('{"reporter_name":"Zoë"}'.encode()).hexdigest()
    assert payload_hash(payload) == expected


def test_hash_changes_when_a_value_changes() -> None:
    before = build_payload(_values())
    after = build_payload(_values(loss_date="2026-01-03"))
    assert payload_hash(before) != payload_hash(after)

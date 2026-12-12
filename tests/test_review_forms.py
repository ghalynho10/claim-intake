"""The review form parser: pure, no fakes (spec 0005, AC-2, AC-9; spec 0008, the field reject)."""

import pytest

from claim_intake.fields import FieldName
from claim_intake.ui.forms import (
    NAME_MAX,
    REVIEWER_LABEL,
    VALUE_MAX,
    FormRejected,
    RejectForm,
    ReviewForm,
    field_key,
    parse_reject_form,
    parse_review_form,
)
from claim_intake.ui.labels import FIELD_LABELS

FOUND = {FieldName.POLICY_NUMBER, FieldName.REPORTER_RELATIONSHIP, FieldName.INJURIES_REPORTED}
# Each field's stored value, as the page shows it; every other field is empty.
CURRENT = {
    FieldName.POLICY_NUMBER: "P-100",
    FieldName.REPORTER_RELATIONSHIP: "self",
    FieldName.INJURIES_REPORTED: "no",
}
SECRET = "Zx9-distinctive-value"


def _items(**changes: str | list[str] | None) -> list[tuple[str, str]]:
    """A full valid form; a change of None drops the key, a list repeats it."""
    values: dict[str, str | list[str] | None] = {field_key(n): "" for n in FieldName}
    values[field_key(FieldName.POLICY_NUMBER)] = "P-100"
    values[field_key(FieldName.REPORTER_RELATIONSHIP)] = "self"
    values[field_key(FieldName.INJURIES_REPORTED)] = "no"
    values["reviewer_name"] = "Dana Reviewer"
    values["claim_version"] = "1"
    values.update(changes)
    items: list[tuple[str, str]] = []
    for key, value in values.items():
        if value is None:
            continue
        for one in value if isinstance(value, list) else [value]:
            items.append((key, one))
    return items


def _rejected(items: list[tuple[str, str]]) -> FormRejected:
    result = parse_review_form(items, FOUND, CURRENT)
    assert isinstance(result, FormRejected)
    return result


def test_a_valid_form_gives_every_value_trimmed() -> None:
    result = parse_review_form(
        _items(f_policy_number="  P-200 ", reviewer_name="  Dana  ", f_loss_date=" 2026-01-02 "),
        FOUND,
        CURRENT,
    )
    assert isinstance(result, ReviewForm)
    assert result.reviewer_name == "Dana"
    assert list(result.values) == list(FieldName)
    assert result.values[FieldName.POLICY_NUMBER] == "P-200"
    assert result.values[FieldName.LOSS_DATE] == "2026-01-02"
    assert result.values[FieldName.VEHICLE_YEAR] == ""


def test_unknown_keys_are_ignored() -> None:
    items = [*_items(), ("f_not_a_field", "x"), ("other", "y")]
    assert isinstance(parse_review_form(items, FOUND, CURRENT), ReviewForm)


@pytest.mark.parametrize(
    ("changes", "target"),
    [
        ({"reviewer_name": ""}, "reviewer_name"),
        ({"reviewer_name": "   "}, "reviewer_name"),
        ({"reviewer_name": None}, "reviewer_name"),
        ({"reviewer_name": "a" * (NAME_MAX + 1)}, "reviewer_name"),
        ({"reviewer_name": "Da\x00na"}, "reviewer_name"),
        ({"reviewer_name": ["Dana", "Eli"]}, "reviewer_name"),
        ({"f_policy_number": ""}, "f_policy_number"),
        ({"f_policy_number": "   "}, "f_policy_number"),
        ({"f_loss_date": "a" * (VALUE_MAX + 1)}, "f_loss_date"),
        ({"f_loss_date": "2026\x0001"}, "f_loss_date"),
        ({"f_loss_date": ["a", "b"]}, "f_loss_date"),
        ({"f_loss_date": None}, "f_loss_date"),
        ({"f_injuries_reported": "Yes"}, "f_injuries_reported"),
        ({"f_injuries_reported": ""}, "f_injuries_reported"),
        ({"f_police_report_filed": "maybe"}, "f_police_report_filed"),
        ({"f_reporter_relationship": "friend"}, "f_reporter_relationship"),
    ],
)
def test_each_bad_input_names_its_box(
    changes: dict[str, str | list[str] | None], target: str
) -> None:
    result = _rejected(_items(**changes))
    assert [e.target for e in result.errors] == [target]
    label = REVIEWER_LABEL if target == "reviewer_name" else FIELD_LABELS[FieldName(target[2:])]
    assert result.errors[0].text.startswith(f"{label}: ")


def test_limits_count_code_points_and_allow_the_maximum() -> None:
    result = parse_review_form(
        _items(f_loss_description="é" * VALUE_MAX, reviewer_name="ü" * NAME_MAX), FOUND, CURRENT
    )
    assert isinstance(result, ReviewForm)


def test_an_absent_choice_field_may_stay_empty() -> None:
    result = parse_review_form(_items(f_police_report_filed=""), FOUND, CURRENT)
    assert isinstance(result, ReviewForm)
    assert result.values[FieldName.POLICE_REPORT_FILED] == ""


def test_every_field_is_checked_and_errors_follow_page_order() -> None:
    result = _rejected(
        _items(f_policy_number="", f_police_report_number="x" * 2000, reviewer_name="")
    )
    assert [e.target for e in result.errors] == [
        "f_policy_number",
        "f_police_report_number",
        "reviewer_name",
    ]


def test_messages_never_carry_a_submitted_value() -> None:
    result = _rejected(
        _items(
            f_injuries_reported=SECRET,
            f_loss_date=SECRET + "\x00",
            f_driver_name=SECRET * 100,
            reviewer_name=[SECRET, SECRET],
        )
    )
    assert len(result.errors) == 4
    for error in result.errors:
        assert SECRET not in error.text


def test_refill_keeps_what_was_typed_without_nul_and_unknown_keys() -> None:
    items = [*_items(f_loss_date="2026\x0001", reviewer_name=" Dana "), ("other", "y")]
    result = _rejected(items)
    assert result.refill["f_loss_date"] == "202601"
    assert result.refill["reviewer_name"] == " Dana "
    assert "other" not in result.refill


# --- The field reject box (spec 0008, AC-6, AC-8, AC-9) ---------------------------

NOT_EXPECTED = "the reject box was not sent as expected, submit the page again"
NOTHING = "there is nothing to reject"
NOT_BOTH = "change the value or reject it, not both"


def _ok(items: list[tuple[str, str]]) -> ReviewForm:
    result = parse_review_form(items, FOUND, CURRENT)
    assert isinstance(result, ReviewForm), result
    return result


@pytest.mark.parametrize(
    "changes",
    [
        {"reject_policy_number": "1"},
        {"reject_policy_number": "1", "f_policy_number": ""},
        {"reject_policy_number": "1", "f_policy_number": "   "},
        {"reject_policy_number": "1", "f_policy_number": "  P-100 "},
    ],
)
def test_a_ticked_found_field_unchanged_or_emptied_is_rejected(
    changes: dict[str, str],
) -> None:
    result = _ok(_items(**changes))
    assert result.rejected == frozenset({FieldName.POLICY_NUMBER})


@pytest.mark.parametrize("value", ["", "no"])
def test_a_ticked_choice_field_skips_the_choice_rules(value: str) -> None:
    result = _ok(_items(reject_injuries_reported="1", f_injuries_reported=value))
    assert result.rejected == frozenset({FieldName.INJURIES_REPORTED})


def test_several_fields_can_be_rejected_at_once() -> None:
    result = _ok(_items(reject_policy_number="1", reject_reporter_relationship="1"))
    assert result.rejected == {FieldName.POLICY_NUMBER, FieldName.REPORTER_RELATIONSHIP}


def test_no_tick_rejects_nothing() -> None:
    assert _ok(_items()).rejected == frozenset()


def test_a_reject_key_naming_no_field_is_ignored() -> None:
    result = _ok([*_items(), ("reject_not_a_field", "1"), ("reject_", "1")])
    assert result.rejected == frozenset()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"reject_policy_number": "1", "f_policy_number": "P-200"}, NOT_BOTH),
        ({"reject_injuries_reported": "1", "f_injuries_reported": "yes"}, NOT_BOTH),
        ({"reject_vehicle_year": "1"}, NOTHING),
        ({"reject_vehicle_year": "1", "f_vehicle_year": "2019"}, NOTHING),
        ({"reject_policy_number": ["1", "1"]}, NOT_EXPECTED),
        ({"reject_policy_number": "on"}, NOT_EXPECTED),
        ({"reject_policy_number": ""}, NOT_EXPECTED),
        # The tick is checked before the field's state, as the spec orders it.
        ({"reject_vehicle_year": "yes"}, NOT_EXPECTED),
    ],
)
def test_a_bad_tick_is_one_error_on_the_value_box(
    changes: dict[str, str | list[str]], message: str
) -> None:
    result = _rejected(_items(**changes))
    [error] = result.errors
    field = FieldName(next(k for k in changes if k.startswith("reject_")).removeprefix("reject_"))
    assert error.target == field_key(field)
    assert error.text == f"{FIELD_LABELS[field]}: {message}"


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (["P-100", "P-100"], "the value was sent more than once, submit the page again"),
        (None, "no value was sent, submit the page again"),
        ("P-1\x0000", "remove the hidden control character"),
        ("a" * (VALUE_MAX + 1), f"use {VALUE_MAX} characters or fewer"),
    ],
)
def test_the_value_checks_run_before_the_tick_checks(
    value: str | list[str] | None, message: str
) -> None:
    result = _rejected(_items(reject_policy_number="1", f_policy_number=value))
    assert [(e.target, e.text) for e in result.errors] == [
        ("f_policy_number", f"{FIELD_LABELS[FieldName.POLICY_NUMBER]}: {message}")
    ]


def test_no_error_ever_targets_a_reject_box() -> None:
    result = _rejected(
        _items(
            reject_policy_number="1",
            f_policy_number="P-200",
            reject_vehicle_year="1",
            reject_injuries_reported=["1", "1"],
            reviewer_name="",
        )
    )
    assert [e.target for e in result.errors] == [
        "f_policy_number",
        "f_vehicle_year",
        "f_injuries_reported",
        "reviewer_name",
    ]


def test_a_reject_message_never_carries_a_submitted_value() -> None:
    result = _rejected(_items(reject_policy_number=SECRET, f_driver_name=SECRET))
    assert result.errors
    for error in result.errors:
        assert SECRET not in error.text


def test_refill_keeps_the_ticks_on_either_form() -> None:
    items = [
        *_items(reject_policy_number="1", f_policy_number="P-200"),
        ("reject_not_a_field", "1"),
    ]
    review = _rejected(items)
    assert review.refill["reject_policy_number"] == "1"
    assert "reject_not_a_field" not in review.refill
    # The claim reject form shares the refill, so its 422 shows the ticks too.
    bad_name = parse_reject_form([(k, v) for k, v in items if k != "reviewer_name"])
    assert isinstance(bad_name, FormRejected)
    assert bad_name.refill["reject_policy_number"] == "1"


# --- The reject form (spec 0007, AC-4) ------------------------------------------


def test_reject_needs_only_the_name_and_ignores_field_values() -> None:
    result = parse_reject_form(_items(f_policy_number="", f_injuries_reported="Perhaps"))
    assert isinstance(result, RejectForm)
    assert result.reviewer_name == "Dana Reviewer"


@pytest.mark.parametrize(
    "name", ["", "   ", None, "a" * (NAME_MAX + 1), "Da\x00na", ["Dana", "Eli"]]
)
def test_reject_with_a_bad_name_names_only_the_name_box_and_refills(
    name: str | list[str] | None,
) -> None:
    items = [*_items(reviewer_name=name, f_loss_date="2026\x0001"), ("other", "y")]
    result = parse_reject_form(items)
    assert isinstance(result, FormRejected)
    assert [e.target for e in result.errors] == ["reviewer_name"]
    assert result.errors[0].text.startswith(f"{REVIEWER_LABEL}: ")
    assert result.refill["f_loss_date"] == "202601"
    assert "other" not in result.refill

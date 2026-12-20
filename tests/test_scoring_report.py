"""The score report's spec 0010 parts: split tables, unsettled keys, the per tag
table, and misses with tags (AC-27 to AC-30, AC-33, AC-39, AC-40, AC-42).

Hand built results test the counting rules exactly; one run of the real command
over a real hard packet checks the printed output holds no claim value.
"""

from collections.abc import Mapping
from pathlib import Path

import pytest

from claim_intake.db.states import RunOutcome
from claim_intake.fields import CHOICE_VALUES, FieldName
from claim_intake.generator.models import Packet, PacketTag, Tag
from claim_intake.llm.parse import Drop, ParsedField, ParsedReply
from claim_intake.scoring import __main__ as command
from claim_intake.scoring.files import write_recording
from claim_intake.scoring.match import Label
from claim_intake.scoring.report import ASSERTED_MEANS, WITHHELD_MEANS, report_text
from claim_intake.scoring.score import PacketResult, make_baseline, tag_rows, tally
from intake_helpers import dev_packet, packet_lines
from scoring_helpers import dev_packets, recording, scoring_settings

F = FieldName
C, W, M, FF = Label.CORRECT, Label.WRONG_VALUE, Label.MISSED, Label.FALSE_FIND


def _tagged(packet: Packet, tag: Tag, *fields: FieldName) -> Packet:
    return packet.model_copy(update={"tags": (PacketTag(tag=tag, fields=fields),)})


def _result(
    packet: Packet,
    changed: Mapping[FieldName, Label] | None = None,
    drops: tuple[Drop, ...] = (),
    outcome: RunOutcome = RunOutcome.SUCCEEDED,
) -> PacketResult:
    """A result with every field `correct` except `changed`; a failed one has no labels."""
    if outcome is not RunOutcome.SUCCEEDED:
        return PacketResult(packet.packet_id, outcome, {}, None)
    labels = {name: C for name in FieldName} | dict(changed or {})
    parsed = ParsedReply(
        fields=tuple(ParsedField(name) for name in FieldName),
        field_lines=19,
        ignored_lines=0,
        drops=drops,
    )
    return PacketResult(packet.packet_id, outcome, labels, parsed)


def _report(results: list[PacketResult], packets: list[Packet]) -> str:
    return report_text(make_baseline(results), results, packets, "intake-v2")


def _section(out: str, title: str) -> list[str]:
    """The lines from the one starting with `title` to the next blank line."""
    lines = out.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(title))
    end = next((i for i in range(start, len(lines)) if not lines[i]), len(lines))
    return lines[start:end]


def _cells(section: list[str], first: str) -> list[str]:
    return next(line for line in section if line.split()[0] == first).split()[1:]


@pytest.fixture(scope="module")
def packets() -> list[Packet]:
    p1, p2, p3, p4 = dev_packets(4)
    return [
        p1,
        _tagged(p2, Tag.CONFLICTING_DATES, F.LOSS_DATE),
        _tagged(p3, Tag.CONFLICTING_DATES, F.LOSS_DATE),
        _tagged(p4, Tag.MULTIPLE_VEHICLES, F.VEHICLE_YEAR, F.VEHICLE_MAKE, F.VEHICLE_MODEL),
    ]


# --- AC-28: separate tables -----------------------------------------------------


def test_starter_and_hard_packets_print_as_separate_per_field_tables(
    packets: list[Packet],
) -> None:
    """covers: AC-28. pkt-001 misses its date; only the starter table shows it."""
    results = [_result(packets[0], {F.LOSS_DATE: M}), *(_result(p) for p in packets[1:])]
    out = _report(results, packets)
    starter = _section(out, "starter packets")
    hard = _section(out, "hard packets")
    assert starter[0] == "starter packets (scored 1/1):"
    assert hard[0] == "hard packets (scored 3/3):"
    # correct, wrong_value, missed, false_find, false_state, withheld, asserted,
    # state_correct, wrong_state, accuracy
    assert _cells(starter, "loss_date")[:10] == ["0", "0", "1", "0", "0", "0", "0", "0", "0", "0/1"]
    assert _cells(hard, "loss_date")[:10] == ["3", "0", "0", "0", "0", "0", "0", "0", "0", "3/3"]


def test_a_run_with_no_hard_packet_says_so() -> None:
    [packet] = dev_packets(1)
    out = _report([_result(packet)], [packet])
    assert "hard packets: none" in out
    assert "per tag: none" in out


def test_accuracy_is_n_a_when_a_group_has_no_rated_label(packets: list[Packet]) -> None:
    """covers: AC-26 in the report. Every loss_date key is unsettled: no rate."""
    results = [_result(p, {F.LOSS_DATE: Label.WITHHELD}) for p in packets[1:3]]
    out = _report(results, packets[1:3])
    assert _cells(_section(out, "hard packets"), "loss_date")[:10] == [
        "0",
        "0",
        "0",
        "0",
        "0",
        "2",
        "0",
        "0",
        "0",
        "0/0",
    ]
    assert "0/0 (n/a)" in out


# --- AC-27, AC-30: unsettled keys -----------------------------------------------


def test_unsettled_totals_print_with_one_line_definitions(packets: list[Packet]) -> None:
    """covers: AC-30."""
    results = [
        _result(packets[0]),
        _result(packets[1], {F.LOSS_DATE: Label.WITHHELD}),
        _result(packets[2], {F.LOSS_DATE: Label.ASSERTED}),
        _result(packets[3]),
    ]
    section = _section(_report(results, packets), "unsettled keys")
    assert section[1] == "  state rate: 0/2 (0%) (the right state, over every unsettled key)"
    assert section[4] == f"  withheld: 1  ({WITHHELD_MEANS})"
    assert section[5] == f"  asserted: 1  ({ASSERTED_MEANS})"


def test_withheld_after_a_drop_is_split_by_drop_reason(packets: list[Packet]) -> None:
    """covers: AC-27. A value the parser dropped counts by reason; a field the
    model left absent does not, and neither does a dropped value on a field
    that is not `withheld`."""
    results = [
        _result(packets[0], {F.LOSS_TIME: M}, (Drop(F.LOSS_TIME, "uncited_value"),)),
        _result(
            packets[1],
            {F.LOSS_DATE: Label.WITHHELD},
            (Drop(F.LOSS_DATE, "value_not_in_citation"), Drop(F.LOSS_DATE, "text_mismatch")),
        ),
        _result(packets[2], {F.LOSS_DATE: Label.WITHHELD}, (Drop(F.LOSS_DATE, "absent_value"),)),
        _result(packets[3]),
    ]
    section = _section(_report(results, packets), "unsettled keys")
    assert section[6].startswith("  withheld after a dropped value: 1, by drop reason")
    assert section[7:] == ["    text_mismatch: 1", "    value_not_in_citation: 1"]


@pytest.mark.parametrize("reason", ["empty_value", "absent_value"])
def test_a_drop_that_means_no_value_is_not_withheld_after_drop(
    packets: list[Packet], reason: str
) -> None:
    """covers: AC-27 (spec 0010, Scoring: `withheld_after_drop` is a `withheld`
    field with any drop other than `empty_value` or `absent_value`)."""
    results = [_result(packets[1], {F.LOSS_DATE: Label.WITHHELD}, (Drop(F.LOSS_DATE, reason),))]
    counts = tally(results).field_counts[F.LOSS_DATE]
    assert (counts.withheld, counts.withheld_after_drop) == (1, 0)


def test_one_real_drop_beside_an_empty_value_still_counts_once(packets: list[Packet]) -> None:
    """covers: AC-27. The field counts once, however many drops it has."""
    drops = (Drop(F.LOSS_DATE, "empty_value"), Drop(F.LOSS_DATE, "uncited_value"))
    results = [_result(packets[1], {F.LOSS_DATE: Label.WITHHELD}, drops)]
    assert tally(results).field_counts[F.LOSS_DATE].withheld_after_drop == 1


# --- AC-29, AC-42: the per tag table --------------------------------------------


def test_a_tag_row_counts_only_its_fields_and_other_field_errors_apart(
    packets: list[Packet],
) -> None:
    """covers: AC-29, AC-42. A wrong label on a counted field and on an uncounted
    one, in a tag packet and in a starter packet: only the tag packet's uncounted
    error adds to `other field errors`, and only its counted one to the labels."""
    results = [
        _result(packets[0], {F.LOSS_DATE: W, F.LOSS_TIME: W}),  # starter: in no row
        _result(packets[1], {F.LOSS_DATE: W, F.LOSS_TIME: W}),
        _result(packets[2], {F.LOSS_DATE: Label.ASSERTED, F.POLICY_NUMBER: FF}),
        _result(packets[3], outcome=RunOutcome.REFUSED),
    ]
    rows = {row.tag: row for row in tag_rows(results, packets)}
    dates = rows[Tag.CONFLICTING_DATES]
    assert (dates.scored, dates.failed, dates.other_field_errors) == (2, 0, 2)
    assert {k: v for k, v in dates.labels.items() if v} == {W: 1, Label.ASSERTED: 1}
    vehicles = rows[Tag.MULTIPLE_VEHICLES]
    assert (vehicles.scored, vehicles.failed, vehicles.other_field_errors) == (0, 1, 0)
    assert not any(vehicles.labels.values())

    section = _section(_report(results, packets), "per tag")
    assert section[1].split()[:3] == ["tag", "scored", "failed"]
    assert section[1].endswith("other field errors")
    # scored, failed, correct, wrong_value, missed, false_find, false_state,
    # withheld, asserted, wrong_state, other
    assert _cells(section, "conflicting_dates") == [
        *("2", "0", "0", "1", "0", "0", "0", "0", "1", "0", "2")
    ]
    assert _cells(section, "multiple_vehicles") == [
        *("0", "1", "0", "0", "0", "0", "0", "0", "0", "0", "0")
    ]


def test_other_field_errors_count_missed_and_false_find_too(packets: list[Packet]) -> None:
    """covers: AC-42 (`wrong_value`, `missed` and `false_find`; `withheld` is not one)."""
    changed = {
        F.LOSS_TIME: M,
        F.POLICY_NUMBER: FF,
        F.DRIVER_NAME: W,
        F.LOSS_LOCATION: Label.WITHHELD,
    }
    rows = tag_rows([_result(packets[1], changed)], packets)
    assert rows[0].other_field_errors == 3


# --- AC-39, AC-40: misses -------------------------------------------------------


def test_misses_carry_the_tag_and_leave_withheld_out(packets: list[Packet]) -> None:
    """covers: AC-39, AC-40."""
    results = [
        _result(packets[0], {F.LOSS_TIME: M}),
        _result(packets[1], {F.LOSS_DATE: Label.ASSERTED, F.LOSS_TIME: W}),
        _result(packets[2], {F.LOSS_DATE: Label.WITHHELD}),
        _result(packets[3]),
    ]
    section = _section(_report(results, packets), "misses")
    assert section[1:] == [
        "  pkt-001  loss_time  missed",
        "  pkt-002  loss_date  asserted  [conflicting_dates]",
        "  pkt-002  loss_time  wrong_value  [conflicting_dates]",
    ]


# --- AC-33: no claim value in the output ------------------------------------------


def test_the_report_over_a_real_hard_packet_holds_no_claim_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """covers: AC-33. A conflicting dates packet (pkt-026), answered with its
    planted date, through the real command: no value of any claim is printed."""
    hard = dev_packet(25)
    settings = scoring_settings()
    write_recording(tmp_path, recording(hard, settings, lines=packet_lines(hard)))
    assert command.run_score([hard], tmp_path, settings, update_baseline=True) == 0
    out = capsys.readouterr().out
    assert "  pkt-026  loss_date  asserted  [conflicting_dates]" in out
    values = {
        text
        for claim in hard.documents[0].claims
        if claim.field not in CHOICE_VALUES
        for text in (claim.value, claim.surface)
        if text
    }
    assert sorted(v for v in values if v in out) == []

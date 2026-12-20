"""Scoring parsed evidence states (spec 0011, AC-27 to AC-34, AC-37, AC-38).

The labels are pure. The counts, the per tag table and the state rate run the
real score command over fake recordings in a temp folder, offline.
"""

from pathlib import Path

import pytest

from claim_intake.db.states import EvidenceStatus, UnprovenReason
from claim_intake.fields import FieldName
from claim_intake.generator.models import ExpectedField, Packet, PacketTag, Tag
from claim_intake.llm.fake import Cite, ScriptedLine, state_line
from claim_intake.llm.parse import ParsedField, Span
from claim_intake.scoring import __main__ as command
from claim_intake.scoring.files import read_baseline
from claim_intake.scoring.match import RATED_LABELS, Label, field_label
from claim_intake.scoring.report import accuracy
from claim_intake.scoring.score import SCORING_VERSION, score_packet, tag_rows, tally
from claim_intake.units import split_units
from intake_helpers import packet_lines
from scoring_helpers import dev_packets, recording, scoring_settings, write_recording

F = FieldName
DATE = F.LOSS_DATE
UNSETTLED = [EvidenceStatus.CONFLICTING, EvidenceStatus.AMBIGUOUS, EvidenceStatus.UNREADABLE]


def _key(status: EvidenceStatus, value: str | None = None) -> ExpectedField:
    return ExpectedField(field=DATE, status=status, value=value, evidence=[])


def _state(state: EvidenceStatus) -> ParsedField:
    return ParsedField(DATE, citations=(Span(0, 1), Span(1, 2)), state=state)


# --- AC-27 to AC-32: the labels --------------------------------------------------------


@pytest.mark.parametrize("status", UNSETTLED)
def test_the_right_state_on_an_unsettled_key_is_correct(status: EvidenceStatus) -> None:
    # covers: spec 0011 AC-27
    assert field_label(DATE, _key(status), _state(status)) is Label.CORRECT


@pytest.mark.parametrize(
    ("status", "named"), [(s, n) for s in UNSETTLED for n in UNSETTLED if n is not s]
)
def test_another_state_on_an_unsettled_key_is_wrong_state(
    status: EvidenceStatus, named: EvidenceStatus
) -> None:
    # covers: spec 0011 AC-28
    assert field_label(DATE, _key(status), _state(named)) is Label.WRONG_STATE


@pytest.mark.parametrize("status", UNSETTLED)
def test_no_value_and_no_state_on_an_unsettled_key_is_withheld(status: EvidenceStatus) -> None:
    # covers: spec 0011 AC-29
    assert field_label(DATE, _key(status), ParsedField(DATE)) is Label.WITHHELD


@pytest.mark.parametrize("status", UNSETTLED)
def test_a_value_on_an_unsettled_key_is_asserted(status: EvidenceStatus) -> None:
    # covers: spec 0011 AC-30
    parsed = ParsedField(DATE, "2026-06-12", (Span(0, 1),))
    assert field_label(DATE, _key(status), parsed) is Label.ASSERTED


@pytest.mark.parametrize("named", UNSETTLED)
@pytest.mark.parametrize(
    "key", [_key(EvidenceStatus.FOUND, "2026-06-12"), _key(EvidenceStatus.ABSENT)]
)
def test_a_state_on_a_found_or_absent_key_is_false_state(
    key: ExpectedField, named: EvidenceStatus
) -> None:
    # covers: spec 0011 AC-31 (every state word), an error inside the rate
    assert field_label(DATE, key, _state(named)) is Label.FALSE_STATE
    assert Label.FALSE_STATE in RATED_LABELS


@pytest.mark.parametrize(
    ("key", "label"),
    [
        (_key(EvidenceStatus.FOUND, "2026-06-12"), Label.MISSED),
        (_key(EvidenceStatus.ABSENT), Label.CORRECT),
        (_key(EvidenceStatus.CONFLICTING), Label.WITHHELD),
    ],
)
@pytest.mark.parametrize("reason", list(UnprovenReason))
def test_a_not_proven_field_has_no_state_and_scores_as_today(
    key: ExpectedField, label: Label, reason: UnprovenReason
) -> None:
    # covers: spec 0011 AC-32
    assert field_label(DATE, key, ParsedField(DATE, unproven=reason)) is label


# --- AC-33, AC-34, AC-37: counts, tags and the state rate through the command -----------


def _units(packet: Packet) -> list[str]:
    return split_units("\n".join(packet.documents[0].lines))


def _with_key(packet: Packet, field: FieldName, status: EvidenceStatus, tag: Tag) -> Packet:
    """The packet with one key turned to `status`, tagged as a hard packet."""
    expected = [
        e.model_copy(update={"status": status, "value": None, "evidence": []})
        if e.field is field
        else e
        for e in packet.expected
    ]
    tags = (PacketTag(tag=tag, fields=(field,)),)
    return packet.model_copy(update={"expected": expected, "tags": tags})


def _answer(packet: Packet, field: FieldName, line: ScriptedLine) -> list[ScriptedLine]:
    return [line if ln.name == field.value else ln for ln in packet_lines(packet)]


def _two_cites(packet: Packet) -> list[Cite]:
    units = _units(packet)
    return [Cite(0, 1, units[0]), Cite(1, 2, units[1])]


@pytest.fixture
def scored(tmp_path: Path) -> tuple[Path, list[Packet]]:
    """Four packets, each a recording on its own key:
    pkt-001 conflicting key named rightly, pkt-002 conflicting key named
    ambiguous, pkt-003 conflicting key left withheld, pkt-004 a found key
    named unreadable (false_state)."""
    settings = scoring_settings()
    p1, p2, p3, p4 = dev_packets(4)
    tag = Tag.CONFLICTING_DATES
    packets = [
        _with_key(p1, DATE, EvidenceStatus.CONFLICTING, tag),
        _with_key(p2, DATE, EvidenceStatus.CONFLICTING, tag),
        _with_key(p3, DATE, EvidenceStatus.CONFLICTING, tag),
        p4,
    ]
    lines = [
        _answer(p1, DATE, state_line(DATE.value, EvidenceStatus.CONFLICTING, _two_cites(p1))),
        _answer(p2, DATE, state_line(DATE.value, EvidenceStatus.AMBIGUOUS, _two_cites(p2))),
        _answer(p3, DATE, ScriptedLine(DATE.value, None)),
        _answer(p4, DATE, state_line(DATE.value, EvidenceStatus.UNREADABLE, _two_cites(p4)[:1])),
    ]
    for packet, answer in zip(packets, lines, strict=True):
        write_recording(tmp_path, recording(packet, settings, lines=answer))
    return tmp_path, packets


def test_state_labels_land_in_their_counts_and_only_false_state_is_rated(
    scored: tuple[Path, list[Packet]], capsys: pytest.CaptureFixture[str]
) -> None:
    # covers: spec 0011 AC-33 (unsettled labels outside the rate, false_state inside)
    folder, packets = scored
    assert command.run_score(packets, folder, scoring_settings(), update_baseline=True) == 0
    baseline = read_baseline(folder)
    assert baseline is not None
    assert baseline.scoring_version == SCORING_VERSION == 4
    labels = [baseline.packet_results[p.packet_id].fields[DATE] for p in packets]
    assert labels == [Label.CORRECT, Label.WRONG_STATE, Label.WITHHELD, Label.FALSE_STATE]
    c = baseline.field_counts[DATE]
    assert (c.state_correct, c.wrong_state, c.withheld, c.asserted) == (1, 1, 1, 0)
    assert (c.correct, c.false_state) == (0, 1)

    out = capsys.readouterr().out
    row = next(line for line in out.splitlines() if line.startswith("loss_date "))
    # correct, wrong_value, missed, false_find, false_state, withheld, asserted,
    # state_correct, wrong_state, accuracy: only pkt-004's false_state is rated.
    assert row.split()[1:11] == ["0", "0", "0", "0", "1", "0", "0", "0", "0", "0/1"]
    hard = out.split("hard packets")[1]
    hard_row = next(line for line in hard.splitlines() if line.startswith("loss_date "))
    assert hard_row.split()[1:11] == ["0", "0", "0", "0", "0", "1", "0", "1", "1", "0/0"]


def test_the_per_tag_table_shows_the_two_new_labels(
    scored: tuple[Path, list[Packet]], capsys: pytest.CaptureFixture[str]
) -> None:
    # covers: spec 0011 AC-34
    folder, packets = scored
    command.run_score(packets, folder, scoring_settings(), update_baseline=True)
    out = capsys.readouterr().out
    section = out.split("per tag")[1].splitlines()
    header = section[1].split()
    assert "false_state" in header and "wrong_state" in header
    results = [score_packet(p, recording(p, scoring_settings())) for p in packets]
    assert set(tag_rows(results, packets)[0].labels) == set(Label)
    assert "  pkt-002  loss_date  wrong_state  [conflicting_dates]" in out
    assert "  pkt-004  loss_date  false_state" in out


def test_the_state_rate_is_over_every_unsettled_key(
    scored: tuple[Path, list[Packet]], capsys: pytest.CaptureFixture[str]
) -> None:
    # covers: spec 0011 AC-37 (1 of 3 unsettled keys, not 1 of the 2 answered)
    folder, packets = scored
    command.run_score(packets, folder, scoring_settings(), update_baseline=True)
    section = capsys.readouterr().out.split("unsettled keys")[1].splitlines()
    assert section[1] == (
        f"  state rate: {accuracy(1, 3)} (the right state, over every unsettled key)"
    )
    assert section[2].startswith("  correct: 1  ")
    assert section[3].startswith("  wrong_state: 1  ")
    assert section[4].startswith("  withheld: 1  ")
    assert section[5].startswith("  asserted: 0  ")


def test_a_correct_on_an_unsettled_key_is_never_counted_as_correct() -> None:
    # covers: spec 0011 AC-33 (the right state cannot lift the accuracy rate)
    [packet] = dev_packets(1)
    key = _with_key(packet, DATE, EvidenceStatus.CONFLICTING, Tag.CONFLICTING_DATES)
    lines = _answer(
        packet, DATE, state_line(DATE.value, EvidenceStatus.CONFLICTING, _two_cites(packet))
    )
    result = score_packet(key, recording(key, scoring_settings(), lines=lines))
    assert result.labels[DATE] is Label.CORRECT
    assert DATE in result.unsettled
    counts = tally([result]).field_counts[DATE]
    assert (counts.correct, counts.state_correct) == (0, 1)

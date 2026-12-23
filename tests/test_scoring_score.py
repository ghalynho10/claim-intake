"""The score command over fake recordings in a temp folder (spec 0006, AC-1 to AC-7).

No database, no key, no model: real dev packets, replies built with
`scripted_reply`, and the production parser.
"""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from claim_intake.db.states import EvidenceStatus, RunOutcome
from claim_intake.fields import CHOICE_VALUES, FieldName
from claim_intake.generator.models import Packet
from claim_intake.generator.pipeline import DEV_COUNT, build_packet
from claim_intake.llm.client import JsonObject
from claim_intake.llm.fake import Cite, ScriptedLine, make_reply, reply_content
from claim_intake.llm.prompt import PROMPT_LABEL
from claim_intake.scoring import __main__ as command
from claim_intake.scoring.files import FieldCounts, read_baseline, write_recording
from claim_intake.scoring.match import Label
from claim_intake.scoring.report import RECORD_COMMAND, accuracy, diff_text
from claim_intake.scoring.score import (
    SCORING_VERSION,
    CountChange,
    LabelChange,
    compare,
    make_baseline,
    packet_units,
    score_packet,
    stale_fields,
    tally,
)
from claim_intake.units import split_units
from intake_helpers import packet_lines
from scoring_helpers import (
    dev_packets,
    recording,
    scoring_settings,
    with_value,
    write_perfect,
)

F = FieldName


def _score(
    packets: Sequence[Packet], folder: Path, *, update: bool = False, **settings: object
) -> int:
    return command.run_score(packets, folder, scoring_settings(**settings), update_baseline=update)


def _units(packet: Packet) -> list[str]:
    return split_units("\n".join(packet.documents[0].lines))


def _false_find(packet: Packet, field: str) -> ScriptedLine:
    """A value for `field` with one valid citation on the first unit.

    The value is that unit's own text, so it passes the containment check
    (spec 0008) and is found, whatever the document says about `field`.
    """
    first = _units(packet)[0]
    return ScriptedLine(field, first.strip(), [Cite(0, 1, first)])


def _wrong_location(packet: Packet) -> list[ScriptedLine]:
    """The perfect lines with `loss_location` cut short by one character.

    The cut value is still inside the text its citation quotes, so it stays
    found (spec 0008) and scores `wrong_value`, not `missed`.
    """
    lines = packet_lines(packet)
    right = next(ln.value for ln in lines if ln.name == "loss_location")
    assert right is not None
    return with_value(lines, "loss_location", right.strip()[:-1])


# --- AC-1: the happy path ---------------------------------------------------------


def test_three_perfect_recordings_score_and_match_their_baseline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(3)
    write_perfect(tmp_path, packets, scoring_settings())

    assert _score(packets, tmp_path, update=True) == 0
    assert _score(packets, tmp_path) == 0

    out = capsys.readouterr().out
    assert f"scoring version {SCORING_VERSION} · prompt {PROMPT_LABEL}" in out
    assert "scored 3/3, failed 0" in out
    assert "baseline: equal" in out
    row = next(line for line in out.splitlines() if line.startswith("loss_date "))
    # correct, wrong_value, missed, false_find, false_state, withheld, asserted,
    # state_correct, wrong_state, accuracy
    assert row.split()[1:11] == ["3", "0", "0", "0", "0", "0", "0", "0", "0", "3/3"]
    baseline = read_baseline(tmp_path)
    assert baseline is not None
    assert baseline.field_counts[F.LOSS_DATE].correct == 3


def test_the_command_scores_every_dev_packet_from_the_committed_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[list[str], Path, bool]] = []

    def fake_run_score(
        packets: Sequence[Packet], folder: Path, settings: object, *, update_baseline: bool
    ) -> int:
        seen.append(([p.packet_id for p in packets], folder, update_baseline))
        return 0

    monkeypatch.setattr(command, "run_score", fake_run_score)
    assert command.main([]) == 0
    assert command.main(["--update-baseline"]) == 0
    ids = [f"pkt-{i:03d}" for i in range(1, DEV_COUNT + 1)]
    assert seen == [
        (ids, Path("evals/recordings"), False),
        (ids, Path("evals/recordings"), True),
    ]


def test_accuracy_is_correct_out_of_scored_rounded_to_a_whole_percent() -> None:
    assert accuracy(18, 20) == "18/20 (90%)"
    assert accuracy(1, 8) == "1/8 (13%)"
    assert accuracy(2, 3) == "2/3 (67%)"
    assert accuracy(0, 0) == "0/0 (n/a)"


def test_a_refused_or_failed_recording_is_a_failed_packet_apart_from_misses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """AC-9 on the scoring side: no field labels for a failed packet."""
    settings = scoring_settings()
    packets = dev_packets(3)
    write_perfect(tmp_path, packets[:1], settings)
    write_recording(tmp_path, recording(packets[1], settings, outcome=RunOutcome.REFUSED))
    write_recording(
        tmp_path, recording(packets[2], settings, outcome=RunOutcome.TRUNCATED, attempts=2)
    )

    assert _score(packets, tmp_path, update=True) == 0
    out = capsys.readouterr().out
    assert "scored 1/3, failed 2: pkt-002 refused, pkt-003 truncated" in out
    assert "misses (packet, field, label, [tag]):\n  none" in out
    baseline = read_baseline(tmp_path)
    assert baseline is not None
    assert baseline.packet_results["pkt-002"].fields == {}
    assert baseline.failed_packets == {
        RunOutcome.REFUSED: 1,
        RunOutcome.TRUNCATED: 1,
        RunOutcome.UNPARSEABLE: 0,
    }
    # Accuracy counts only the scored packet.
    assert "1/1 (100%)" in out


# --- AC-3: citation integrity ----------------------------------------------------------


def _integrity_reply(packet: Packet) -> JsonObject:
    """pkt-001 with an uncited value, a text_mismatch citation, a value outside its
    list, and one cited block over two field lines (an `ambiguous_block`)."""
    lines = packet_lines(packet)
    lines = with_value(lines, "injuries_reported", "maybe")
    lines = [
        ScriptedLine("vehicle_make", "Kia")
        if line.name == "vehicle_make"
        else ScriptedLine("driver_name", line.value, [Cite(3, 4, "not this text")])
        if line.name == "driver_name"
        else line
        for line in lines
        if line.name not in ("other_party_vehicle", "police_report_number")
    ]
    content = reply_content(lines)
    content.append(
        {
            "text": "\nother_party_vehicle: Kia Rio\npolice_report_number: 12",
            "type": "text",
            "citations": [Cite(0, 1, _units(packet)[0]).to_json()],
        }
    )
    return make_reply(content).raw


def test_citation_integrity_lands_in_the_right_columns() -> None:
    [packet] = dev_packets(1)
    result = score_packet(
        packet, recording(packet, scoring_settings(), raw=_integrity_reply(packet))
    )
    counts = tally([result])

    def at(field: FieldName) -> FieldCounts:
        return counts.field_counts[field]

    assert at(F.VEHICLE_MAKE).drops == {"uncited_value": 1}
    assert (at(F.VEHICLE_MAKE).missed, at(F.VEHICLE_MAKE).absent_all_citations_dropped) == (1, 0)
    # Spec 0011, AC-11: every citation failed, so one field drop says so too.
    assert at(F.DRIVER_NAME).drops == {"all_citations_dropped": 1, "text_mismatch": 1}
    assert (at(F.DRIVER_NAME).missed, at(F.DRIVER_NAME).absent_all_citations_dropped) == (1, 1)
    assert at(F.INJURIES_REPORTED).drops == {"not_allowed_value": 1}
    assert at(F.INJURIES_REPORTED).absent_all_citations_dropped == 0
    # The block over two lines: one unattributed drop, and both lines left uncited.
    assert counts.unattributed_drops == {"ambiguous_block": 1}
    for field in (F.OTHER_PARTY_VEHICLE, F.POLICE_REPORT_NUMBER):
        assert at(field).drops == {"uncited_value": 1}
        assert at(field).correct == 1  # the key is absent and so is the parse
    # Every other field the packet states is found with a valid citation.
    assert at(F.LOSS_DATE).found_with_valid_citation == 1
    assert at(F.VEHICLE_MAKE).found_with_valid_citation == 0


def test_a_field_with_one_good_citation_is_found_and_still_counts_its_bad_one() -> None:
    """covers: AC-3. A field is `absent_all_citations_dropped` only when every
    citation dropped; one that survives makes it found, and the bad one still counts."""
    [packet] = dev_packets(1)
    lines = [
        ScriptedLine(ln.name, ln.value, [*ln.cites, Cite(3, 4, "not this text")])
        if ln.name == "loss_date"
        else ln
        for ln in packet_lines(packet)
    ]
    counts = tally([score_packet(packet, recording(packet, scoring_settings(), lines=lines))])

    loss_date = counts.field_counts[F.LOSS_DATE]
    assert (loss_date.correct, loss_date.found_with_valid_citation) == (1, 1)
    assert loss_date.absent_all_citations_dropped == 0
    assert loss_date.drops == {"text_mismatch": 1}


def test_a_repeated_field_counts_its_drops_but_not_as_a_citation_failure() -> None:
    """covers: AC-3. `repeated_field` is a value reason, not a citation reason."""
    [packet] = dev_packets(1)
    lines = packet_lines(packet)
    date_line = next(ln for ln in lines if ln.name == "loss_date")
    assert date_line.cites  # pkt-001 states its date, so the perfect answer cites it
    counts = tally(
        [score_packet(packet, recording(packet, scoring_settings(), lines=[*lines, date_line]))]
    )

    at = counts.field_counts[F.LOSS_DATE]
    assert at.drops == {"repeated_field": 2 * len(date_line.cites)}
    assert (at.missed, at.found_with_valid_citation, at.absent_all_citations_dropped) == (1, 0, 0)


def _demoted(packet: Packet, field: str, *extra: Cite) -> list[ScriptedLine]:
    """The perfect lines with `field` cited on a unit that does not hold its value."""
    lines = packet_lines(packet)
    value = next(ln.value for ln in lines if ln.name == field)
    assert value is not None
    units = _units(packet)
    squeezed = "".join(value.split()).lower()
    other = next(i for i, u in enumerate(units) if squeezed not in "".join(u.split()).lower())
    cite = Cite(other, other + 1, units[other])
    return [replace(ln, cites=[*extra, cite]) if ln.name == field else ln for ln in lines]


def test_a_value_not_in_its_citation_is_counted_per_field_and_not_as_dropped() -> None:
    """covers: spec 0008 AC-10. The drop lands in the field's drops; the field is missed."""
    [packet] = dev_packets(1)
    lines = _demoted(packet, "loss_location")
    counts = tally([score_packet(packet, recording(packet, scoring_settings(), lines=lines))])

    at = counts.field_counts[F.LOSS_LOCATION]
    assert at.drops == {"value_not_in_citation": 1}
    assert (at.missed, at.found_with_valid_citation, at.absent_all_citations_dropped) == (1, 0, 0)


def test_a_failed_citation_beside_a_demoted_one_is_not_all_citations_dropped() -> None:
    """covers: spec 0008 AC-10. One citation failed its check and one passed but did
    not hold the value: the citations did not all drop, so the field is not counted
    as `absent_all_citations_dropped`."""
    [packet] = dev_packets(1)
    lines = _demoted(packet, "loss_location", Cite(3, 4, "not this text"))
    counts = tally([score_packet(packet, recording(packet, scoring_settings(), lines=lines))])

    at = counts.field_counts[F.LOSS_LOCATION]
    assert at.drops == {"text_mismatch": 1, "value_not_in_citation": 1}
    assert (at.missed, at.absent_all_citations_dropped) == (1, 0)


def test_a_new_value_not_in_citation_drop_fails_the_exact_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """covers: spec 0008 AC-10. The drop is in the compared baseline, so one more fails."""
    packets = dev_packets(2)
    p1, _ = packets
    settings = scoring_settings()
    write_perfect(tmp_path, packets, settings)
    _score(packets, tmp_path, update=True)
    capsys.readouterr()
    write_recording(tmp_path, recording(p1, settings, lines=_demoted(p1, "loss_location")))

    assert _score(packets, tmp_path) == 1
    out = capsys.readouterr().out
    assert "  loss_location.drops.value_not_in_citation: 0 -> 1" in out
    assert "  pkt-001 loss_location: correct -> missed" in out


def test_the_committed_recordings_score_equal_to_the_committed_baseline(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """covers: spec 0008 AC-10, spec 0010 AC-36. All 70 dev recordings, the 20
    starter and the 50 hard ones, score with the baseline unchanged, under default
    settings (never the environment), like CI. On intake-v3 (spec 0011 AC-36)
    the drop totals are pinned here; the exact gate pins which fields. The
    amendment of 2026-12-21 (AC-44) turned the seven `value_not_in_citation`
    drops into kept states, so only the three repeated fields drop."""
    packets = dev_packets(DEV_COUNT)
    assert _score(packets, command.RECORDINGS) == 0
    out = capsys.readouterr().out
    assert f"scored {DEV_COUNT}/{DEV_COUNT}, failed 0" in out
    assert "starter packets (scored 20/20):" in out
    assert "hard packets (scored 50/50):" in out
    assert "baseline: equal" in out
    assert "drops by reason:\n  repeated_field: 3\nunattributed drops:\n" in out
    committed = read_baseline(command.RECORDINGS)
    assert committed is not None and committed.scoring_version == SCORING_VERSION


def test_the_scoring_version_marks_the_spec_0011_state_labels() -> None:
    """covers: spec 0011 AC-38 (and spec 0010 AC-31 before it). Version 3 added
    `withheld` and `asserted`; version 4 scores parsed states, so reports across
    the change never compare equal."""
    assert SCORING_VERSION == 4


def test_a_version_2_baseline_still_loads_and_differs_only_in_its_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """covers: spec 0010 AC-31, AC-32. A baseline written before the three new
    counts existed loads with them at 0, so the diff is the version line alone."""
    packets = dev_packets(2)
    write_perfect(tmp_path, packets, scoring_settings())
    _score(packets, tmp_path, update=True)
    path = tmp_path / "baseline.json"
    data = json.loads(path.read_text())
    data["scoring_version"] = 2
    for counts in data["field_counts"].values():
        for key in ("withheld", "asserted", "withheld_after_drop"):
            del counts[key]
    path.write_text(json.dumps(data))
    capsys.readouterr()

    assert _score(packets, tmp_path) == 1
    out = capsys.readouterr().out
    assert out[out.index("baseline: differs") :].splitlines()[:3] == [
        "baseline: differs",
        f"  scoring_version: 2 -> {SCORING_VERSION}",
        "if the change is intended, run: uv run python -m claim_intake.scoring --update-baseline",
    ]


def test_the_report_shows_drops_by_reason_and_unattributed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    [packet] = dev_packets(1)
    settings = scoring_settings()
    write_recording(tmp_path, recording(packet, settings, raw=_integrity_reply(packet)))
    _score([packet], tmp_path, update=True)
    out = capsys.readouterr().out
    assert (
        "drops by reason:\n  all_citations_dropped: 1\n  not_allowed_value: 1\n"
        "  text_mismatch: 1\n  uncited_value: 3"
    ) in out
    assert "unattributed drops:\n  ambiguous_block: 1" in out
    assert "  pkt-001  vehicle_make  missed" in out
    assert out.splitlines()[3] == "starter packets (scored 1/1):"
    for column in ("found_with_valid_citation", "absent_all_citations_dropped", "drops"):
        assert column in out.splitlines()[4]


# --- AC-4: no values in any output ----------------------------------------------------


def _values(packets: Sequence[Packet]) -> set[str]:
    """Every value and surface of every claim, except the one word choice values,
    which are category words a field label can share."""
    found: set[str] = set()
    for packet in packets:
        for claim in packet.documents[0].claims:
            if claim.field not in CHOICE_VALUES:
                found |= {claim.value, claim.surface}
    return found


def test_no_output_carries_a_claim_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(3)
    settings = scoring_settings()
    write_perfect(tmp_path, packets, settings)
    _score(packets, tmp_path, update=True)
    # Then a run with misses and false finds, so the diff lists them.
    p1, p2, _ = packets
    write_recording(tmp_path, recording(p1, settings, raw=_integrity_reply(p1)))
    false_find = _false_find(p2, "injuries_who")
    wrong = [false_find if ln.name == "injuries_who" else ln for ln in _wrong_location(p2)]
    write_recording(tmp_path, recording(p2, settings, lines=wrong))
    assert _score(packets, tmp_path) == 1
    # And the stale path.
    assert _score(packets, tmp_path, extraction_model="claude-other") == 1

    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "baseline: differs" in output
    assert "  pkt-002 loss_location: correct -> wrong_value" in output
    assert "  pkt-002 injuries_who: correct -> false_find" in output
    scripted = {
        ln.value for ln in wrong if ln.name in ("loss_location", "injuries_who") and ln.value
    }
    leaked = sorted(v for v in _values(packets) | scripted | {"Kia Rio"} if v in output)
    assert leaked == []


# --- AC-5: recordings that do not match the code ------------------------------------------


def test_changing_model_and_effort_names_both_and_prints_the_record_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(2)
    write_perfect(tmp_path, packets, scoring_settings())
    _score(packets, tmp_path, update=True)
    capsys.readouterr()

    code = _score(packets, tmp_path, extraction_model="claude-other", extraction_effort="high")

    out = capsys.readouterr().out
    assert code == 1
    assert "  pkt-001: stale, model, effort differs" in out
    assert "  pkt-002: stale, model, effort differs" in out
    assert f"record them with: {RECORD_COMMAND}" in out
    assert "baseline:" not in out
    assert "scored" not in out


def test_max_tokens_is_named_when_it_differs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(1)
    write_perfect(tmp_path, packets, scoring_settings())
    assert _score(packets, tmp_path, extraction_max_tokens=3000) == 1
    assert "pkt-001: stale, max_tokens differs" in capsys.readouterr().out


def test_a_recording_of_other_packet_text_is_stale_by_document_or_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    [packet] = dev_packets(1)
    settings = scoring_settings()
    other = build_packet(0, seed=2027)
    rec = recording(other, settings).model_copy(update={"packet_id": packet.packet_id})
    write_recording(tmp_path, rec)

    assert _score([packet], tmp_path) == 1
    assert "pkt-001: stale, document or request differs" in capsys.readouterr().out


def test_every_readable_difference_is_named_in_order() -> None:
    """covers: AC-5. All four readable fields, `prompt_hash` included."""
    [packet] = dev_packets(1)
    old = recording(packet, scoring_settings()).model_copy(update={"prompt_hash": "0" * 64})
    now = scoring_settings(
        extraction_model="claude-other", extraction_effort="high", extraction_max_tokens=3000
    )
    assert stale_fields(old, now) == ("model", "effort", "max_tokens", "prompt_hash")


def test_a_recording_from_an_older_prompt_is_stale_by_prompt_hash_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """covers: AC-5. Only the stale packet is listed; the current one is not."""
    packets = dev_packets(2)
    settings = scoring_settings()
    write_perfect(tmp_path, packets, settings)
    old = recording(packets[0], settings).model_copy(
        update={"prompt_hash": "0" * 64, "request_fingerprint": "f" * 64}
    )
    write_recording(tmp_path, old)

    assert _score(packets, tmp_path) == 1

    out = capsys.readouterr().out
    assert "recordings do not match the current code (1):" in out
    assert "  pkt-001: stale, prompt_hash differs" in out
    assert "pkt-002" not in out
    assert "no baseline comparison was made" in out


def test_missing_unknown_and_invalid_recordings_each_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(3)
    settings = scoring_settings()
    write_perfect(tmp_path, packets[:1], settings)
    # pkt-002 is missing; pkt-003 has a key the model does not allow.
    bad = json.loads(recording(packets[2], settings).model_dump_json())
    bad["note"] = "Tariq Whitfield said so"
    (tmp_path / "pkt-003.json").write_text(json.dumps(bad))
    stray = recording(packets[0], settings).model_copy(update={"packet_id": "pkt-099"})
    write_recording(tmp_path, stray)

    code = _score(packets, tmp_path)

    out = capsys.readouterr().out
    assert code == 1
    assert "  pkt-002: no recording" in out
    assert "  pkt-003: cannot be read\n    note: Extra inputs are not permitted" in out
    assert "  pkt-099: no dev packet has this id" in out
    assert "Tariq" not in out
    assert "recordings do not match the current code (3)" in out


def test_a_dotenv_in_the_working_folder_does_not_change_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command reads environment variables only, so CI and this machine agree."""
    for name in (
        "ANTHROPIC_API_KEY",
        "EXTRACTION_MODEL",
        "EXTRACTION_EFFORT",
        "EXTRACTION_MAX_TOKENS",
        "EXTRACTION_MAX_ATTEMPTS",
        "ANTHROPIC_MAX_RETRIES",
        "ANTHROPIC_TIMEOUT_SECONDS",
        "MAX_DOCUMENT_CHARS",
    ):
        monkeypatch.delenv(name, raising=False)
    folder = tmp_path / "evals" / "recordings"
    packets = dev_packets(DEV_COUNT)
    write_perfect(folder, packets, scoring_settings())
    (tmp_path / ".env").write_text("EXTRACTION_MODEL=claude-other\nEXTRACTION_EFFORT=high\n")
    monkeypatch.chdir(tmp_path)

    assert command.main(["--update-baseline"]) == 0
    assert command.main([]) == 0
    assert "baseline: equal" in capsys.readouterr().out
    # An exported setting, by contrast, does make the recordings stale.
    monkeypatch.setenv("EXTRACTION_MODEL", "claude-other")
    assert command.main([]) == 1


def test_a_bad_setting_prints_its_name_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("EXTRACTION_EFFORT", "extreme")
    with pytest.raises(SystemExit) as caught:
        command.main([])
    assert caught.value.code == 1
    err = capsys.readouterr().err
    assert "config error: EXTRACTION_EFFORT:" in err
    assert "extreme" not in err


# --- AC-1 and AC-6: the replay outcome and the baseline gate ----------------------------------


def test_a_reply_the_parser_no_longer_reads_is_a_failed_packet_and_fails_the_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(2)
    settings = scoring_settings()
    write_perfect(tmp_path, packets, settings)
    _score(packets, tmp_path, update=True)
    capsys.readouterr()
    # Recorded as succeeded, but today's parser finds no field line in it.
    unreadable = make_reply([{"type": "text", "text": "Here are the fields you asked for."}]).raw
    write_recording(tmp_path, recording(packets[1], settings, raw=unreadable))

    assert _score(packets, tmp_path) == 1
    out = capsys.readouterr().out
    assert "scored 1/2, failed 1: pkt-002 unparseable" in out
    assert "  pkt-002 outcome: succeeded -> unparseable" in out
    assert "  pkt-002 loss_date: correct -> none" in out
    assert "  failed_packets.unparseable: 0 -> 1" in out


def test_a_cut_off_reply_is_scored_as_truncated_never_as_absent_fields() -> None:
    [packet] = dev_packets(1)
    raw = make_reply(reply_content(packet_lines(packet)), stop_reason="max_tokens").raw
    result = score_packet(packet, recording(packet, scoring_settings(), raw=raw))
    assert (result.outcome, result.labels) == (RunOutcome.TRUNCATED, {})


def test_two_packets_trading_labels_fail_with_equal_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(2)
    p1, p2 = packets
    settings = scoring_settings()

    write_recording(tmp_path, recording(p1, settings, lines=_wrong_location(p1)))
    write_recording(tmp_path, recording(p2, settings))
    _score(packets, tmp_path, update=True)
    capsys.readouterr()
    write_recording(tmp_path, recording(p1, settings))
    write_recording(tmp_path, recording(p2, settings, lines=_wrong_location(p2)))

    assert _score(packets, tmp_path) == 1
    out = capsys.readouterr().out
    assert "  pkt-001 loss_location: wrong_value -> correct" in out
    assert "  pkt-002 loss_location: correct -> wrong_value" in out
    assert "count changes" not in out


def test_false_finds_are_listed_first_then_count_changes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(3)
    p1, _, p3 = packets
    settings = scoring_settings()
    write_perfect(tmp_path, packets, settings)
    _score(packets, tmp_path, update=True)
    capsys.readouterr()
    # pkt-001 misses its date; pkt-003 gives a driver its document never names.
    write_recording(
        tmp_path, recording(p1, settings, lines=with_value(packet_lines(p1), "loss_date", None))
    )
    found_driver = [
        _false_find(p3, "driver_name") if ln.name == "driver_name" else ln
        for ln in packet_lines(p3)
    ]
    write_recording(tmp_path, recording(p3, settings, lines=found_driver))

    assert _score(packets, tmp_path) == 1
    out = capsys.readouterr().out
    diff = out[out.index("baseline: differs") :].splitlines()
    assert diff[1] == "  pkt-003 driver_name: correct -> false_find"
    assert diff[2] == "  pkt-001 loss_date: correct -> missed"
    assert diff[3] == "count changes:"
    assert "  loss_date.correct: 3 -> 2" in diff
    assert "  loss_date.missed: 0 -> 1" in diff
    assert "  driver_name.false_find: 0 -> 1" in diff


def test_a_new_scoring_version_fails_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(1)
    write_perfect(tmp_path, packets, scoring_settings())
    _score(packets, tmp_path, update=True)
    monkeypatch.setattr("claim_intake.scoring.score.SCORING_VERSION", SCORING_VERSION + 1)
    assert _score(packets, tmp_path) == 1
    assert f"scoring_version: {SCORING_VERSION} -> {SCORING_VERSION + 1}" in capsys.readouterr().out


def test_a_count_edited_by_hand_in_the_baseline_fails_the_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """covers: AC-6. Labels equal, one count differs: still exit 1."""
    packets = dev_packets(2)
    write_perfect(tmp_path, packets, scoring_settings())
    _score(packets, tmp_path, update=True)
    path = tmp_path / "baseline.json"
    data = json.loads(path.read_text())
    data["field_counts"]["loss_date"]["correct"] = 1
    path.write_text(json.dumps(data))
    capsys.readouterr()

    assert _score(packets, tmp_path) == 1

    out = capsys.readouterr().out
    diff = out[out.index("baseline: differs") :].splitlines()
    assert diff[1:3] == ["count changes:", "  loss_date.correct: 1 -> 2"]


def test_a_packet_gone_from_the_run_shows_as_none_and_changes_the_packet_count() -> None:
    """covers: AC-6. A packet the baseline holds but this run lacks is a change."""
    settings = scoring_settings()
    results = [score_packet(p, recording(p, settings)) for p in dev_packets(3)]

    diff = compare(make_baseline(results[:2]), make_baseline(results))

    assert diff.counts[0] == CountChange("packets", 3, 2)
    assert CountChange("loss_date.correct", 3, 2) in diff.counts
    assert LabelChange("pkt-003", None, "succeeded", None) in diff.labels
    assert LabelChange("pkt-003", F.LOSS_DATE, "correct", None) in diff.labels
    assert "  pkt-003 outcome: succeeded -> none" in diff_text(diff)


def test_drop_counts_by_field_and_unattributed_are_compared_too() -> None:
    """covers: AC-6. Every count in the baseline is gated, drops included."""
    [packet] = dev_packets(1)
    settings = scoring_settings()
    before = make_baseline([score_packet(packet, recording(packet, settings))])
    now = make_baseline(
        [score_packet(packet, recording(packet, settings, raw=_integrity_reply(packet)))]
    )

    names = {c.name: (c.before, c.after) for c in compare(now, before).counts}

    assert names["vehicle_make.drops.uncited_value"] == (0, 1)
    assert names["driver_name.drops.text_mismatch"] == (0, 1)
    assert names["unattributed_drops.ambiguous_block"] == (0, 1)


def test_an_invalid_baseline_fails_naming_locations_never_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """covers: AC-4, AC-6. A broken baseline is an error, not an equal result."""
    packets = dev_packets(1)
    write_perfect(tmp_path, packets, scoring_settings())
    _score(packets, tmp_path, update=True)
    path = tmp_path / "baseline.json"
    data = json.loads(path.read_text())
    data["packet_results"]["pkt-001"]["fields"]["loss_date"] = "Tariq Whitfield"
    path.write_text(json.dumps(data))
    capsys.readouterr()

    assert _score(packets, tmp_path) == 1

    out = capsys.readouterr().out
    assert "baseline.json cannot be read:\n  packet_results.pkt-001.fields.loss_date: " in out
    assert "Tariq" not in out
    assert "baseline: equal" not in out


def test_a_missing_baseline_fails_after_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(1)
    write_perfect(tmp_path, packets, scoring_settings())
    assert _score(packets, tmp_path) == 1
    out = capsys.readouterr().out
    assert out.index("scored 1/1") < out.index("no baseline.json: run")
    assert "--update-baseline" in out


# --- spec 0010: unsettled keys ------------------------------------------------------------


def _unsettled(packet: Packet, field: FieldName, status: EvidenceStatus) -> Packet:
    """The packet with one found key turned unsettled, as a hard packet's key holds it."""
    expected = [
        e.model_copy(update={"status": status, "value": None, "evidence": []})
        if e.field is field
        else e
        for e in packet.expected
    ]
    return packet.model_copy(update={"expected": expected})


def test_unsettled_keys_score_withheld_or_asserted_through_the_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """covers: spec 0010 AC-23, AC-24, AC-25. The command scores the three statuses
    instead of stopping, and writes the labels to the baseline."""
    settings = scoring_settings()
    p1, p2, p3 = dev_packets(3)
    conflicting = _unsettled(p1, F.LOSS_DATE, EvidenceStatus.CONFLICTING)
    ambiguous = _unsettled(p2, F.LOSS_DATE, EvidenceStatus.AMBIGUOUS)
    unreadable = _unsettled(p3, F.LOSS_DATE, EvidenceStatus.UNREADABLE)
    write_perfect(tmp_path, [p1, p2], settings)  # each states the date it was given
    write_recording(
        tmp_path, recording(p3, settings, lines=with_value(packet_lines(p3), "loss_date", None))
    )

    assert _score([conflicting, ambiguous, unreadable], tmp_path, update=True) == 0
    baseline = read_baseline(tmp_path)
    assert baseline is not None
    labels = [baseline.packet_results[p].fields[F.LOSS_DATE] for p in ("pkt-001", "pkt-002")]
    assert labels == [Label.ASSERTED, Label.ASSERTED]
    assert baseline.packet_results["pkt-003"].fields[F.LOSS_DATE] is Label.WITHHELD
    counts = baseline.field_counts[F.LOSS_DATE]
    assert (counts.withheld, counts.asserted) == (1, 2)
    assert (counts.correct, counts.missed, counts.wrong_value, counts.false_find) == (0, 0, 0, 0)


def test_unsettled_labels_are_outside_the_accuracy_rate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """covers: spec 0010 AC-26. Two correct and one asserted is 2/2, not 2/3."""
    settings = scoring_settings()
    p1, p2, p3 = dev_packets(3)
    write_perfect(tmp_path, [p1, p2, p3], settings)
    packets = [p1, p2, _unsettled(p3, F.LOSS_DATE, EvidenceStatus.CONFLICTING)]

    assert _score(packets, tmp_path, update=True) == 0
    out = capsys.readouterr().out
    row = next(line for line in out.splitlines() if line.startswith("loss_date "))
    # correct, wrong_value, missed, false_find, false_state, withheld, asserted,
    # state_correct, wrong_state, accuracy
    assert row.split()[1:11] == ["2", "0", "0", "0", "0", "0", "1", "0", "0", "2/2"]


def test_a_value_the_parser_dropped_counts_as_withheld_after_drop() -> None:
    """covers: spec 0010 AC-27. A value the model wrote and the parser threw away
    is `withheld_after_drop`; a field the model left `absent` is not."""
    settings = scoring_settings()
    p1, p2 = dev_packets(2)
    dropped = _unsettled(p1, F.LOSS_LOCATION, EvidenceStatus.AMBIGUOUS)
    left_absent = _unsettled(p2, F.LOSS_LOCATION, EvidenceStatus.AMBIGUOUS)
    results = [
        score_packet(dropped, recording(p1, settings, lines=_demoted(p1, "loss_location"))),
        score_packet(
            left_absent,
            recording(p2, settings, lines=with_value(packet_lines(p2), "loss_location", None)),
        ),
    ]
    counts = tally(results).field_counts[F.LOSS_LOCATION]
    assert (counts.withheld, counts.withheld_after_drop) == (2, 1)
    assert counts.drops["value_not_in_citation"] == 1


def test_a_new_withheld_after_drop_fails_the_exact_gate() -> None:
    """covers: spec 0010 AC-27, AC-31. The new count is gated like every other."""
    settings = scoring_settings()
    [p1] = dev_packets(1)
    key = _unsettled(p1, F.LOSS_LOCATION, EvidenceStatus.AMBIGUOUS)
    absent = with_value(packet_lines(p1), "loss_location", None)
    before = make_baseline([score_packet(key, recording(p1, settings, lines=absent))])
    now = make_baseline(
        [score_packet(key, recording(p1, settings, lines=_demoted(p1, "loss_location")))]
    )
    names = {c.name: (c.before, c.after) for c in compare(now, before).counts}
    assert names["loss_location.withheld_after_drop"] == (0, 1)


# --- AC-7: updating the baseline ------------------------------------------------------------


def test_update_refuses_and_writes_nothing_when_a_recording_is_stale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(2)
    write_perfect(tmp_path, packets, scoring_settings())
    assert _score(packets, tmp_path, update=True) == 0
    before = (tmp_path / "baseline.json").read_bytes()
    capsys.readouterr()

    assert _score(packets, tmp_path, update=True, extraction_effort="low") == 1
    assert (tmp_path / "baseline.json").read_bytes() == before
    assert "baseline.json not written" in capsys.readouterr().out


def test_update_after_an_intended_change_makes_the_gate_pass_again(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """covers: AC-6, AC-7. Fail on the change, accept it with the flag, then equal."""
    packets = dev_packets(2)
    p1, _ = packets
    settings = scoring_settings()
    write_perfect(tmp_path, packets, settings)
    _score(packets, tmp_path, update=True)
    write_recording(
        tmp_path, recording(p1, settings, lines=with_value(packet_lines(p1), "loss_date", None))
    )

    assert _score(packets, tmp_path) == 1
    assert _score(packets, tmp_path, update=True) == 0
    capsys.readouterr()
    assert _score(packets, tmp_path) == 0

    assert "baseline: equal" in capsys.readouterr().out
    baseline = read_baseline(tmp_path)
    assert baseline is not None
    assert baseline.packet_results["pkt-001"].fields[F.LOSS_DATE] is Label.MISSED


def test_a_packet_with_more_than_one_document_is_refused() -> None:
    """The scorer cuts units from one document, as every dev packet has today."""
    [packet] = dev_packets(1)
    two = packet.model_copy(update={"documents": [*packet.documents, *packet.documents]})
    with pytest.raises(ValueError, match="pkt-001 has 2 documents, expected 1"):
        packet_units(two)


def test_update_without_any_baseline_writes_counts_from_the_same_labels(tmp_path: Path) -> None:
    packets = dev_packets(2)
    p1, _ = packets
    settings = scoring_settings()
    write_perfect(tmp_path, packets, settings)
    write_recording(
        tmp_path, recording(p1, settings, lines=with_value(packet_lines(p1), "loss_date", None))
    )
    assert _score(packets, tmp_path, update=True) == 0

    baseline = read_baseline(tmp_path)
    assert baseline is not None
    assert baseline.scoring_version == SCORING_VERSION
    assert baseline.packets == 2
    labels = [e.fields[F.LOSS_DATE] for e in baseline.packet_results.values()]
    counts = baseline.field_counts[F.LOSS_DATE]
    assert (counts.correct, counts.missed) == (
        labels.count("correct"),  # type: ignore[arg-type]
        labels.count("missed"),  # type: ignore[arg-type]
    )
    assert (counts.correct, counts.missed) == (1, 1)

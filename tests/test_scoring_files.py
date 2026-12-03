"""Recording and baseline files: validation, byte stable writes, safe errors (spec 0006)."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from claim_intake.db.states import RunOutcome
from claim_intake.scoring.files import (
    BadFile,
    BaselineError,
    Recording,
    baseline_bytes,
    read_baseline,
    read_recordings,
    write_baseline,
    write_recording,
)
from claim_intake.scoring.score import make_baseline, score_packet
from scoring_helpers import dev_packets, recording, scoring_settings


def test_a_recording_round_trips_byte_stable(tmp_path: Path) -> None:
    [packet] = dev_packets(1)
    rec = recording(packet, scoring_settings())
    path = write_recording(tmp_path, rec)
    first = path.read_bytes()

    assert path.name == "pkt-001.json"
    assert read_recordings(tmp_path) == {"pkt-001": rec}
    write_recording(tmp_path, rec)
    assert path.read_bytes() == first
    assert first.endswith(b"\n")
    # The atomic write leaves no temp file behind.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pkt-001.json"]


@pytest.mark.parametrize(
    ("outcome", "raw", "message"),
    [
        (RunOutcome.SUCCEEDED, None, "raw_reply is set exactly"),
        (RunOutcome.REFUSED, {"content": []}, "raw_reply is set exactly"),
        (RunOutcome.API_ERROR, None, "api_error is never recorded"),
    ],
)
def test_raw_reply_is_set_exactly_when_the_outcome_succeeded(
    outcome: RunOutcome, raw: dict[str, object] | None, message: str
) -> None:
    [packet] = dev_packets(1)
    data = recording(packet, scoring_settings()).model_dump()
    data.update(outcome=outcome, raw_reply=raw)
    with pytest.raises(ValidationError, match=message):
        Recording.model_validate(data)


def test_attempts_cannot_exceed_max_attempts() -> None:
    [packet] = dev_packets(1)
    data = recording(packet, scoring_settings()).model_dump()
    data.update(attempts=3, max_attempts=2)
    with pytest.raises(ValidationError, match="attempts is more than max_attempts"):
        Recording.model_validate(data)


def test_a_bad_file_names_the_location_never_the_input(tmp_path: Path) -> None:
    [packet] = dev_packets(1)
    data = json.loads(recording(packet, scoring_settings()).model_dump_json())
    secret_text = "Tariq Whitfield wrote this"
    data["unexpected"] = secret_text
    data["request_fingerprint"] = secret_text
    (tmp_path / "pkt-001.json").write_text(json.dumps(data))
    (tmp_path / "pkt-002.json").write_text("{ not json " + secret_text)

    found = read_recordings(tmp_path)

    bad_1, bad_2 = found["pkt-001"], found["pkt-002"]
    assert isinstance(bad_1, BadFile) and isinstance(bad_2, BadFile)
    assert {p.split(":")[0] for p in bad_1.problems} == {"unexpected", "request_fingerprint"}
    assert bad_2.problems and bad_2.problems[0].startswith("(file): Invalid JSON")
    for problem in (*bad_1.problems, *bad_2.problems):
        assert "Tariq" not in problem


def test_a_recording_whose_id_is_not_its_file_name_is_bad(tmp_path: Path) -> None:
    [packet] = dev_packets(1)
    rec = recording(packet, scoring_settings())
    (tmp_path / "pkt-002.json").write_text(rec.model_dump_json())
    assert read_recordings(tmp_path) == {
        "pkt-002": BadFile("pkt-002.json", ("packet_id: does not match the file name",))
    }


def test_only_packet_files_are_read_as_recordings(tmp_path: Path) -> None:
    (tmp_path / "baseline.json").write_text("{}")
    (tmp_path / ".pkt-001.json.tmp").write_text("{}")
    assert read_recordings(tmp_path) == {}


def test_the_baseline_is_byte_stable_in_its_fixed_order(tmp_path: Path) -> None:
    settings = scoring_settings()
    packets = dev_packets(3)
    results = [score_packet(p, recording(p, settings)) for p in packets]
    baseline = make_baseline(results)
    # The same results in another order make the same bytes.
    shuffled = make_baseline(list(reversed(results)))

    path = write_baseline(tmp_path, baseline)
    assert path.read_bytes() == baseline_bytes(shuffled)
    assert read_baseline(tmp_path) == baseline
    data = json.loads(path.read_bytes())
    assert list(data["packet_results"]) == ["pkt-001", "pkt-002", "pkt-003"]
    assert list(data["field_counts"])[:2] == ["policy_number", "reporter_name"]
    assert list(data["failed_packets"]) == ["refused", "truncated", "unparseable"]


def test_a_missing_baseline_is_none_and_a_bad_one_names_locations(tmp_path: Path) -> None:
    assert read_baseline(tmp_path) is None
    (tmp_path / "baseline.json").write_text(json.dumps({"scoring_version": "x"}))
    with pytest.raises(BaselineError) as caught:
        read_baseline(tmp_path)
    assert "scoring_version: Input should be a valid integer" in caught.value.problems[0]

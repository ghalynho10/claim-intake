"""The recorder on the fake client (spec 0006, AC-8, AC-9). Nothing here is paid."""

import secrets
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest

from claim_intake.config import ExtractionSettings
from claim_intake.db.states import RunOutcome
from claim_intake.fields import CHOICE_VALUES
from claim_intake.generator.models import Packet
from claim_intake.generator.pipeline import DEV_COUNT
from claim_intake.llm.anthropic_client import AnthropicModelClient
from claim_intake.llm.client import ModelCallError, ModelReply
from claim_intake.llm.fake import FakeModelClient, make_reply, scripted_reply
from claim_intake.scoring import __main__ as command
from claim_intake.scoring.files import Recording, read_recordings, write_recording
from claim_intake.scoring.record import RecordArgs, run_record, worst_case
from claim_intake.scoring.score import check_recordings
from intake_helpers import packet_lines
from scoring_helpers import dev_packets, recording, scoring_settings

TODAY = date(2026, 12, 3)
COUNTED = 1000


class Counter:
    """A free `count_tokens` stand in that remembers how often it was asked."""

    def __init__(self, error: ModelCallError | None = None) -> None:
        self.calls = 0
        self.error = error

    def __call__(self, units: Sequence[str]) -> int:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return COUNTED


def _good(packet: Packet) -> ModelReply:
    return scripted_reply(packet_lines(packet))


def _cut_off(packet: Packet) -> ModelReply:
    return scripted_reply(packet_lines(packet), stop_reason="max_tokens")


def _unreadable() -> ModelReply:
    return make_reply([{"type": "text", "text": "No fields here."}])


def _run(
    packets: Sequence[Packet],
    folder: Path,
    client: FakeModelClient,
    args: RecordArgs,
    *,
    settings: ExtractionSettings | None = None,
    counter: Counter | None = None,
) -> int:
    return run_record(
        packets,
        folder,
        settings or scoring_settings(),
        client,
        counter or Counter(),
        args,
        today=TODAY,
    )


def _recordings(folder: Path) -> dict[str, Recording]:
    found = read_recordings(folder)
    assert all(isinstance(r, Recording) for r in found.values())
    return {pid: r for pid, r in found.items() if isinstance(r, Recording)}


# --- AC-8: selection and the estimate ------------------------------------------------


def test_without_yes_it_prints_the_worst_case_and_calls_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(3)
    client = FakeModelClient([])
    counter = Counter()

    assert _run(packets, tmp_path, client, RecordArgs(every=True), counter=counter) == 0

    out = capsys.readouterr().out
    # 3 packets x 2 attempts x (0 SDK retries + 1); output at max_tokens 2000.
    assert (
        "worst case for 3 packet(s): 6 model calls, 6000 input tokens, 12000 output tokens, "
        "$0.13 (claude-sonnet-5-5 at $2 in and $10 out per million tokens)"
    ) in out
    assert "counted input tokens for one call per packet: 3000" in out
    assert "nothing sent: add --yes" in out
    assert (client.calls, counter.calls) == (0, 3)
    assert list(tmp_path.iterdir()) == []


def test_the_worst_case_counts_sdk_retries_and_knows_no_other_price() -> None:
    estimate = worst_case(scoring_settings(anthropic_max_retries=2), [1500, 500])
    assert (estimate.calls, estimate.input_tokens, estimate.output_tokens) == (12, 12000, 24000)
    assert worst_case(scoring_settings(extraction_model="claude-other"), [1]).dollars is None


def test_a_model_without_a_price_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = scoring_settings(extraction_model="claude-other")
    _run(dev_packets(1), tmp_path, FakeModelClient([]), RecordArgs(every=True), settings=settings)
    assert "price unknown for model claude-other" in capsys.readouterr().out


def test_all_skips_current_recordings_including_a_failed_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(3)
    settings = scoring_settings()
    write_recording(tmp_path, recording(packets[0], settings))
    write_recording(tmp_path, recording(packets[1], settings, outcome=RunOutcome.REFUSED))
    client = FakeModelClient([_good(packets[2])])
    counter = Counter()

    code = _run(packets, tmp_path, client, RecordArgs(every=True, yes=True), counter=counter)

    assert code == 0
    assert (client.calls, counter.calls) == (1, 1)
    assert "selected: pkt-003" in capsys.readouterr().out
    assert _recordings(tmp_path)["pkt-002"].outcome is RunOutcome.REFUSED


def test_a_stale_or_unreadable_recording_is_selected(tmp_path: Path) -> None:
    packets = dev_packets(2)
    old = scoring_settings(extraction_effort="low")
    write_recording(tmp_path, recording(packets[0], old))
    (tmp_path / "pkt-002.json").write_text("{}")
    client = FakeModelClient([_good(packets[0]), _good(packets[1])])

    assert _run(packets, tmp_path, client, RecordArgs(every=True, yes=True)) == 0
    assert client.calls == 2
    assert check_recordings(packets, read_recordings(tmp_path), scoring_settings()) == []


def test_packet_on_a_current_recording_calls_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(2)
    write_recording(tmp_path, recording(packets[0], scoring_settings()))
    client = FakeModelClient([])
    counter = Counter()

    code = _run(packets, tmp_path, client, RecordArgs(ids=("pkt-001",), yes=True), counter=counter)

    assert code == 0
    assert (client.calls, counter.calls) == (0, 0)
    assert "nothing to record" in capsys.readouterr().out


def test_force_records_every_packet_even_when_current(tmp_path: Path) -> None:
    packets = dev_packets(2)
    settings = scoring_settings()
    for packet in packets:
        write_recording(tmp_path, recording(packet, settings, outcome=RunOutcome.REFUSED))
    client = FakeModelClient([_good(p) for p in packets])

    assert _run(packets, tmp_path, client, RecordArgs(force=True, yes=True)) == 0
    assert client.calls == 2
    assert {r.outcome for r in _recordings(tmp_path).values()} == {RunOutcome.SUCCEEDED}


def test_packet_records_only_the_named_stale_packet_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """covers: AC-8. Every packet is missing here, but only the named one is
    estimated and called, and a repeated id is called once."""
    packets = dev_packets(3)
    client = FakeModelClient([_good(packets[1])])
    counter = Counter()

    args = RecordArgs(ids=("pkt-002", "pkt-002"), yes=True)
    assert _run(packets, tmp_path, client, args, counter=counter) == 0

    assert (client.calls, counter.calls) == (1, 1)
    assert sorted(_recordings(tmp_path)) == ["pkt-002"]
    out = capsys.readouterr().out
    assert "worst case for 1 packet(s)" in out
    assert "selected: pkt-002\n" in out


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (RecordArgs(ids=("pkt-001",), force=True), "does not go with --packet"),
        (RecordArgs(ids=("pkt-001", "pkt-404")), "unknown packet id(s): pkt-404"),
    ],
)
def test_bad_selections_exit_1_before_any_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], args: RecordArgs, message: str
) -> None:
    client = FakeModelClient([])
    counter = Counter()
    assert _run(dev_packets(2), tmp_path, client, args, counter=counter) == 1
    assert message in capsys.readouterr().out
    assert (client.calls, counter.calls) == (0, 0)


# --- AC-8: the attempt loop ------------------------------------------------------------


def test_a_truncated_then_succeeded_packet_writes_attempts_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    [packet] = dev_packets(1)
    settings = scoring_settings()
    second = _good(packet)
    client = FakeModelClient([_cut_off(packet), second])

    assert _run([packet], tmp_path, client, RecordArgs(every=True, yes=True)) == 0

    rec = _recordings(tmp_path)["pkt-001"]
    assert (rec.outcome, rec.attempts, rec.max_attempts) == (RunOutcome.SUCCEEDED, 2, 2)
    assert rec.raw_reply == second.raw
    assert (rec.model, rec.effort, rec.max_tokens) == (settings.extraction_model, "medium", 2000)
    assert rec.recorded_on == TODAY
    # Fresh from the recorder means current for the scorer.
    assert check_recordings([packet], read_recordings(tmp_path), settings) == []
    # Tokens are summed over both attempts (1000 in and 500 out each in the fake).
    assert "pkt-001: succeeded, 2 attempt(s), 2000 input and 1000 output tokens" in (
        capsys.readouterr().out
    )


def test_a_reply_that_stays_unparseable_is_recorded_as_failed(tmp_path: Path) -> None:
    [packet] = dev_packets(1)
    client = FakeModelClient([_unreadable(), _unreadable()])

    assert _run([packet], tmp_path, client, RecordArgs(every=True, yes=True)) == 0
    rec = _recordings(tmp_path)["pkt-001"]
    assert (rec.outcome, rec.attempts, rec.raw_reply) == (RunOutcome.UNPARSEABLE, 2, None)


def test_a_reply_cut_off_on_every_attempt_is_recorded_as_truncated(tmp_path: Path) -> None:
    """covers: AC-8, AC-9. Retries follow `extraction_max_attempts`, then a failed recording."""
    [packet] = dev_packets(1)
    settings = scoring_settings(extraction_max_attempts=3)
    client = FakeModelClient([_cut_off(packet)] * 3)

    assert (
        _run([packet], tmp_path, client, RecordArgs(every=True, yes=True), settings=settings) == 0
    )

    assert client.calls == 3
    rec = _recordings(tmp_path)["pkt-001"]
    assert (rec.outcome, rec.attempts, rec.max_attempts, rec.raw_reply) == (
        RunOutcome.TRUNCATED,
        3,
        3,
        None,
    )
    # Still current for the scorer, which then reports it as a failed packet.
    assert check_recordings([packet], read_recordings(tmp_path), settings) == []


def test_a_mixed_run_of_bad_replies_stops_at_the_first_success(tmp_path: Path) -> None:
    """covers: AC-8. Cut off, then unparseable, then good: three attempts, one success."""
    [packet] = dev_packets(1)
    settings = scoring_settings(extraction_max_attempts=3)
    good = _good(packet)
    client = FakeModelClient([_cut_off(packet), _unreadable(), good])

    assert (
        _run([packet], tmp_path, client, RecordArgs(every=True, yes=True), settings=settings) == 0
    )

    rec = _recordings(tmp_path)["pkt-001"]
    assert (rec.outcome, rec.attempts, rec.raw_reply) == (RunOutcome.SUCCEEDED, 3, good.raw)


# --- AC-9: refusals and API errors -----------------------------------------------------


def test_an_api_error_on_a_retry_writes_nothing_for_that_packet(tmp_path: Path) -> None:
    """covers: AC-9. The cut off first attempt is not written either."""
    [packet] = dev_packets(1)
    client = FakeModelClient([_cut_off(packet), ModelCallError("APITimeoutError")])

    assert _run([packet], tmp_path, client, RecordArgs(every=True, yes=True)) == 1

    assert client.calls == 2
    assert read_recordings(tmp_path) == {}
    assert list(tmp_path.iterdir()) == []


def test_a_refusal_is_written_at_once_with_no_reply(tmp_path: Path) -> None:
    [packet] = dev_packets(1)
    client = FakeModelClient([make_reply([], stop_reason="refusal")])

    assert _run([packet], tmp_path, client, RecordArgs(every=True, yes=True)) == 0
    rec = _recordings(tmp_path)["pkt-001"]
    assert (rec.outcome, rec.attempts, rec.raw_reply) == (RunOutcome.REFUSED, 1, None)
    assert client.calls == 1


def test_an_api_error_writes_nothing_for_it_and_stops_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(3)
    client = FakeModelClient(
        [_good(packets[0]), ModelCallError("OverloadedError", "req_1"), _good(packets[2])]
    )

    assert _run(packets, tmp_path, client, RecordArgs(every=True, yes=True)) == 1

    assert client.calls == 2
    assert sorted(_recordings(tmp_path)) == ["pkt-001"]
    out = capsys.readouterr().out
    assert "pkt-002: API error OverloadedError (request req_1)" in out
    assert "no later packet is called" in out


def test_a_count_tokens_error_sends_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = FakeModelClient([])
    counter = Counter(ModelCallError("AuthenticationError", "req_c"))
    code = _run(dev_packets(1), tmp_path, client, RecordArgs(every=True, yes=True), counter=counter)
    assert code == 1
    assert client.calls == 0
    assert "count_tokens failed (AuthenticationError). Nothing sent." in capsys.readouterr().out


def test_record_output_carries_no_claim_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packets = dev_packets(2)
    client = FakeModelClient([_good(packets[0]), ModelCallError("APITimeoutError")])
    _run(packets, tmp_path, client, RecordArgs(every=True, yes=True))
    out = capsys.readouterr().out
    values = {
        text
        for packet in packets
        for claim in packet.documents[0].claims
        if claim.field not in CHOICE_VALUES
        for text in (claim.value, claim.surface)
    }
    assert sorted(v for v in values if v in out) == []


# --- the command line ---------------------------------------------------------------------


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ANTHROPIC_API_KEY", "EXTRACTION_MODEL", "EXTRACTION_EFFORT"):
        monkeypatch.delenv(name, raising=False)


def test_record_without_a_key_exits_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_env(monkeypatch)
    assert command.main(["record", "--all"]) == 1
    assert "record needs ANTHROPIC_API_KEY" in capsys.readouterr().out


def test_record_needs_a_selection(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_env(monkeypatch)
    assert command.main(["record"]) == 1
    assert "record needs --packet ID, --all or --force" in capsys.readouterr().out


def test_record_force_with_packet_exits_1_through_the_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With a random key the client is built, but nothing is called: the
    selection is refused first."""
    _clear_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", secrets.token_hex(8))
    monkeypatch.chdir(tmp_path)
    assert command.main(["record", "--force", "--packet", "pkt-001", "--yes"]) == 1
    assert "does not go with --packet" in capsys.readouterr().out


def test_the_record_command_passes_its_flags_every_dev_packet_and_todays_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """covers: AC-8. `recorded_on` is the local date at run time, read once;
    a fixed date stands in for the clock."""
    _clear_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", secrets.token_hex(8))
    seen: dict[str, object] = {}

    def fake_run_record(
        packets: Sequence[Packet],
        folder: Path,
        settings: ExtractionSettings,
        client: AnthropicModelClient,
        count_tokens: object,
        args: RecordArgs,
        *,
        today: date,
    ) -> int:
        seen.update(
            ids=[p.packet_id for p in packets],
            folder=folder,
            client=client,
            count_tokens=count_tokens,
            args=args,
            today=today,
        )
        return 0

    class FixedDate(date):
        @classmethod
        def today(cls) -> "FixedDate":
            return cls(2027, 1, 2)

    monkeypatch.setattr(command, "run_record", fake_run_record)
    monkeypatch.setattr(command, "date", FixedDate)

    assert command.main(["record", "--packet", "pkt-003", "--packet", "pkt-007", "--yes"]) == 0

    assert seen["ids"] == [f"pkt-{i:03d}" for i in range(1, DEV_COUNT + 1)]
    assert seen["folder"] == Path("tests/fixtures/recordings")
    assert seen["args"] == RecordArgs(ids=("pkt-003", "pkt-007"), yes=True)
    assert seen["today"] == date(2027, 1, 2)
    client = seen["client"]
    assert isinstance(client, AnthropicModelClient)
    assert seen["count_tokens"] == client.count_input_tokens


def test_update_baseline_does_not_go_with_record(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        command.main(["--update-baseline", "record", "--all"])
    assert caught.value.code == 2
    assert "--update-baseline does not go with record" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["record", "--force", "--packet", "pkt-001", "--yes"],
        ["record", "--packet", "pkt-404", "--yes"],
    ],
)
def test_the_record_command_never_prints_the_api_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    """covers: AC-4. Both refusals come after the client is built with the key."""
    _clear_env(monkeypatch)
    key = secrets.token_hex(8)
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    monkeypatch.chdir(tmp_path)

    assert command.main(argv) == 1

    captured = capsys.readouterr()
    assert key not in captured.out + captured.err

"""The command line, the file set it writes, and the committed digest
(spec 0003, AC-1, AC-6, AC-8, AC-9).

The command runs in a separate Python process with a different hash seed, so
the digest it produces also proves two processes give identical packets.
"""

import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from claim_intake.generator.__main__ import run
from claim_intake.generator.families.base import Line
from claim_intake.generator.io import dataset_digest, packet_hash, read_packet
from claim_intake.generator.models import Packet
from claim_intake.generator.pipeline import DEV_COUNT, DEV_SEED, generate_dataset
from claim_intake.generator.verify import PacketVerificationError

# The SHA 256 of the 20 dev packets' bytes on Python 3.12. A deliberate change
# to the generator means: copy the new digest here, then re read by hand only
# the packets whose hash changed (spec 0003, AC-1 and AC-10).
DEV_DIGEST = "c3ccbc069e55e9c5b937ef3e83f7fd2a6876f40e178fef94d7bfc2344af807a6"
# The SHA 256 of all 70 packets (the 20 starter and the 50 hard ones, spec 0010
# AC-3). The same rule: change it only on purpose, then re read by hand the
# packets whose hash changed.
FULL_DIGEST = "72c5ce912d9545c50f8be91b4acbb7a6724d6a2438652679f90b5075692fead5"
FULL_COUNT = 70


@pytest.fixture(scope="module")
def dev_set() -> list[Packet]:
    return generate_dataset(DEV_SEED, 20)


@pytest.fixture(scope="module")
def full_set() -> list[Packet]:
    """What the command writes by default: `DEV_COUNT` packets."""
    return generate_dataset(DEV_SEED, DEV_COUNT)


def test_the_dev_set_holds_seventy_packets() -> None:
    """covers: spec 0010 AC-1."""
    assert DEV_COUNT == FULL_COUNT == 70


def _command(out: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONHASHSEED": "1234"}
    return subprocess.run(
        [sys.executable, "-m", "claim_intake.generator", "--out", str(out), *extra],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_dev_set_digest_is_pinned(dev_set: list[Packet]) -> None:
    digest = dataset_digest(dev_set)
    assert digest == DEV_DIGEST, (
        f"dev set bytes changed on Python {platform.python_version()}: new digest {digest}. "
        "If the change is deliberate, copy it into DEV_DIGEST and re read the packets "
        "whose hash changed."
    )


def test_full_set_digest_is_pinned_in_process_and_by_the_command(tmp_path: Path) -> None:
    """covers: spec 0010 AC-3. The command builds the 70 in another process, with
    another hash seed, and its files give the same digest."""
    digest = dataset_digest(generate_dataset(DEV_SEED, FULL_COUNT))
    assert digest == FULL_DIGEST, (
        f"full set bytes changed on Python {platform.python_version()}: new digest {digest}. "
        "If the change is deliberate, copy it into FULL_DIGEST and re read the packets "
        "whose hash changed."
    )
    out = tmp_path / "full"
    result = _command(out, "--count", str(FULL_COUNT))
    assert result.returncode == 0, result.stderr
    from_disk = [read_packet(path) for path in sorted(out.glob("pkt-*.json"))]
    assert len(from_disk) == FULL_COUNT
    assert dataset_digest(from_disk) == FULL_DIGEST


def test_command_writes_dev_count_files_equal_to_the_in_process_set(
    tmp_path: Path, full_set: list[Packet]
) -> None:
    out = tmp_path / "dev"
    result = _command(out)
    assert result.returncode == 0, result.stderr
    paths = sorted(out.glob("pkt-*.json"))
    assert [p.name for p in paths] == [f"pkt-{n:03d}.json" for n in range(1, DEV_COUNT + 1)]
    from_disk = [read_packet(p) for p in paths]
    assert from_disk == full_set
    assert dataset_digest(from_disk) == dataset_digest(full_set)
    assert [packet_hash(p) for p in from_disk] == [packet_hash(p) for p in full_set]


def _claim_values(dev_set: list[Packet]) -> set[str]:
    """Every expected value long enough not to match by chance."""
    return {
        value
        for packet in dev_set
        for entry in packet.expected
        if (value := entry.value) is not None and len(value) > 3
    }


# Exactly what JsonFormatter writes for `ts`, so it can carry nothing else.
TS = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}\+00:00")


def _texts(node: object) -> Iterator[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield str(key)
            yield from _texts(value)
    elif isinstance(node, list):
        for item in node:
            yield from _texts(item)
    elif node is not None:
        yield str(node)


def _lines_holding_a_value(stderr: str, values: set[str]) -> int:
    """How many log lines hold a claim value. Every line must be JSON; `ts`
    must be a bare UTC timestamp and is left out, since a clock reading such as
    a loss time's HH:MM is not a leak; every other key and value is searched
    decoded, so an escaped character cannot hide a value."""
    count = 0
    for line in stderr.splitlines():
        event = json.loads(line)
        assert TS.fullmatch(event.pop("ts")), "a log ts holds more than a timestamp"
        text = "\n".join(_texts(event))
        count += any(value in text for value in values)
    return count


def test_command_logs_json_lines_with_ids_and_never_values(
    tmp_path: Path, full_set: list[Packet]
) -> None:
    result = _command(tmp_path / "dev")
    assert result.stdout == ""
    events = [json.loads(line) for line in result.stderr.splitlines()]
    assert {e["claim_id"] for e in events} >= {p.packet_id for p in full_set}
    assert all(e["request_id"] is None for e in events)
    assert any(str(DEV_COUNT) in e["msg"] for e in events)
    assert _lines_holding_a_value(result.stderr, _claim_values(full_set)) == 0


# Runs the command with `time.time` pinned, which LogRecord reads for `ts`
# (Python 3.12) and nothing in the generator reads.
PINNED_CLOCK = (
    "import runpy, sys, time; t = float(sys.argv.pop(1)); time.time = lambda: t; "
    "runpy.run_module('claim_intake.generator', run_name='__main__', alter_sys=True)"
)


def test_the_leak_check_holds_when_the_clock_reads_a_loss_time(
    tmp_path: Path, dev_set: list[Packet], full_set: list[Packet]
) -> None:
    # /debug's regression: a log line written during a minute equal to a loss time
    # (UTC HH:MM) holds that value in its timestamp, which is not a leak.
    loss_time = min(
        e.value for p in dev_set for e in p.expected if e.field == "loss_time" and e.value
    )
    hour, minute = (int(part) for part in loss_time.split(":"))
    pinned = datetime(2026, 1, 1, hour, minute, 30, tzinfo=UTC).timestamp()
    result = subprocess.run(
        [sys.executable, "-c", PINNED_CLOCK, str(pinned), "--out", str(tmp_path / "dev")],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONHASHSEED": "1234"},
        check=False,
    )
    assert result.returncode == 0, "the pinned command failed"
    events = [json.loads(line) for line in result.stderr.splitlines()]
    assert events and all(loss_time in e["ts"] for e in events)  # the trap is set
    assert _lines_holding_a_value(result.stderr, _claim_values(full_set)) == 0


def test_the_leak_check_finds_a_value_anywhere_but_the_timestamp(dev_set: list[Packet]) -> None:
    # The check must stay as strong as it was: a value in any other key, in a
    # nested `data` entry, or written with JSON escapes is still caught.
    values = _claim_values(dev_set)
    value = sorted(values)[0]
    ts = "2026-01-01T00:00:00.000+00:00"
    clean = {"ts": ts, "level": "INFO", "msg": "wrote 20 packets", "claim_id": "pkt-001"}
    assert _lines_holding_a_value(json.dumps(clean), values) == 0
    for leaked in (
        {**clean, "msg": f"read {value}"},
        {**clean, "exc": value},
        {**clean, "data": {"field": value}},
        {**clean, value: 1},
    ):
        assert _lines_holding_a_value(json.dumps(leaked), values) == 1
    # A made up value JSON writes escaped (as Renée), which a raw search misses.
    assert _lines_holding_a_value(json.dumps({**clean, "msg": "Renée"}), {"Renée"}) == 1
    with pytest.raises(AssertionError, match="more than a timestamp"):
        _lines_holding_a_value(json.dumps({**clean, "ts": f"{ts} {value}"}), values)


def test_command_refuses_existing_packets_unless_forced(tmp_path: Path) -> None:
    out = tmp_path / "dev"
    assert _command(out, "--count", "2").returncode == 0
    before = {p.name: p.read_bytes() for p in out.glob("pkt-*.json")}

    refused = _command(out, "--count", "3")
    assert refused.returncode == 1
    assert "--force" in refused.stderr
    assert {p.name: p.read_bytes() for p in out.glob("pkt-*.json")} == before

    (out / "pkt-099.json").write_text("{}")
    forced = _command(out, "--count", "3", "--force")
    assert forced.returncode == 0, forced.stderr
    assert sorted(p.name for p in out.glob("pkt-*.json")) == [
        "pkt-001.json",
        "pkt-002.json",
        "pkt-003.json",
    ]


def test_command_takes_the_master_seed_from_seed(tmp_path: Path) -> None:
    # covers: AC-8, Value sourcing "Seed a packet" (--seed overrides DEV_SEED)
    out = tmp_path / "dev"
    result = _command(out, "--seed", "7", "--count", "3")
    assert result.returncode == 0, result.stderr
    seeds = [read_packet(p).seed for p in sorted(out.glob("pkt-*.json"))]
    assert seeds == [70_000, 70_001, 70_002]


@pytest.mark.parametrize("count", ["0", "-1"])
def test_command_rejects_a_count_below_one_and_writes_nothing(tmp_path: Path, count: str) -> None:
    # covers: AC-8 (bad arguments are refused before anything is written)
    out = tmp_path / "dev"
    result = _command(out, "--count", count)
    assert result.returncode == 2
    assert "--count" in result.stderr
    assert not out.exists()


def _break_surfaces(lines: list[Line], rng: object) -> list[str]:
    del rng
    out = []
    for line in lines:
        text = line.text
        for assertion in line.assertions:
            text = text.replace(assertion.surface, assertion.surface[::-1])
        out.append(text)
    return out


def test_a_failed_packet_writes_no_file(tmp_path: Path) -> None:
    out = tmp_path / "dev"
    with pytest.raises(PacketVerificationError):
        run(DEV_SEED, 20, out, noise=_break_surfaces)
    assert not out.exists() or not any(out.iterdir())


def test_a_failed_packet_exits_one_naming_ids_not_values(tmp_path: Path) -> None:
    with pytest.raises(PacketVerificationError) as caught:
        run(DEV_SEED, 1, tmp_path / "dev", noise=_break_surfaces)
    message = str(caught.value)
    assert "pkt-001" in message
    packet = generate_dataset(DEV_SEED, 1)[0]
    assert packet.scenario.loss_location is not None
    assert packet.scenario.loss_location not in message

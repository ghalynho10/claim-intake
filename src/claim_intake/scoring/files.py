"""The two committed file kinds: one recording per dev packet, and the baseline.

Recordings are real model replies, so they cannot be rebuilt from a seed; they
are committed beside the baseline in `evals/recordings/`. Both are
frozen Pydantic models with unknown keys refused, written atomically (a temp
file, then a rename) and byte stable, so a diff shows only what changed.

A file that fails validation is reported by its location and Pydantic's message
only, never its input: a recording holds claim text.
"""

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from claim_intake.db.states import RunOutcome
from claim_intake.fields import FieldName
from claim_intake.llm.client import JsonObject
from claim_intake.scoring.match import Label

RECORDING_GLOB = "pkt-*.json"
BASELINE_NAME = "baseline.json"
# The outcomes a failed packet can have; an API error writes no recording.
FAILED_OUTCOMES: tuple[RunOutcome, ...] = (
    RunOutcome.REFUSED,
    RunOutcome.TRUNCATED,
    RunOutcome.UNPARSEABLE,
)

Fingerprint = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Count = Annotated[int, Field(ge=0)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Recording(_Frozen):
    """One packet's recorded model call: what was asked, and the final reply."""

    packet_id: str
    request_fingerprint: Fingerprint
    prompt_label: str
    prompt_hash: str
    model: str
    effort: str
    max_tokens: int
    max_attempts: Annotated[int, Field(ge=1)]
    recorded_on: date
    attempts: Annotated[int, Field(ge=1)]
    outcome: RunOutcome
    raw_reply: JsonObject | None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.outcome is RunOutcome.API_ERROR:
            raise ValueError("an api_error is never recorded")
        if (self.raw_reply is not None) != (self.outcome is RunOutcome.SUCCEEDED):
            raise ValueError("raw_reply is set exactly when the outcome is succeeded")
        if self.attempts > self.max_attempts:
            raise ValueError("attempts is more than max_attempts")
        return self


class FieldCounts(_Frozen):
    """One field's counts over the scored packets.

    The three unsettled key counts default to 0 so a version 2 baseline, written
    before they existed, still loads and compares (spec 0010); so do the three
    state counts of spec 0011. `correct` counts found and absent keys only, the
    ones the accuracy rate reads; `state_correct` is `correct` on an unsettled
    key (the key's own state), outside the rate.
    """

    correct: Count
    wrong_value: Count
    missed: Count
    false_find: Count
    false_state: Count = 0
    withheld: Count = 0
    asserted: Count = 0
    state_correct: Count = 0
    wrong_state: Count = 0
    found_with_valid_citation: Count
    absent_all_citations_dropped: Count
    withheld_after_drop: Count = 0
    drops: dict[str, Count]


class PacketEntry(_Frozen):
    """One packet's outcome and, when it was scored, every field's label."""

    outcome: RunOutcome
    fields: dict[FieldName, Label]


class Baseline(_Frozen):
    """The committed result the score command must reproduce exactly."""

    scoring_version: int
    packets: Count
    packet_results: dict[str, PacketEntry]
    field_counts: dict[FieldName, FieldCounts]
    unattributed_drops: dict[str, Count]
    failed_packets: dict[RunOutcome, Count]


@dataclass(frozen=True)
class BadFile:
    """A file that could not be read or failed validation: where, never what."""

    name: str
    problems: tuple[str, ...]


def _problems(error: ValidationError) -> tuple[str, ...]:
    return tuple(
        f"{'.'.join(str(p) for p in err['loc']) or '(file)'}: {err['msg']}"
        for err in error.errors(include_input=False, include_url=False)
    )


def _write_atomic(path: Path, data: bytes) -> None:
    """Write beside the target, then rename, so a reader never sees half a file.
    The temp name does not match `pkt-*.json`, so a crash leaves no recording."""
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def _to_bytes(model: BaseModel) -> bytes:
    return (model.model_dump_json(indent=2) + "\n").encode("utf-8")


def recording_path(folder: Path, packet_id: str) -> Path:
    return folder / f"{packet_id}.json"


def write_recording(folder: Path, recording: Recording) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = recording_path(folder, recording.packet_id)
    _write_atomic(path, _to_bytes(recording))
    return path


def read_recordings(folder: Path) -> dict[str, Recording | BadFile]:
    """Every `pkt-*.json` in the folder by packet id (the file name), read or failed.

    A file whose `packet_id` is not its own name is a bad file, so a recording
    can never be scored against another packet.
    """
    found: dict[str, Recording | BadFile] = {}
    for path in sorted(folder.glob(RECORDING_GLOB)):
        packet_id = path.stem
        try:
            recording = Recording.model_validate_json(path.read_bytes())
        except ValidationError as error:
            found[packet_id] = BadFile(path.name, _problems(error))
            continue
        except OSError as error:
            found[packet_id] = BadFile(path.name, (f"(file): {type(error).__name__}",))
            continue
        if recording.packet_id != packet_id:
            found[packet_id] = BadFile(path.name, ("packet_id: does not match the file name",))
            continue
        found[packet_id] = recording
    return found


def ordered_baseline(baseline: Baseline) -> Baseline:
    """The same baseline with every map in its fixed order: packets by id,
    fields in `FieldName` order, reasons sorted, failed outcomes in
    `FAILED_OUTCOMES` order. That order is what makes the file byte stable."""
    order = {name: i for i, name in enumerate(FieldName)}

    def by_field[V](mapping: dict[FieldName, V]) -> dict[FieldName, V]:
        return dict(sorted(mapping.items(), key=lambda item: order[item[0]]))

    def by_key(mapping: dict[str, int]) -> dict[str, int]:
        return dict(sorted(mapping.items()))

    return Baseline(
        scoring_version=baseline.scoring_version,
        packets=baseline.packets,
        packet_results={
            pid: PacketEntry(outcome=entry.outcome, fields=by_field(entry.fields))
            for pid, entry in sorted(baseline.packet_results.items())
        },
        field_counts={
            name: counts.model_copy(update={"drops": by_key(counts.drops)})
            for name, counts in by_field(baseline.field_counts).items()
        },
        unattributed_drops=by_key(baseline.unattributed_drops),
        failed_packets={
            outcome: baseline.failed_packets[outcome]
            for outcome in FAILED_OUTCOMES
            if outcome in baseline.failed_packets
        },
    )


def baseline_bytes(baseline: Baseline) -> bytes:
    return _to_bytes(ordered_baseline(baseline))


def write_baseline(folder: Path, baseline: Baseline) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / BASELINE_NAME
    _write_atomic(path, baseline_bytes(baseline))
    return path


class BaselineError(Exception):
    """`baseline.json` exists but cannot be read or fails validation."""

    def __init__(self, problems: tuple[str, ...]) -> None:
        super().__init__("baseline.json is not valid")
        self.problems = problems


def read_baseline(folder: Path) -> Baseline | None:
    """The committed baseline, or None when the folder has none yet."""
    path = folder / BASELINE_NAME
    if not path.exists():
        return None
    try:
        return Baseline.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise BaselineError(_problems(error)) from None
    except OSError as error:
        raise BaselineError((f"(file): {type(error).__name__}",)) from None

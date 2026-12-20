"""Replay, label, count and compare (spec 0006). Pure: no files, no printing.

A recording is scored only when its request fingerprint equals the request the
current code and settings would send, so a score never describes an older
prompt, model or setting. A recorded success is parsed again by today's parser,
and its outcome recomputed, so a reply is never scored as 19 absent fields.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from claim_intake.config import ExtractionSettings
from claim_intake.db.states import RunOutcome
from claim_intake.fields import FieldName
from claim_intake.generator.models import Packet, Tag, document_text
from claim_intake.llm.anthropic_client import build_request, request_fingerprint
from claim_intake.llm.parse import ParsedReply, attempt_outcome, parse_reply
from claim_intake.llm.prompt import PROMPT_HASH
from claim_intake.scoring.files import (
    FAILED_OUTCOMES,
    BadFile,
    Baseline,
    FieldCounts,
    PacketEntry,
    Recording,
    ordered_baseline,
)
from claim_intake.scoring.match import UNSETTLED_STATUSES, Label, field_label
from claim_intake.units import split_units

# Raise on any change to the matching rules or the counts, and rewrite
# `baseline.json` in the same commit. 2: a field carrying a
# `value_not_in_citation` drop is never `absent_all_citations_dropped`.
# 3: an unsettled key is labelled `withheld` or `asserted` (spec 0010).
# 4: a parsed state scores `correct` or `wrong_state` on an unsettled key and
# `false_state` on a found or absent key; `state_correct` counts the first
# apart from `correct`, and the parser's new drops count (spec 0011).
SCORING_VERSION = 4

# Reasons a citation is dropped after its value passed: when every citation of
# a field drops for one of these, the model found a value but cited it wrongly.
CITATION_REASONS = frozenset({"wrong_type", "wrong_document", "bad_range", "text_mismatch"})
# A value its valid citations do not contain (spec 0008). Its citations passed,
# so the field is never counted as `absent_all_citations_dropped`, even when
# another of its citations failed a check.
NOT_IN_CITATION = "value_not_in_citation"
# Drops that say the model wrote no value for the field: a `withheld` field with
# only these really was left empty, so it is not `withheld_after_drop`.
NO_VALUE_REASONS = frozenset({"empty_value", "absent_value"})

# The label counts of `FieldCounts`, in file order. `state_correct` is the
# `correct` label on an unsettled key.
LABEL_COUNTS: tuple[str, ...] = (
    "correct",
    "wrong_value",
    "missed",
    "false_find",
    "false_state",
    "withheld",
    "asserted",
    "state_correct",
    "wrong_state",
)
INTEGRITY_COUNTS = (
    "found_with_valid_citation",
    "absent_all_citations_dropped",
    "withheld_after_drop",
)


@dataclass(frozen=True)
class PacketResult:
    """One packet replayed: its outcome, and its labels and parse when scored.
    `unsettled` names the fields whose key is conflicting, ambiguous or
    unreadable, so a `correct` there is counted apart (spec 0011)."""

    packet_id: str
    outcome: RunOutcome
    labels: Mapping[FieldName, Label]
    parsed: ParsedReply | None
    unsettled: frozenset[FieldName] = frozenset()

    @property
    def scored(self) -> bool:
        return self.outcome is RunOutcome.SUCCEEDED


def packet_units(packet: Packet) -> list[str]:
    """The units of the packet's one document, cut exactly as intake cuts them."""
    if len(packet.documents) != 1:
        raise ValueError(f"{packet.packet_id} has {len(packet.documents)} documents, expected 1")
    return split_units(document_text(packet.documents[0]))


def current_fingerprint(packet: Packet, settings: ExtractionSettings) -> str:
    """The fingerprint of the request the current code would send for this packet."""
    return request_fingerprint(build_request(packet_units(packet), settings))


def score_packet(packet: Packet, recording: Recording) -> PacketResult:
    """Replay one recording through the parser and label every field."""
    if recording.outcome is not RunOutcome.SUCCEEDED or recording.raw_reply is None:
        return PacketResult(packet.packet_id, recording.outcome, {}, None)
    raw = recording.raw_reply
    parsed = parse_reply(raw, packet_units(packet))
    stop = raw.get("stop_reason")
    outcome = attempt_outcome(stop if isinstance(stop, str) else None, parsed)
    if outcome is not RunOutcome.SUCCEEDED:
        return PacketResult(packet.packet_id, outcome, {}, None)
    expected = {e.field: e for e in packet.expected}
    labels = {f.name: field_label(f.name, expected[f.name], f) for f in parsed.fields}
    unsettled = frozenset(e.field for e in packet.expected if e.status in UNSETTLED_STATUSES)
    return PacketResult(packet.packet_id, outcome, labels, parsed, unsettled)


# --- counts ----------------------------------------------------------------------


@dataclass(frozen=True)
class Counts:
    """Everything in the baseline besides the labels, built from the labels."""

    field_counts: dict[FieldName, FieldCounts]
    unattributed_drops: dict[str, int]
    failed_packets: dict[RunOutcome, int]


def tally(results: Sequence[PacketResult]) -> Counts:
    """Per field label and citation counts over scored packets, and failed packets."""
    labels: dict[FieldName, Counter[Label]] = {name: Counter() for name in FieldName}
    integrity: dict[FieldName, Counter[str]] = {name: Counter() for name in FieldName}
    drops: dict[FieldName, Counter[str]] = {name: Counter() for name in FieldName}
    state_correct: Counter[FieldName] = Counter()
    unattributed: Counter[str] = Counter()
    failed: Counter[RunOutcome] = Counter()

    for result in results:
        if not result.scored or result.parsed is None:
            failed[result.outcome] += 1
            continue
        for name, label in result.labels.items():
            labels[name][label] += 1
            if label is Label.CORRECT and name in result.unsettled:
                state_correct[name] += 1
        for drop in result.parsed.drops:
            if drop.field is None:
                unattributed[drop.reason] += 1
            else:
                drops[drop.field][drop.reason] += 1
        for parsed_field in result.parsed.fields:
            name = parsed_field.name
            reasons = {d.reason for d in result.parsed.drops if d.field is name}
            if parsed_field.found:
                integrity[name]["found_with_valid_citation"] += 1
            elif NOT_IN_CITATION not in reasons and reasons & CITATION_REASONS:
                integrity[name]["absent_all_citations_dropped"] += 1
            if result.labels.get(name) is Label.WITHHELD and reasons - NO_VALUE_REASONS:
                # The model wrote a value, and the parser threw it away.
                integrity[name]["withheld_after_drop"] += 1

    field_counts = {
        name: FieldCounts(
            correct=labels[name][Label.CORRECT] - state_correct[name],
            wrong_value=labels[name][Label.WRONG_VALUE],
            missed=labels[name][Label.MISSED],
            false_find=labels[name][Label.FALSE_FIND],
            false_state=labels[name][Label.FALSE_STATE],
            withheld=labels[name][Label.WITHHELD],
            asserted=labels[name][Label.ASSERTED],
            state_correct=state_correct[name],
            wrong_state=labels[name][Label.WRONG_STATE],
            found_with_valid_citation=integrity[name]["found_with_valid_citation"],
            absent_all_citations_dropped=integrity[name]["absent_all_citations_dropped"],
            withheld_after_drop=integrity[name]["withheld_after_drop"],
            drops=dict(sorted(drops[name].items())),
        )
        for name in FieldName
    }
    return Counts(
        field_counts=field_counts,
        unattributed_drops=dict(sorted(unattributed.items())),
        failed_packets={outcome: failed[outcome] for outcome in FAILED_OUTCOMES},
    )


# --- groups and tags (spec 0010, Report) -------------------------------------------

# The labels a field's score counts as an error: the ones inside the accuracy
# rate that are not `correct`.
ERROR_LABELS = frozenset({Label.WRONG_VALUE, Label.MISSED, Label.FALSE_FIND, Label.FALSE_STATE})


def split_groups(
    results: Sequence[PacketResult], packets: Sequence[Packet]
) -> tuple[list[PacketResult], list[PacketResult]]:
    """The starter packets' results (no tag), then the hard packets' (any tag)."""
    tagged = {p.packet_id for p in packets if p.tags}
    starter = [r for r in results if r.packet_id not in tagged]
    hard = [r for r in results if r.packet_id in tagged]
    return starter, hard


@dataclass(frozen=True)
class TagRow:
    """One tag's figures: its packets, the labels of the fields it counts, and the
    errors on every other field of those packets (`other field errors`)."""

    tag: Tag
    scored: int
    failed: int
    labels: dict[Label, int]
    other_field_errors: int


def tag_rows(results: Sequence[PacketResult], packets: Sequence[Packet]) -> list[TagRow]:
    """One row per tag the packets carry, in `Tag` order. A label counts in the
    row only on a field the tag counts; an error on any other field of the same
    packet adds to `other_field_errors`, a count, not a cause."""
    tags = {p.packet_id: p.tags for p in packets}
    rows: list[TagRow] = []
    for tag in Tag:
        tagged = [
            (result, packet_tag)
            for result in results
            for packet_tag in tags.get(result.packet_id, ())
            if packet_tag.tag is tag
        ]
        if not tagged:
            continue
        labels: Counter[Label] = Counter()
        other = 0
        for result, packet_tag in tagged:
            for name, label in result.labels.items():
                if name in packet_tag.fields:
                    labels[label] += 1
                elif label in ERROR_LABELS:
                    other += 1
        scored = sum(1 for result, _ in tagged if result.scored)
        rows.append(
            TagRow(
                tag=tag,
                scored=scored,
                failed=len(tagged) - scored,
                labels={label: labels[label] for label in Label},
                other_field_errors=other,
            )
        )
    return rows


def withheld_drop_reasons(results: Sequence[PacketResult]) -> dict[str, int]:
    """For `withheld` fields whose value the parser dropped: how many fields had
    each drop reason. A field with two reasons counts under both."""
    reasons: Counter[str] = Counter()
    for result in results:
        if result.parsed is None:
            continue
        for name, label in result.labels.items():
            if label is not Label.WITHHELD:
                continue
            field_reasons = {d.reason for d in result.parsed.drops if d.field is name}
            reasons.update(field_reasons - NO_VALUE_REASONS)
    return dict(sorted(reasons.items()))


@dataclass(frozen=True)
class StateRate:
    """The unsettled keys of the scored set, by how they ended (spec 0011,
    AC-37). The rate is `correct` over all four, never over the answered ones."""

    correct: int
    wrong_state: int
    withheld: int
    asserted: int

    @property
    def unsettled(self) -> int:
        return self.correct + self.wrong_state + self.withheld + self.asserted


def state_rate(counts: Sequence[FieldCounts]) -> StateRate:
    """The state rate's four counts, summed over the fields given."""
    return StateRate(
        correct=sum(c.state_correct for c in counts),
        wrong_state=sum(c.wrong_state for c in counts),
        withheld=sum(c.withheld for c in counts),
        asserted=sum(c.asserted for c in counts),
    )


def make_baseline(results: Sequence[PacketResult]) -> Baseline:
    """The labels and the counts built from them, in one value, as the file holds them."""
    counts = tally(results)
    return ordered_baseline(
        Baseline(
            scoring_version=SCORING_VERSION,
            packets=len(results),
            packet_results={
                r.packet_id: PacketEntry(outcome=r.outcome, fields=dict(r.labels)) for r in results
            },
            field_counts=counts.field_counts,
            unattributed_drops=counts.unattributed_drops,
            failed_packets=counts.failed_packets,
        )
    )


# --- recordings against the code ---------------------------------------------------

ProblemKind = Literal["missing", "unknown", "invalid", "stale"]
DOCUMENT_OR_REQUEST = "document or request"


@dataclass(frozen=True)
class RecordingProblem:
    """Why a packet's recording cannot be scored: names and locations, never values."""

    packet_id: str
    kind: ProblemKind
    details: tuple[str, ...] = ()


def stale_fields(recording: Recording, settings: ExtractionSettings) -> tuple[str, ...]:
    """The recording's readable request fields that differ from the current ones,
    or `document or request` when none of them does."""
    current = {
        "model": settings.extraction_model,
        "effort": settings.extraction_effort,
        "max_tokens": settings.extraction_max_tokens,
        "prompt_hash": PROMPT_HASH,
    }
    recorded = {
        "model": recording.model,
        "effort": recording.effort,
        "max_tokens": recording.max_tokens,
        "prompt_hash": recording.prompt_hash,
    }
    differ = tuple(name for name in current if current[name] != recorded[name])
    return differ or (DOCUMENT_OR_REQUEST,)


def packet_problem(
    packet: Packet, found: Recording | BadFile | None, settings: ExtractionSettings
) -> RecordingProblem | None:
    """Whether this packet's recording is missing, unreadable or stale; None when current."""
    if found is None:
        return RecordingProblem(packet.packet_id, "missing")
    if isinstance(found, BadFile):
        return RecordingProblem(packet.packet_id, "invalid", found.problems)
    if found.request_fingerprint != current_fingerprint(packet, settings):
        return RecordingProblem(packet.packet_id, "stale", stale_fields(found, settings))
    return None


def check_recordings(
    packets: Sequence[Packet],
    recordings: Mapping[str, Recording | BadFile],
    settings: ExtractionSettings,
) -> list[RecordingProblem]:
    """Every reason the recordings cannot be scored, in packet id order."""
    problems = [
        problem
        for packet in packets
        if (problem := packet_problem(packet, recordings.get(packet.packet_id), settings))
    ]
    known = {p.packet_id for p in packets}
    problems.extend(RecordingProblem(pid, "unknown") for pid in recordings if pid not in known)
    return sorted(problems, key=lambda p: p.packet_id)


# --- the baseline gate -------------------------------------------------------------


@dataclass(frozen=True)
class LabelChange:
    """One packet's outcome (`field` None) or one field's label, before and after."""

    packet_id: str
    field: FieldName | None
    before: str | None
    after: str | None

    @property
    def false_find(self) -> bool:
        return Label.FALSE_FIND.value in (self.before, self.after)


@dataclass(frozen=True)
class CountChange:
    """One count, named `scope.key`, before and after."""

    name: str
    before: int
    after: int


@dataclass(frozen=True)
class Diff:
    """Everything that differs from the baseline; empty means exactly equal."""

    version: tuple[int, int] | None
    labels: tuple[LabelChange, ...]
    counts: tuple[CountChange, ...]

    @property
    def empty(self) -> bool:
        return self.version is None and not self.labels and not self.counts


def _flat_counts(baseline: Baseline) -> dict[str, int]:
    """Every count in the baseline under a readable name, in report order."""
    flat: dict[str, int] = {"packets": baseline.packets}
    for name, counts in baseline.field_counts.items():
        for key in (*LABEL_COUNTS, *INTEGRITY_COUNTS):
            flat[f"{name.value}.{key}"] = getattr(counts, key)
        for reason, n in counts.drops.items():
            flat[f"{name.value}.drops.{reason}"] = n
    for reason, n in baseline.unattributed_drops.items():
        flat[f"unattributed_drops.{reason}"] = n
    for outcome, n in baseline.failed_packets.items():
        flat[f"failed_packets.{outcome.value}"] = n
    return flat


def _label_changes(current: Baseline, baseline: Baseline) -> list[LabelChange]:
    changes: list[LabelChange] = []
    order = {name: i for i, name in enumerate(FieldName)}
    for pid in sorted(current.packet_results.keys() | baseline.packet_results.keys()):
        now = current.packet_results.get(pid)
        before = baseline.packet_results.get(pid)
        now_outcome = now.outcome.value if now else None
        before_outcome = before.outcome.value if before else None
        if now_outcome != before_outcome:
            changes.append(LabelChange(pid, None, before_outcome, now_outcome))
        now_fields = now.fields if now else {}
        before_fields = before.fields if before else {}
        for name in sorted(now_fields.keys() | before_fields.keys(), key=order.__getitem__):
            a, b = before_fields.get(name), now_fields.get(name)
            if a != b:
                changes.append(
                    LabelChange(pid, name, a.value if a else None, b.value if b else None)
                )
    # False finds first: a value the document never gave is the costliest error.
    return sorted(changes, key=lambda c: not c.false_find)


def compare(current: Baseline, baseline: Baseline) -> Diff:
    """Every difference between this run and the committed baseline."""
    version = (
        (baseline.scoring_version, current.scoring_version)
        if current.scoring_version != baseline.scoring_version
        else None
    )
    now, before = _flat_counts(current), _flat_counts(baseline)
    names = list(before) + [n for n in now if n not in before]
    counts = tuple(
        CountChange(n, before.get(n, 0), now.get(n, 0))
        for n in names
        if before.get(n, 0) != now.get(n, 0)
    )
    return Diff(version, tuple(_label_changes(current, baseline)), counts)

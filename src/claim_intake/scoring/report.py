"""The text the score command prints. Pure, and built only from counts, labels,
packet ids, tags and field names: no claim value or text can reach it (AC-4;
spec 0010, AC-33)."""

from collections import Counter
from collections.abc import Mapping, Sequence

from claim_intake.db.states import RunOutcome
from claim_intake.fields import FieldName
from claim_intake.generator.models import Packet
from claim_intake.scoring.files import Baseline, FieldCounts
from claim_intake.scoring.match import Label
from claim_intake.scoring.score import (
    Diff,
    PacketResult,
    RecordingProblem,
    TagRow,
    split_groups,
    state_rate,
    tag_rows,
    tally,
    withheld_drop_reasons,
)

# Fixed text: `--all` takes only missing or stale packets.
RECORD_COMMAND = "uv run --env-file .env python -m claim_intake.scoring record --all"

_COLUMNS = (
    "correct",
    "wrong_value",
    "missed",
    "false_find",
    "false_state",
    "withheld",
    "asserted",
    "state_correct",
    "wrong_state",
    "accuracy",
    "found_with_valid_citation",
    "absent_all_citations_dropped",
    "drops",
)
_TAG_LABELS = (
    Label.CORRECT,
    Label.WRONG_VALUE,
    Label.MISSED,
    Label.FALSE_FIND,
    Label.FALSE_STATE,
    Label.WITHHELD,
    Label.ASSERTED,
    Label.WRONG_STATE,
)
_TAG_COLUMNS = ("scored", "failed", *(label.value for label in _TAG_LABELS), "other field errors")

# One line each, printed beside the figures (spec 0010, AC-30).
WITHHELD_MEANS = "the key is unsettled and the parser ended with no value"
ASSERTED_MEANS = "the key is unsettled and the parser ended with a value"
STATE_CORRECT_MEANS = "the key is unsettled and the parser kept that same state"
WRONG_STATE_MEANS = "the key is unsettled and the parser kept another state"
UNSETTLED_TITLE = (
    "unsettled keys (conflicting, ambiguous or unreadable), outside the accuracy rate:"
)


def accuracy(correct: int, scored: int) -> str:
    """`18/20 (90%)`, the percent rounded half up to a whole number.

    `scored` is `correct + wrong_value + missed + false_find + false_state`:
    no label on an unsettled key is in either part of the rate (spec 0010,
    AC-26; spec 0011, AC-33).
    """
    if scored == 0:
        return f"{correct}/0 (n/a)"
    percent = (200 * correct + scored) // (2 * scored)
    return f"{correct}/{scored} ({percent}%)"


def _scored(baseline: Baseline) -> int:
    return sum(1 for e in baseline.packet_results.values() if e.outcome is RunOutcome.SUCCEEDED)


def _header(baseline: Baseline, prompt_label: str) -> list[str]:
    scored = _scored(baseline)
    failed = [
        (pid, e.outcome.value)
        for pid, e in baseline.packet_results.items()
        if e.outcome is not RunOutcome.SUCCEEDED
    ]
    line = f"scored {scored}/{baseline.packets}, failed {len(failed)}"
    if failed:
        line += ": " + ", ".join(f"{pid} {outcome}" for pid, outcome in failed)
    return [f"scoring version {baseline.scoring_version} · prompt {prompt_label}", line]


def _row(first: str, width: int, cells: Sequence[object], widths: Sequence[int]) -> str:
    return f"{first:<{width}}  " + "  ".join(
        f"{v!s:>{w}}" for v, w in zip(cells, widths, strict=True)
    )


def _table(title: str, results: Sequence[PacketResult]) -> list[str]:
    """One per field table over a group of packets, or one line when it is empty."""
    if not results:
        return [f"{title}: none"]
    scored = sum(1 for r in results if r.scored)
    field_counts: Mapping[FieldName, FieldCounts] = tally(results).field_counts
    width = max(len(name.value) for name in FieldName)
    widths = [
        max(len(column), len("20/20 (100%)") if column == "accuracy" else 5) for column in _COLUMNS
    ]
    rows = [f"{title} (scored {scored}/{len(results)}):", _row("field", width, _COLUMNS, widths)]
    for name, c in field_counts.items():
        cells = (
            c.correct,
            c.wrong_value,
            c.missed,
            c.false_find,
            c.false_state,
            c.withheld,
            c.asserted,
            c.state_correct,
            c.wrong_state,
            accuracy(
                c.correct, c.correct + c.wrong_value + c.missed + c.false_find + c.false_state
            ),
            c.found_with_valid_citation,
            c.absent_all_citations_dropped,
            sum(c.drops.values()),
        )
        rows.append(_row(name.value, width, cells, widths))
    return rows


def _unsettled(baseline: Baseline, results: Sequence[PacketResult]) -> list[str]:
    """The state rate over every unsettled key, the four counts it is built
    from, each with its meaning, and the `withheld` fields whose value the
    parser dropped, by reason (spec 0010, AC-27, AC-30; spec 0011, AC-37)."""
    counts = list(baseline.field_counts.values())
    rate = state_rate(counts)
    after_drop = sum(c.withheld_after_drop for c in counts)
    lines = [
        UNSETTLED_TITLE,
        f"  state rate: {accuracy(rate.correct, rate.unsettled)}"
        " (the right state, over every unsettled key)",
        f"  correct: {rate.correct}  ({STATE_CORRECT_MEANS})",
        f"  wrong_state: {rate.wrong_state}  ({WRONG_STATE_MEANS})",
        f"  withheld: {rate.withheld}  ({WITHHELD_MEANS})",
        f"  asserted: {rate.asserted}  ({ASSERTED_MEANS})",
        f"  withheld after a dropped value: {after_drop}, by drop reason"
        " (a field with two reasons counts under both):",
    ]
    reasons = withheld_drop_reasons(results)
    lines += [f"    {reason}: {n}" for reason, n in reasons.items()] or ["    none"]
    return lines


def _tags(rows: Sequence[TagRow]) -> list[str]:
    """One row per tag, over that tag's counted fields only, then the errors on
    every other field of its packets (AC-29, AC-42)."""
    if not rows:
        return ["per tag: none"]
    width = max(len("tag"), *(len(row.tag.value) for row in rows))
    widths = [max(len(column), 3) for column in _TAG_COLUMNS]
    lines = [
        "per tag (labels over the tag's counted fields; other field errors over the rest):",
        _row("tag", width, _TAG_COLUMNS, widths),
    ]
    for row in rows:
        cells = (
            row.scored,
            row.failed,
            *(row.labels[label] for label in _TAG_LABELS),
            row.other_field_errors,
        )
        lines.append(_row(row.tag.value, width, cells, widths))
    return lines


def _drops(baseline: Baseline) -> list[str]:
    by_reason: Counter[str] = Counter()
    for counts in baseline.field_counts.values():
        by_reason.update(counts.drops)
    lines = ["drops by reason:"]
    lines += [f"  {reason}: {n}" for reason, n in sorted(by_reason.items())] or ["  none"]
    lines.append("unattributed drops:")
    lines += [f"  {reason}: {n}" for reason, n in baseline.unattributed_drops.items()] or ["  none"]
    return lines


def _misses(baseline: Baseline, packets: Sequence[Packet]) -> list[str]:
    """Every error and every `asserted` field; a hard packet's line ends with its
    tag. A `withheld` field is not a miss (AC-39, AC-40)."""
    tags = {p.packet_id: ", ".join(t.tag.value for t in p.tags) for p in packets}
    misses = [
        f"  {pid}  {name.value}  {label.value}" + (f"  [{tags[pid]}]" if tags.get(pid) else "")
        for pid, entry in baseline.packet_results.items()
        for name, label in entry.fields.items()
        if label not in (Label.CORRECT, Label.WITHHELD)
    ]
    return ["misses (packet, field, label, [tag]):", *(misses or ["  none"])]


def report_text(
    baseline: Baseline,
    results: Sequence[PacketResult],
    packets: Sequence[Packet],
    prompt_label: str,
) -> str:
    """The score report (spec 0010, Report): header, a per field table for the
    starter packets and one for the hard packets, unsettled keys, the per tag
    table, drops, then misses. `baseline` is `make_baseline(results)`."""
    starter, hard = split_groups(results, packets)
    return "\n".join(
        [
            *_header(baseline, prompt_label),
            "",
            *_table("starter packets", starter),
            "",
            *_table("hard packets", hard),
            "",
            *_unsettled(baseline, results),
            "",
            *_tags(tag_rows(results, packets)),
            "",
            *_drops(baseline),
            "",
            *_misses(baseline, packets),
        ]
    )


def problems_text(problems: Sequence[RecordingProblem]) -> str:
    """Why the recordings cannot be scored, and the command that fixes it (AC-5)."""
    lines = [f"recordings do not match the current code ({len(problems)}):"]
    for p in problems:
        if p.kind == "missing":
            lines.append(f"  {p.packet_id}: no recording")
        elif p.kind == "unknown":
            lines.append(f"  {p.packet_id}: no dev packet has this id")
        elif p.kind == "stale":
            lines.append(f"  {p.packet_id}: stale, {', '.join(p.details)} differs")
        else:
            lines.append(f"  {p.packet_id}: cannot be read")
            lines += [f"    {detail}" for detail in p.details]
    lines.append(f"record them with: {RECORD_COMMAND}")
    lines.append("no baseline comparison was made")
    return "\n".join(lines)


def _label(value: str | None) -> str:
    return value if value is not None else "none"


def diff_text(diff: Diff) -> str:
    """The baseline result: equal, or every change, false finds first (AC-6)."""
    if diff.empty:
        return "baseline: equal"
    lines = ["baseline: differs"]
    if diff.version is not None:
        lines.append(f"  scoring_version: {diff.version[0]} -> {diff.version[1]}")
    for change in diff.labels:
        where = change.field.value if change.field is not None else "outcome"
        lines.append(
            f"  {change.packet_id} {where}: {_label(change.before)} -> {_label(change.after)}"
        )
    if diff.counts:
        lines.append("count changes:")
        lines += [f"  {c.name}: {c.before} -> {c.after}" for c in diff.counts]
    lines.append(
        "if the change is intended, run: uv run python -m claim_intake.scoring --update-baseline"
    )
    return "\n".join(lines)

"""The text the score command prints. Pure, and built only from counts, labels,
packet ids and field names: no claim value or text can reach it (AC-4)."""

from collections import Counter
from collections.abc import Sequence

from claim_intake.db.states import RunOutcome
from claim_intake.fields import FieldName
from claim_intake.scoring.files import Baseline
from claim_intake.scoring.match import Label
from claim_intake.scoring.score import Diff, RecordingProblem

# Fixed text: `--all` takes only missing or stale packets.
RECORD_COMMAND = "uv run --env-file .env python -m claim_intake.scoring record --all"

_COLUMNS = (
    "correct",
    "wrong_value",
    "missed",
    "false_find",
    "accuracy",
    "found_with_valid_citation",
    "absent_all_citations_dropped",
    "drops",
)


def accuracy(correct: int, scored: int) -> str:
    """`18/20 (90%)`, the percent rounded half up to a whole number.

    `scored` is `correct + wrong_value + missed + false_find`: `withheld` and
    `asserted` are in neither part of the rate (spec 0010, AC-26).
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


def _table(baseline: Baseline) -> list[str]:
    width = max(len(name.value) for name in FieldName)
    widths = [
        max(len(column), len("20/20 (100%)") if column == "accuracy" else 5) for column in _COLUMNS
    ]
    rows = [
        f"{'field':<{width}}  "
        + "  ".join(f"{c:>{w}}" for c, w in zip(_COLUMNS, widths, strict=True))
    ]
    for name, c in baseline.field_counts.items():
        cells = (
            c.correct,
            c.wrong_value,
            c.missed,
            c.false_find,
            accuracy(c.correct, c.correct + c.wrong_value + c.missed + c.false_find),
            c.found_with_valid_citation,
            c.absent_all_citations_dropped,
            sum(c.drops.values()),
        )
        rows.append(
            f"{name.value:<{width}}  "
            + "  ".join(f"{v:>{w}}" for v, w in zip(cells, widths, strict=True))
        )
    return rows


def _drops(baseline: Baseline) -> list[str]:
    by_reason: Counter[str] = Counter()
    for counts in baseline.field_counts.values():
        by_reason.update(counts.drops)
    lines = ["drops by reason:"]
    lines += [f"  {reason}: {n}" for reason, n in sorted(by_reason.items())] or ["  none"]
    lines.append("unattributed drops:")
    lines += [f"  {reason}: {n}" for reason, n in baseline.unattributed_drops.items()] or ["  none"]
    return lines


def _misses(baseline: Baseline) -> list[str]:
    misses = [
        f"  {pid}  {name.value}  {label.value}"
        for pid, entry in baseline.packet_results.items()
        for name, label in entry.fields.items()
        if label is not Label.CORRECT
    ]
    return ["misses (packet, field, label):", *(misses or ["  none"])]


def report_text(baseline: Baseline, prompt_label: str) -> str:
    """The score report: header, per field table, drops, then misses."""
    return "\n".join(
        [
            *_header(baseline, prompt_label),
            "",
            *_table(baseline),
            "",
            *_drops(baseline),
            "",
            *_misses(baseline),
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

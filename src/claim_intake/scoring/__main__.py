"""`python -m claim_intake.scoring`: score the dev packets, or record them.

    uv run python -m claim_intake.scoring                     # score, exit 1 on any change
    uv run python -m claim_intake.scoring --update-baseline   # score and write baseline.json
    uv run --env-file .env python -m claim_intake.scoring record --all [--yes]

Settings come from environment variables only, never a `.env` file, so CI
(which sets none) and your machine score the same request. Output carries
packet ids, field names, labels and counts, never a claim value (AC-4).
"""

import argparse
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from claim_intake.config import ExtractionSettings, load_or_exit
from claim_intake.generator.models import Packet
from claim_intake.generator.pipeline import generate_dataset
from claim_intake.llm.anthropic_client import AnthropicModelClient
from claim_intake.llm.prompt import PROMPT_LABEL
from claim_intake.scoring.files import (
    BaselineError,
    Recording,
    read_baseline,
    read_recordings,
    write_baseline,
)
from claim_intake.scoring.match import UnknownKeyStatusError
from claim_intake.scoring.record import RecordArgs, run_record
from claim_intake.scoring.report import diff_text, problems_text, report_text
from claim_intake.scoring.score import check_recordings, compare, make_baseline, score_packet

# Relative to the working folder, like the generator's `data/dev`: run from the repo root.
RECORDINGS = Path("tests/fixtures/recordings")


def run_score(
    packets: Sequence[Packet],
    folder: Path,
    settings: ExtractionSettings,
    *,
    update_baseline: bool = False,
) -> int:
    """Score the recordings in `folder` for these packets; the exit code.

    0 when the result equals `baseline.json` (or the baseline was written),
    1 when a recording cannot be scored, the key has a status the rules do
    not score, the baseline is missing or invalid, or anything differs.
    """
    recordings = read_recordings(folder)
    problems = check_recordings(packets, recordings, settings)
    if problems:
        print(problems_text(problems))
        if update_baseline:
            print("baseline.json not written")
        return 1

    results = []
    for packet in packets:
        recording = recordings[packet.packet_id]
        assert isinstance(recording, Recording)  # check_recordings passed
        try:
            results.append(score_packet(packet, recording))
        except UnknownKeyStatusError as error:
            field, status = error.field.value, error.status
            print(f"{packet.packet_id} {field}: key status {status} is not scored")
            return 1
    current = make_baseline(results)
    print(report_text(current, PROMPT_LABEL))
    print()

    if update_baseline:
        write_baseline(folder, current)
        print("baseline.json written")
        return 0

    try:
        baseline = read_baseline(folder)
    except BaselineError as error:
        print("baseline.json cannot be read:")
        print("\n".join(f"  {problem}" for problem in error.problems))
        return 1
    if baseline is None:
        print("no baseline.json: run uv run python -m claim_intake.scoring --update-baseline")
        return 1
    diff = compare(current, baseline)
    print(diff_text(diff))
    return 0 if diff.empty else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m claim_intake.scoring",
        description="Score the dev packets from committed recordings, or record them (paid).",
    )
    parser.add_argument(
        "--update-baseline", action="store_true", help="write baseline.json from this run"
    )
    commands = parser.add_subparsers(dest="command")
    record = commands.add_parser(
        "record", help="call the model for missing or stale recordings (paid with --yes)"
    )
    record.add_argument("--packet", action="append", default=[], metavar="ID", help="e.g. pkt-001")
    record.add_argument("--all", action="store_true", help="every missing or stale packet")
    record.add_argument("--force", action="store_true", help="record all 20 packets again")
    record.add_argument("--yes", action="store_true", help="make the calls (paid)")
    return parser


def _record(args: argparse.Namespace, settings: ExtractionSettings) -> int:
    if not (args.packet or args.all or args.force):
        print("record needs --packet ID, --all or --force")
        return 1
    try:
        client = AnthropicModelClient(settings)
    except ValueError:
        print("record needs ANTHROPIC_API_KEY: run it with uv run --env-file .env")
        return 1
    return run_record(
        generate_dataset(),
        RECORDINGS,
        settings,
        client,
        client.count_input_tokens,
        RecordArgs(ids=tuple(args.packet), every=args.all, force=args.force, yes=args.yes),
        today=date.today(),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; returns the process exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "record" and args.update_baseline:
        parser.error("--update-baseline does not go with record")
    settings = load_or_exit(ExtractionSettings, read_env_file=False)
    if args.command == "record":
        return _record(args, settings)
    return run_score(generate_dataset(), RECORDINGS, settings, update_baseline=args.update_baseline)


if __name__ == "__main__":
    sys.exit(main())

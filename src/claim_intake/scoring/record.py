"""The recorder: one real model reply per dev packet, written as a recording.

Paid, so it runs by hand only. Without `--yes` it prints the worst case for the
packets it would call (input tokens measured with the free `count_tokens`) and
sends nothing. With `--yes` it repeats the production retry policy
(`graph/extract.py`): a success or a refusal ends a packet, a cut off or
unparseable reply is tried again up to `extraction_max_attempts`, and an API
error writes nothing and stops the whole run. A change to that policy must be
copied here.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from claim_intake.config import DEFAULT_MODEL, ExtractionSettings
from claim_intake.db.states import RunOutcome
from claim_intake.generator.models import Packet
from claim_intake.llm.anthropic_client import build_request, request_fingerprint
from claim_intake.llm.client import ModelCallError, ModelClient, ModelReply
from claim_intake.llm.parse import attempt_outcome, parse_reply
from claim_intake.llm.prompt import PROMPT_HASH, PROMPT_LABEL
from claim_intake.loader import PRICE_INPUT_PER_MILLION, PRICE_OUTPUT_PER_MILLION
from claim_intake.scoring.files import Recording, read_recordings, write_recording
from claim_intake.scoring.score import packet_problem, packet_units

CountTokens = Callable[[Sequence[str]], int]


@dataclass(frozen=True)
class RecordArgs:
    """What the command line asked for."""

    ids: tuple[str, ...] = ()
    every: bool = False
    force: bool = False
    yes: bool = False


@dataclass(frozen=True)
class RecordEstimate:
    """The ceiling for one run: every attempt's every SDK try at the counted
    input and the full `max_tokens` of output."""

    packets: int
    counted_input_tokens: int
    calls: int
    input_tokens: int
    output_tokens: int
    dollars: float | None


def worst_case(settings: ExtractionSettings, counted: Sequence[int]) -> RecordEstimate:
    """From the counted input tokens of each selected packet (one call each)."""
    factor = settings.extraction_max_attempts * (settings.anthropic_max_retries + 1)
    calls = len(counted) * factor
    input_tokens = sum(counted) * factor
    output_tokens = calls * settings.extraction_max_tokens
    dollars = None
    if settings.extraction_model == DEFAULT_MODEL:
        dollars = (
            input_tokens * PRICE_INPUT_PER_MILLION + output_tokens * PRICE_OUTPUT_PER_MILLION
        ) / 1_000_000
    return RecordEstimate(len(counted), sum(counted), calls, input_tokens, output_tokens, dollars)


def describe(estimate: RecordEstimate, model: str) -> str:
    text = (
        f"worst case for {estimate.packets} packet(s): {estimate.calls} model calls, "
        f"{estimate.input_tokens} input tokens, {estimate.output_tokens} output tokens"
    )
    if estimate.dollars is None:
        text += f"; price unknown for model {model}"
    else:
        text += (
            f", ${estimate.dollars:.2f} ({model} at ${PRICE_INPUT_PER_MILLION:g} in and "
            f"${PRICE_OUTPUT_PER_MILLION:g} out per million tokens)"
        )
    return text + (
        f"\ncounted input tokens for one call per packet: {estimate.counted_input_tokens}"
    )


class SelectionError(Exception):
    """The command line names packets that cannot be selected."""


def select_packets(
    packets: Sequence[Packet], folder: Path, settings: ExtractionSettings, args: RecordArgs
) -> list[Packet]:
    """`--force`: all packets. Otherwise the named packets (or all with `--all`)
    whose recording is missing, unreadable or stale; a current one is skipped,
    a failed one included."""
    if args.force and args.ids:
        raise SelectionError("--force records every packet; it does not go with --packet")
    if args.force:
        return list(packets)
    by_id = {p.packet_id: p for p in packets}
    unknown = [i for i in args.ids if i not in by_id]
    if unknown:
        raise SelectionError(f"unknown packet id(s): {', '.join(unknown)}")
    wanted = list(packets) if args.every else [by_id[i] for i in dict.fromkeys(args.ids)]
    recordings = read_recordings(folder)
    return [
        p for p in wanted if packet_problem(p, recordings.get(p.packet_id), settings) is not None
    ]


@dataclass(frozen=True)
class _Attempts:
    reply: ModelReply
    outcome: RunOutcome
    attempts: int
    input_tokens: int
    output_tokens: int


def _call_until_done(
    client: ModelClient, units: Sequence[str], settings: ExtractionSettings
) -> _Attempts:
    """Attempts as production makes them. Raises `ModelCallError` on an API error."""
    used_in = used_out = attempt = 0
    while True:
        attempt += 1
        reply = client.create(units)
        used_in += reply.input_tokens
        used_out += reply.output_tokens
        outcome = attempt_outcome(reply.stop_reason, parse_reply(reply.raw, units))
        done = outcome in (RunOutcome.SUCCEEDED, RunOutcome.REFUSED)
        if done or attempt >= settings.extraction_max_attempts:
            return _Attempts(reply, outcome, attempt, used_in, used_out)


def run_record(
    packets: Sequence[Packet],
    folder: Path,
    settings: ExtractionSettings,
    client: ModelClient,
    count_tokens: CountTokens,
    args: RecordArgs,
    *,
    today: date,
) -> int:
    """Select, estimate, and with `--yes` record. Returns the exit code."""
    try:
        selected = select_packets(packets, folder, settings, args)
    except SelectionError as error:
        print(error)
        return 1
    if not selected:
        print("nothing to record: every selected recording is current")
        return 0

    try:
        counted = [count_tokens(packet_units(p)) for p in selected]
    except ModelCallError as error:
        print(f"count_tokens failed ({error.error_type}). Nothing sent.")
        return 1
    print(describe(worst_case(settings, counted), settings.extraction_model))
    print("selected: " + ", ".join(p.packet_id for p in selected))
    if not args.yes:
        print(f"nothing sent: add --yes to record {len(selected)} packet(s) and spend up to that")
        return 0

    for packet in selected:
        units = packet_units(packet)
        try:
            done = _call_until_done(client, units, settings)
        except ModelCallError as error:
            print(
                f"{packet.packet_id}: API error {error.error_type} "
                f"(request {error.request_id}). Nothing written for it. "
                "Stopping: no later packet is called."
            )
            return 1
        succeeded = done.outcome is RunOutcome.SUCCEEDED
        write_recording(
            folder,
            Recording(
                packet_id=packet.packet_id,
                request_fingerprint=request_fingerprint(build_request(units, settings)),
                prompt_label=PROMPT_LABEL,
                prompt_hash=PROMPT_HASH,
                model=settings.extraction_model,
                effort=settings.extraction_effort,
                max_tokens=settings.extraction_max_tokens,
                max_attempts=settings.extraction_max_attempts,
                recorded_on=today,
                attempts=done.attempts,
                outcome=done.outcome,
                raw_reply=done.reply.raw if succeeded else None,
            ),
        )
        print(
            f"{packet.packet_id}: {done.outcome.value}, {done.attempts} attempt(s), "
            f"{done.input_tokens} input and {done.output_tokens} output tokens"
        )
    return 0

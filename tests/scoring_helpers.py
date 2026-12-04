"""Helpers for scoring tests: fake recordings of real dev packets, in a temp folder."""

from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

from claim_intake.config import ExtractionSettings
from claim_intake.db.states import RunOutcome
from claim_intake.generator.models import Packet
from claim_intake.llm.client import JsonObject
from claim_intake.llm.fake import ScriptedLine, scripted_reply
from claim_intake.llm.prompt import PROMPT_HASH, PROMPT_LABEL
from claim_intake.scoring.files import Recording, write_recording
from claim_intake.scoring.score import current_fingerprint
from conftest import build_extraction_settings
from intake_helpers import dev_packet, packet_lines

RECORDED_ON = date(2026, 12, 3)


def scoring_settings(**overrides: object) -> ExtractionSettings:
    """Settings as CI has them: the defaults, and no key."""
    return build_extraction_settings(anthropic_api_key=None, **overrides)


def dev_packets(count: int = 3) -> list[Packet]:
    return [dev_packet(i) for i in range(count)]


def with_value(lines: Sequence[ScriptedLine], field: str, value: str | None) -> list[ScriptedLine]:
    """The lines with one field's value replaced (None writes `absent`), its citations kept."""
    return [replace(line, value=value) if line.name == field else line for line in lines]


def recording(
    packet: Packet,
    settings: ExtractionSettings,
    *,
    lines: Sequence[ScriptedLine] | None = None,
    raw: JsonObject | None = None,
    outcome: RunOutcome = RunOutcome.SUCCEEDED,
    attempts: int = 1,
) -> Recording:
    """A current recording of `packet`: a perfect answer unless lines or raw are given."""
    if outcome is RunOutcome.SUCCEEDED and raw is None:
        raw = scripted_reply(lines if lines is not None else packet_lines(packet)).raw
    return Recording(
        packet_id=packet.packet_id,
        request_fingerprint=current_fingerprint(packet, settings),
        prompt_label=PROMPT_LABEL,
        prompt_hash=PROMPT_HASH,
        model=settings.extraction_model,
        effort=settings.extraction_effort,
        max_tokens=settings.extraction_max_tokens,
        max_attempts=settings.extraction_max_attempts,
        recorded_on=RECORDED_ON,
        attempts=attempts,
        outcome=outcome,
        raw_reply=raw if outcome is RunOutcome.SUCCEEDED else None,
    )


def write_perfect(folder: Path, packets: Sequence[Packet], settings: ExtractionSettings) -> None:
    for packet in packets:
        write_recording(folder, recording(packet, settings))

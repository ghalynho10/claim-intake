"""Helpers for intake tests: dev packets as request bodies and as scripted replies."""

import json
from functools import cache
from pathlib import Path

from claim_intake.fields import FieldName
from claim_intake.generator.models import Packet, document_text
from claim_intake.generator.pipeline import build_packet
from claim_intake.llm.client import JsonObject
from claim_intake.llm.fake import Cite, ScriptedLine
from claim_intake.llm.prompt import CHOICE_VALUES
from claim_intake.units import split_units, unit_position

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@cache
def dev_packet(index: int = 0) -> Packet:
    """Dev packet `index` (pkt-001 is index 0), built in process from the dev seed."""
    return build_packet(index)


def packet_body(packet: Packet) -> dict[str, str]:
    document = packet.documents[0]
    return {
        "text": document_text(document),
        "kind": document.kind.value,
        "source_ref": document.source_ref,
    }


def expected_positions(packet: Packet) -> dict[FieldName, set[int]]:
    """For each field the document states, the unit positions of its evidence lines."""
    lines = packet.documents[0].lines
    return {
        claim.field: {unit_position(lines, line.index) for line in claim.evidence}
        for claim in packet.documents[0].claims
    }


def packet_lines(packet: Packet) -> list[ScriptedLine]:
    """A perfect answer for the packet: each stated field cited on its evidence units.

    Choice fields answer with the choice word; every other field with the text
    as it appears in the document.
    """
    document = packet.documents[0]
    units = split_units(document_text(document))
    claims = {claim.field: claim for claim in document.claims}
    result: list[ScriptedLine] = []
    for name in FieldName:
        claim = claims.get(name)
        if claim is None:
            result.append(ScriptedLine(name.value, None))
            continue
        value = claim.value if name in CHOICE_VALUES else claim.surface
        positions = sorted({unit_position(document.lines, e.index) for e in claim.evidence})
        cites = [Cite(p, p + 1, units[p]) for p in positions]
        result.append(ScriptedLine(name.value, value, cites))
    return result


def spike_fixture() -> tuple[list[str], JsonObject]:
    """The units and the raw reply of one real spike call (pkt-001-A)."""
    data = json.loads((FIXTURES / "spike_pkt001_reply.json").read_text(encoding="utf-8"))
    return data["units"], data["reply"]

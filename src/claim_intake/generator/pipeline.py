"""The fixed stage order that turns a seed and an index into a verified packet.

Each packet gets its own random generator, seeded from the master seed and its
index, so packet `i` never changes when the set grows. Noise is an argument so
a test can pass one that breaks a protected span and watch generation stop.
"""

import random

from claim_intake.fields import FieldName
from claim_intake.generator.derive import derive_expected
from claim_intake.generator.families import family_spec
from claim_intake.generator.families.base import Line
from claim_intake.generator.hard_cases import (
    case_for,
    forced_facts,
    packet_tags,
    plan_fields,
    plant,
)
from claim_intake.generator.models import (
    Claim,
    ClaimMark,
    Document,
    EvidenceLine,
    Packet,
    PlantedLine,
    family_for,
)
from claim_intake.generator.noise import NoiseFn, apply_noise
from claim_intake.generator.plan import plan_claims
from claim_intake.generator.values import sample_scenario
from claim_intake.generator.verify import PacketVerificationError, verify_packet

DEV_SEED = 2026
DEV_COUNT = 70
DOCUMENT_ID = "doc-1"


def packet_seed(master_seed: int, index: int) -> int:
    """The seed of packet `index`'s own generator."""
    return master_seed * 10_000 + index


def packet_id(index: int) -> str:
    """`pkt-001` for index 0."""
    return f"pkt-{index + 1:03d}"


# Claims of one field come out unmarked first, then by mark in declaration order.
_MARK_ORDER: tuple[ClaimMark | None, ...] = (None, *ClaimMark)


def assemble_claims(rendered: list[Line], final: list[str]) -> list[Claim]:
    """One claim per asserted field and mark, listing every line that carries it,
    with each evidence text taken from the final lines (after noise).

    A field's assertions are grouped by mark, so a planted second claim (spec
    0010) becomes its own claim; within a group every surface must agree.
    """
    claims: list[Claim] = []
    for field in FieldName:
        for mark in _MARK_ORDER:
            carrying = [
                (index, assertion)
                for index, line in enumerate(rendered)
                for assertion in line.assertions
                if assertion.field is field and assertion.mark is mark
            ]
            if not carrying:
                continue
            first = carrying[0][1]
            if any((a.value, a.surface) != (first.value, first.surface) for _, a in carrying):
                raise ValueError(f"field {field} is written with two different surfaces")
            cue = next((a.cue for _, a in carrying if a.cue), "")
            evidence = [EvidenceLine(index=index, text=final[index]) for index, _ in carrying]
            claims.append(
                Claim(
                    field=field,
                    value=first.value,
                    mark=mark,
                    surface=first.surface,
                    cue=cue,
                    evidence=evidence,
                )
            )
    return claims


def planted_lines(rendered: list[Line], final: list[str]) -> tuple[PlantedLine, ...]:
    """Every planted line that is not a claim, with its final text (spec 0010)."""
    return tuple(
        PlantedLine(index=index, text=final[index], values=line.planted_values)
        for index, line in enumerate(rendered)
        if line.planted
    )


def build_packet(index: int, seed: int = DEV_SEED, noise: NoiseFn = apply_noise) -> Packet:
    """Scenario, plan, render, plant, noise, derive, verify: one packet or an error.

    A hard packet (spec 0010) forces facts and fields first, then has its case
    planted into the rendered lines; a starter packet skips both, drawing nothing.
    """
    own_seed = packet_seed(seed, index)
    rng = random.Random(own_seed)
    spec = family_spec(family_for(index))
    case = case_for(index)
    scenario = sample_scenario(index, rng, forced_facts(case))
    forced, omitted = plan_fields(case)
    planned = plan_claims(scenario, index, forced, omitted)
    rendered = plant(case, scenario, spec.family, spec.render(scenario, planned, rng), rng)
    before = [line.text for line in rendered]
    final = noise(rendered, rng)
    pid = packet_id(index)
    if len(final) != len(rendered):
        raise PacketVerificationError(pid, ["noise: line count changed"])
    claims = assemble_claims(rendered, final)
    document = Document(
        document_id=DOCUMENT_ID,
        source_ref=f"{pid}/{DOCUMENT_ID}",
        kind=spec.kind,
        lines=final,
        claims=claims,
        planted=planted_lines(rendered, final),
    )
    packet = Packet(
        packet_id=pid,
        family=spec.family,
        tags=packet_tags(case),
        seed=own_seed,
        scenario=scenario,
        documents=[document],
        expected=derive_expected(scenario, claims),
    )
    problems = verify_packet(packet, before)
    if problems:
        raise PacketVerificationError(pid, problems)
    return packet


def generate_dataset(
    seed: int = DEV_SEED, count: int = DEV_COUNT, noise: NoiseFn = apply_noise
) -> list[Packet]:
    """Build and verify `count` packets; any failure raises before anything is returned."""
    return [build_packet(index, seed, noise) for index in range(count)]

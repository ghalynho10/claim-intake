"""Packet files round trip and the write rules (spec 0003, AC-2, AC-8; spec 0010,
AC-2, AC-4)."""

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from claim_intake.fields import FieldName
from claim_intake.generator.io import (
    OutputNotEmptyError,
    dataset_digest,
    packet_hash,
    packet_to_bytes,
    read_packet,
    write_packets,
)
from claim_intake.generator.models import (
    Claim,
    ClaimMark,
    Document,
    EvidenceLine,
    ExpectedField,
    Packet,
    PacketTag,
    PlantedLine,
    Scenario,
    Tag,
    document_text,
)
from claim_intake.generator.pipeline import build_packet, generate_dataset


@pytest.fixture(scope="module")
def packet() -> Packet:
    return build_packet(0)


def test_packet_shape(packet: Packet) -> None:
    assert packet.packet_id == "pkt-001"
    assert len(packet.documents) == 1
    doc = packet.documents[0]
    assert doc.document_id == "doc-1"
    assert doc.source_ref == "pkt-001/doc-1"
    assert [e.field for e in packet.expected] == list(FieldName)
    assert {e.status.value for e in packet.expected} <= {"found", "absent"}


def test_written_file_reads_back_equal(packet: Packet, tmp_path: Path) -> None:
    [path] = write_packets([packet], tmp_path)
    assert path.name == "pkt-001.json"
    assert read_packet(path) == packet
    raw = path.read_bytes()
    assert raw == packet_to_bytes(packet)
    assert raw.endswith(b"}\n")


def test_lines_join_into_the_document_text(packet: Packet) -> None:
    doc = packet.documents[0]
    assert document_text(doc).split("\n") == doc.lines


def test_file_keys_follow_the_packet_shape_order(packet: Packet) -> None:
    # covers: AC-8 (fixed key order, so the bytes are stable)
    data = json.loads(packet_to_bytes(packet))
    assert list(data) == ["packet_id", "family", "seed", "scenario", "documents", "expected"]
    assert list(data["scenario"]) == [field.value for field in FieldName]
    doc = data["documents"][0]
    assert list(doc) == ["document_id", "source_ref", "kind", "lines", "claims"]
    assert list(doc["claims"][0]) == ["field", "value", "surface", "cue", "evidence"]
    assert list(doc["claims"][0]["evidence"][0]) == ["index", "text"]
    assert list(data["expected"][0]) == ["field", "status", "value", "evidence"]


def test_digest_does_not_depend_on_the_order_packets_are_passed() -> None:
    # covers: AC-1 (SHA 256 over each packet's bytes in id order)
    packets = generate_dataset(count=3)
    assert dataset_digest(packets[::-1]) == dataset_digest(packets)
    expected = hashlib.sha256(b"".join(packet_to_bytes(p) for p in packets)).hexdigest()
    assert dataset_digest(packets) == expected
    assert packet_hash(packets[0]) == hashlib.sha256(packet_to_bytes(packets[0])).hexdigest()


def test_refuses_a_folder_with_packets_unless_forced(packet: Packet, tmp_path: Path) -> None:
    write_packets([packet], tmp_path)
    stray = tmp_path / "pkt-099.json"
    stray.write_text("{}")
    other = tmp_path / "notes.txt"
    other.write_text("keep me")
    with pytest.raises(OutputNotEmptyError):
        write_packets([packet], tmp_path)
    write_packets([packet], tmp_path, force=True)
    assert not stray.exists()
    assert other.exists()
    assert sorted(p.name for p in tmp_path.glob("pkt-*.json")) == ["pkt-001.json"]


# --- spec 0010: the hard case fields --------------------------------------------------


def test_only_the_hard_case_fields_have_defaults() -> None:
    """covers: spec 0010 AC-2. Files leave out default values, so a field with a
    default would vanish from the bytes whenever it held its default. Only the
    three hard case fields (and a planted line's empty `values`) may have one."""
    with_default = {
        f"{model.__name__}.{name}"
        for model in (
            Scenario,
            EvidenceLine,
            Claim,
            PlantedLine,
            Document,
            ExpectedField,
            PacketTag,
            Packet,
        )
        for name, info in model.model_fields.items()
        if not info.is_required()
    }
    assert with_default == {"Claim.mark", "PlantedLine.values", "Document.planted", "Packet.tags"}


def test_a_starter_packet_writes_no_hard_case_key(packet: Packet) -> None:
    """covers: spec 0010 AC-2. The existing key order is unchanged, and no None
    or empty value of an existing field is dropped (pkt-001 has absent fields)."""
    data = json.loads(packet_to_bytes(packet))
    assert list(data) == ["packet_id", "family", "seed", "scenario", "documents", "expected"]
    assert list(data["scenario"]) == [field.value for field in FieldName]
    assert any(e["value"] is None and e["evidence"] == [] for e in data["expected"])
    assert "planted" not in data["documents"][0]
    assert all("mark" not in claim for claim in data["documents"][0]["claims"])


def test_tags_marks_and_planted_lines_round_trip(packet: Packet, tmp_path: Path) -> None:
    """covers: spec 0010 AC-4. A packet names its tag and the fields it counts."""
    doc = packet.documents[0]
    marked = doc.claims[0].model_copy(update={"mark": ClaimMark.WRONG})
    planted = PlantedLine(index=1, text="planted", values=((FieldName.POLICY_NUMBER, "QQ1"),))
    tagged = packet.model_copy(
        update={
            "tags": (PacketTag(tag=Tag.CONFLICTING_DATES, fields=(FieldName.LOSS_DATE,)),),
            "documents": [
                doc.model_copy(update={"claims": [marked, *doc.claims[1:]], "planted": (planted,)})
            ],
        }
    )
    [path] = write_packets([tagged], tmp_path)
    back = read_packet(path)
    assert back == tagged
    data = json.loads(path.read_bytes())
    assert list(data)[:3] == ["packet_id", "family", "tags"]
    assert data["tags"] == [{"tag": "conflicting_dates", "fields": ["loss_date"]}]
    assert data["documents"][0]["claims"][0]["mark"] == "wrong"


@pytest.mark.parametrize(
    ("value", "mark", "ok"),
    [
        ("x", None, True),
        ("x", ClaimMark.WRONG, True),
        (None, ClaimMark.UNREADABLE, True),
        (None, None, False),
        (None, ClaimMark.CONFLICTING, False),
        ("x", ClaimMark.UNREADABLE, False),
    ],
)
def test_a_claim_has_no_value_exactly_when_unreadable(
    value: str | None, mark: ClaimMark | None, ok: bool
) -> None:
    """covers: spec 0010 Data model (`Claim.value` null only when `unreadable`)."""
    args = {"field": FieldName.LOSS_DATE, "value": value, "mark": mark}
    if ok:
        Claim(**args, surface="s", cue="", evidence=[])
    else:
        with pytest.raises(ValidationError, match="unreadable"):
            Claim(**args, surface="s", cue="", evidence=[])

"""Cutting documents into units, and mapping packet lines to unit positions."""

import pytest

from claim_intake.generator.models import document_text
from claim_intake.generator.pipeline import DEV_COUNT
from claim_intake.units import split_units, unit_position
from intake_helpers import dev_packet


def test_blank_lines_are_dropped_and_others_kept_exactly() -> None:
    text = "First line  \n\n   \nSecond  line\t\n\tThird"
    assert split_units(text) == ["First line  ", "Second  line\t", "\tThird"]


def test_crlf_is_normalised() -> None:
    assert split_units("a\r\nb\r\n\r\nc") == ["a", "b", "c"]


def test_no_non_blank_line_gives_no_unit() -> None:
    assert split_units("") == []
    assert split_units(" \n\t\n") == []


def test_position_counts_non_blank_lines_before() -> None:
    lines = ["a", "", "b", "  ", "c"]
    assert [unit_position(lines, i) for i in (0, 2, 4)] == [0, 1, 2]


def test_repeated_line_maps_by_position_not_text() -> None:
    lines = ["Thanks", "", "Body", "Thanks"]
    assert unit_position(lines, 0) == 0
    assert unit_position(lines, 3) == 2


def test_blank_line_has_no_position() -> None:
    with pytest.raises(ValueError, match="blank"):
        unit_position(["a", "", "b"], 1)


@pytest.mark.parametrize("index", range(DEV_COUNT))
def test_every_evidence_line_maps_to_a_unit_with_its_text(index: int) -> None:
    """Spec 0003 line 288: packet line indexes count blank lines, unit positions do not."""
    document = dev_packet(index).documents[0]
    units = split_units(document_text(document))
    for claim in document.claims:
        for line in claim.evidence:
            assert units[unit_position(document.lines, line.index)] == line.text

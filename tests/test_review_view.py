"""The pure display rules behind the pages (spec 0007, AC-1, AC-3, AC-6). No fakes."""

import uuid
from datetime import UTC, datetime, timedelta, timezone

import pytest

from claim_intake.db.queue import NEEDS_ATTENTION
from claim_intake.db.states import ClaimStatus, EvidenceStatus
from claim_intake.ui.pages import (
    CLAIM_STATUS_TEXT,
    EVIDENCE_TEXT,
    QUEUE_ATTENTION_TEXT,
    STATUS_CLASS,
    attention_text,
    format_time,
    is_changed,
    join_words,
    lines_text,
    model_text,
    queue_attention_text,
    short_id,
)


@pytest.mark.parametrize(
    ("model", "typed", "changed"),
    [
        ("Ana", "Ana", False),
        ("Ana", "  Ana ", False),
        (None, "", False),
        (None, "   ", False),
        ("", None, False),
        ("Ana", "Anna", True),
        (None, "x", True),
        ("Ana", "", True),
    ],
)
def test_is_changed_compares_trimmed_values(
    model: str | None, typed: str | None, changed: bool
) -> None:
    assert is_changed(model, typed) is changed


def test_short_id_is_the_last_eight_hex_characters() -> None:
    claim_id = uuid.UUID("01a242f3-8b84-7765-814b-62f9eded566b")
    assert short_id(claim_id) == "eded566b"


def test_times_are_shown_in_utc() -> None:
    moment = datetime(2026, 6, 14, 4, 12, 30, tzinfo=timezone(timedelta(hours=-5)))
    long = format_time(moment, with_year=True)
    assert long.text == "14 Jun 2026, 09:12 UTC"
    assert long.iso == "2026-06-14T09:12:30Z"
    short = format_time(datetime(2026, 6, 13, 20, 9, tzinfo=UTC), with_year=False)
    assert short.text == "13 Jun, 20:09"


def test_attention_words() -> None:
    assert attention_text(0) == "No fields need attention"
    assert attention_text(1) == "1 field needs attention"
    assert attention_text(4) == "4 fields need attention"
    assert queue_attention_text(ClaimStatus.PENDING_REVIEW, 0) == "None"
    assert queue_attention_text(ClaimStatus.PENDING_REVIEW, 1) == "1 field"
    assert queue_attention_text(ClaimStatus.PENDING_REVIEW, 3) == "3 fields"
    assert queue_attention_text(ClaimStatus.APPROVED, 0) == "Save to retry"
    assert queue_attention_text(ClaimStatus.EXTRACTING, 0) == "Not ready yet"
    assert queue_attention_text(ClaimStatus.SAVED, 0) == "Decided"
    assert queue_attention_text(ClaimStatus.REJECTED, 0) == "Decided"
    assert queue_attention_text(ClaimStatus.FAILED, 0) == "No fields"


def test_line_note_words() -> None:
    assert lines_text([]) == "no line"
    assert lines_text([8]) == "line 8"
    assert lines_text([8, 9]) == "lines 8 and 9"
    assert lines_text([8, 9, 12]) == "lines 8, 9 and 12"
    assert join_words(["A"]) == "A"
    assert model_text(" 2026 ") == "The model read: 2026"
    assert model_text(None) == "The model left it empty."


def test_every_status_has_words_and_a_class() -> None:
    """Status as text: a status with no words would fail the page render."""
    assert set(CLAIM_STATUS_TEXT) == set(ClaimStatus) == set(STATUS_CLASS)
    assert set(EVIDENCE_TEXT) == set(EvidenceStatus)
    assert set(QUEUE_ATTENTION_TEXT) == set(ClaimStatus) - {ClaimStatus.PENDING_REVIEW}
    assert all(text.strip() for text in [*CLAIM_STATUS_TEXT.values(), *EVIDENCE_TEXT.values()])


def test_needs_attention_is_every_status_but_found() -> None:
    assert set(EvidenceStatus) - {EvidenceStatus.FOUND} == NEEDS_ATTENTION

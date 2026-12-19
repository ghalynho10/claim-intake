"""Evidence states in the parser (spec 0011, AC-1 to AC-7), and the fake's
state lines that drive them.

Pure: plain reply JSON in, `ParsedField` out.
"""

import pytest

from claim_intake.db.states import EvidenceStatus
from claim_intake.fields import FieldName
from claim_intake.llm.fake import Cite, reply_content, state_line

UNITS = [
    "The crash was on 3 May.",
    "Later in the email: it was 5 May.",
    "The driver was J. Smith.",
    "~~~ smudged ~~~",
]
DATE = FieldName.LOSS_DATE
STATES = [EvidenceStatus.CONFLICTING, EvidenceStatus.AMBIGUOUS, EvidenceStatus.UNREADABLE]


def _cite(position: int) -> Cite:
    return Cite(position, position + 1, UNITS[position])


@pytest.mark.parametrize("state", STATES)
def test_the_fake_writes_a_state_word_in_the_real_reply_shape(state: EvidenceStatus) -> None:
    content = reply_content([state_line(DATE.value, state, [_cite(0), _cite(1)])])
    assert content[0] == {"text": f"{DATE.value}: ", "type": "text"}
    assert content[1]["text"] == state.value
    citations = content[1]["citations"]
    assert isinstance(citations, list)
    assert [c["start_block_index"] for c in citations] == [0, 1]


def test_the_fake_writes_an_uncited_state_word_inline() -> None:
    content = reply_content([state_line(DATE.value, EvidenceStatus.AMBIGUOUS)])
    assert content == [{"text": f"{DATE.value}: ambiguous", "type": "text"}]


@pytest.mark.parametrize("state", [EvidenceStatus.FOUND, EvidenceStatus.ABSENT])
def test_the_fake_refuses_found_or_absent_as_a_state(state: EvidenceStatus) -> None:
    with pytest.raises(ValueError, match="state line"):
        state_line(DATE.value, state)

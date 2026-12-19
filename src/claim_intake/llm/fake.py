"""A scripted `ModelClient` for tests, so CI never spends tokens.

Its replies copy the shape the real API sends (spike 0005): each field name sits
in an uncited text block and each cited value alone in its own block, for example
`'policy_number: absent\\nreporter_name: '`, then `'Tariq Whitfield'` with its
citation, then `'\\nreporter_contact: '`. The fake never builds SDK objects.

A state answer (spec 0011) is written the same way: `state_line` puts the state
word where a value would go, cited on the lines that show the state, so tests
and the browser tests drive `conflicting`, `ambiguous` and `unreadable` without
a paid call.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

from claim_intake.db.states import EvidenceStatus
from claim_intake.llm.client import JsonObject, ModelCallError, ModelReply

FAKE_MODEL = "fake-model"


@dataclass(frozen=True)
class Cite:
    """One citation to script: units `[start, end)` and the text the API would quote."""

    start: int
    end: int
    cited_text: str
    document_index: int = 0
    type: str = "content_block_location"

    def to_json(self) -> JsonObject:
        return {
            "cited_text": self.cited_text,
            "document_index": self.document_index,
            "document_title": None,
            "end_block_index": self.end,
            "start_block_index": self.start,
            "type": self.type,
        }


@dataclass(frozen=True)
class ScriptedLine:
    """One `name: value` line. No value writes `absent`; no cites leaves it uncited."""

    name: str
    value: str | None
    cites: Sequence[Cite] = ()


def state_line(name: str, state: EvidenceStatus, cites: Sequence[Cite] = ()) -> ScriptedLine:
    """A line naming an evidence state: `name: conflicting`, its word cited on
    `cites`. No cites leaves the word uncited, as a model that quotes nothing."""
    if state in (EvidenceStatus.FOUND, EvidenceStatus.ABSENT):
        raise ValueError("a state line names conflicting, ambiguous or unreadable")
    return ScriptedLine(name, state.value, cites)


def reply_content(lines: Sequence[ScriptedLine]) -> list[JsonObject]:
    """Content blocks in the real API's shape for these lines."""
    blocks: list[JsonObject] = []
    buffer = ""
    for i, line in enumerate(lines):
        buffer += ("\n" if i else "") + f"{line.name}: "
        if line.value is None:
            buffer += "absent"
        elif not line.cites:
            buffer += line.value
        else:
            if buffer:
                blocks.append({"text": buffer, "type": "text"})
            buffer = ""
            blocks.append(
                {
                    "citations": [cite.to_json() for cite in line.cites],
                    "text": line.value,
                    "type": "text",
                }
            )
    if buffer:
        blocks.append({"text": buffer, "type": "text"})
    return blocks


def make_reply(
    content: Sequence[JsonObject],
    *,
    stop_reason: str | None = "end_turn",
    model: str = FAKE_MODEL,
    input_tokens: int = 1000,
    output_tokens: int = 500,
    request_id: str | None = "req_fake",
) -> ModelReply:
    """A `ModelReply` whose `raw` looks like `Message.model_dump(mode="json")`."""
    raw: JsonObject = {
        "id": "msg_fake",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": list(content),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "stop_details": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }
    return ModelReply(
        model=model,
        stop_reason=stop_reason,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        request_id=request_id,
        raw=raw,
    )


def scripted_reply(
    lines: Sequence[ScriptedLine], *, stop_reason: str | None = "end_turn"
) -> ModelReply:
    """A reply holding these field lines in the real shape."""
    return make_reply(reply_content(lines), stop_reason=stop_reason)


@dataclass
class FakeModelClient:
    """Returns its script one item per call; an error item is raised instead."""

    script: Sequence[ModelReply | ModelCallError]
    calls: int = 0
    received: list[list[str]] = field(default_factory=list)

    def create(self, units: Sequence[str]) -> ModelReply:
        if self.calls >= len(self.script):
            raise RuntimeError("the fake model client has no scripted reply left")
        item = self.script[self.calls]
        self.calls += 1
        self.received.append(list(units))
        if isinstance(item, ModelCallError):
            raise item
        return item

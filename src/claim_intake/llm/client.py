"""The model client seam: one Protocol, one reply type, one error.

The real Anthropic client and the test fake both return `ModelReply`, whose
`raw` is the full API response as plain JSON. The parser reads only `raw`, so a
live reply, a scripted reply and a stored `raw_reply` all take the same path.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

JsonObject = dict[str, object]


@dataclass(frozen=True)
class ModelReply:
    """What one model call returned, already reduced to plain data."""

    model: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    request_id: str | None
    raw: JsonObject


class ModelCallError(Exception):
    """A call that ended with no usable reply, after the SDK's own retries.

    Carries the exception class name and the request id only. The original
    message is dropped on purpose: it can echo request details.
    """

    def __init__(self, error_type: str, request_id: str | None = None) -> None:
        super().__init__(error_type)
        self.error_type = error_type
        self.request_id = request_id


class ModelClient(Protocol):
    """Asks the model for the claim fields of one document, given as its units."""

    def create(self, units: Sequence[str]) -> ModelReply:
        """One attempt. Raises `ModelCallError` when no reply comes back."""
        ...

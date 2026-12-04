"""The real `ModelClient`: the Anthropic Messages API with citations on.

The request shape follows the citations spike (spike 0005, variant A): one
document block whose source is `content`, one text block per evidence unit,
citations enabled, then the one line instruction. Model, effort, `max_tokens`,
timeout and retries come from settings. Thinking is not set, so the model's
default applies and its tokens count against `max_tokens`. No streaming, no
caching.

Errors: every SDK error (`anthropic.AnthropicError`) becomes one
`ModelCallError` carrying only the class name and the request id. The SDK's
message is dropped, because it can echo request details.
"""

import hashlib
import json
from collections.abc import Sequence
from typing import TypedDict

import anthropic
from anthropic.types import DocumentBlockParam, Message, MessageParam, OutputConfigParam

from claim_intake.config import ExtractionSettings
from claim_intake.llm.client import ModelCallError, ModelReply
from claim_intake.llm.prompt import INSTRUCTION, SYSTEM_PROMPT


class MessageRequest(TypedDict):
    """The whole body `create` sends: the one definition of an extraction request."""

    model: str
    max_tokens: int
    system: str
    messages: list[MessageParam]
    output_config: OutputConfigParam


def request_messages(units: Sequence[str]) -> list[MessageParam]:
    """The user turn: the document as one citable block per unit, then the instruction.

    Block index i is unit position i, which is how a citation's
    `start_block_index` and `end_block_index` map back to units.
    """
    document: DocumentBlockParam = {
        "type": "document",
        "source": {
            "type": "content",
            "content": [{"type": "text", "text": unit} for unit in units],
        },
        "citations": {"enabled": True},
    }
    return [{"role": "user", "content": [document, {"type": "text", "text": INSTRUCTION}]}]


def build_request(units: Sequence[str], settings: ExtractionSettings) -> MessageRequest:
    """The exact body `create` sends for this document and these settings.

    Pure and keyless, so the scorer can rebuild it to tell whether a stored
    recording still answers the request the current code would send.
    """
    return {
        "model": settings.extraction_model,
        "max_tokens": settings.extraction_max_tokens,
        "system": SYSTEM_PROMPT,
        "messages": request_messages(units),
        "output_config": {"effort": settings.extraction_effort},
    }


def request_fingerprint(body: MessageRequest) -> str:
    """The SHA 256 of the body as canonical JSON (sorted keys, no spaces).

    Any change to the prompt, the document, the model, effort or `max_tokens`
    changes it, so it names one request exactly.
    """
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def to_reply(message: Message) -> ModelReply:
    """Reduce an SDK message to plain data, so the parser never sees SDK objects."""
    return ModelReply(
        model=message.model,
        stop_reason=message.stop_reason,
        input_tokens=message.usage.input_tokens,
        output_tokens=message.usage.output_tokens,
        request_id=message._request_id,
        raw=message.model_dump(mode="json"),
    )


class AnthropicModelClient:
    """One attempt per `create`; the SDK's own retries happen inside it."""

    def __init__(self, settings: ExtractionSettings) -> None:
        key = settings.anthropic_api_key
        if key is None:
            raise ValueError("AnthropicModelClient needs ANTHROPIC_API_KEY")
        self._settings = settings
        self._client = anthropic.Anthropic(
            api_key=key.get_secret_value(),
            max_retries=settings.anthropic_max_retries,
            timeout=float(settings.anthropic_timeout_seconds),
        )

    def create(self, units: Sequence[str]) -> ModelReply:
        body = build_request(units, self._settings)
        try:
            message = self._client.messages.create(**body)
        except anthropic.AnthropicError as error:
            # `from None`: the SDK's message stays out of any traceback.
            raise ModelCallError(type(error).__name__, getattr(error, "request_id", None)) from None
        return to_reply(message)

    def count_input_tokens(self, units: Sequence[str]) -> int:
        """Input tokens for this document with the exact system and messages
        `create` sends (its body less `max_tokens`, which counting does not take).
        Free: `count_tokens` makes no model call."""
        body = build_request(units, self._settings)
        try:
            counted = self._client.messages.count_tokens(
                model=body["model"],
                system=body["system"],
                messages=body["messages"],
                output_config=body["output_config"],
            )
        except anthropic.AnthropicError as error:
            raise ModelCallError(type(error).__name__, getattr(error, "request_id", None)) from None
        return counted.input_tokens

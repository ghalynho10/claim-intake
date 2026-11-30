"""The real Anthropic client, without the network (spec 0004, build step 8).

A mock transport stands in for the API, so these tests check the exact request
body the SDK sends and how replies and errors come back, for free. The paid
check against the real API is `test_live.py`, run only with `-m live`.
"""

import json
import secrets
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.api.app import create_app
from claim_intake.config import DEFAULT_MODEL, ExtractionSettings, Settings
from claim_intake.llm.anthropic_client import AnthropicModelClient, request_messages
from claim_intake.llm.client import ModelCallError
from claim_intake.llm.parse import parse_reply
from claim_intake.llm.prompt import INSTRUCTION, SYSTEM_PROMPT
from conftest import build_settings
from intake_helpers import spike_fixture

Handler = Callable[[httpx2.Request], httpx2.Response]


def _settings(**overrides: object) -> ExtractionSettings:
    values: dict[str, object] = {
        "anthropic_api_key": SecretStr(secrets.token_hex(8)),
        "extraction_model": DEFAULT_MODEL,
        "extraction_effort": "medium",
        "extraction_max_tokens": 2000,
        "extraction_max_attempts": 2,
        "anthropic_max_retries": 0,
        "anthropic_timeout_seconds": 60,
        "max_document_chars": 5000,
    }
    values.update(overrides)
    return ExtractionSettings(_env_file=None, **values)  # type: ignore[arg-type]


def _client(handler: Handler, settings: ExtractionSettings | None = None) -> AnthropicModelClient:
    client = AnthropicModelClient(settings or _settings())
    transport = httpx2.Client(transport=httpx2.MockTransport(handler))
    client._client = client._client.with_options(http_client=transport)
    return client


def _spike_response(sent: list[dict[str, Any]]) -> Handler:
    _, raw = spike_fixture()

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=raw, headers={"request-id": "req_mock"})

    return handler


def test_the_document_is_one_citable_block_per_unit_then_the_instruction() -> None:
    assert request_messages(["First line.", "  Second  line"]) == [
        {
            "role": "user",
            "content": [
                {
                    "type": "document",
                    "source": {
                        "type": "content",
                        "content": [
                            {"type": "text", "text": "First line."},
                            {"type": "text", "text": "  Second  line"},
                        ],
                    },
                    "citations": {"enabled": True},
                },
                {"type": "text", "text": INSTRUCTION},
            ],
        }
    ]


def test_create_sends_the_settings_and_prompt_and_no_thinking_or_stream() -> None:
    units, _ = spike_fixture()
    sent: list[dict[str, Any]] = []
    settings = _settings(extraction_effort="high", extraction_max_tokens=3000)
    _client(_spike_response(sent), settings).create(units)

    [body] = sent
    assert body == {
        "model": DEFAULT_MODEL,
        "max_tokens": 3000,
        "system": SYSTEM_PROMPT,
        "messages": request_messages(units),
        "output_config": {"effort": "high"},
    }


def test_a_reply_becomes_plain_data_that_parses_like_the_stored_spike() -> None:
    units, raw = spike_fixture()
    reply = _client(_spike_response([])).create(units)

    usage = raw["usage"]
    assert isinstance(usage, dict)
    assert reply.model == raw["model"]
    assert reply.stop_reason == raw["stop_reason"]
    assert (reply.input_tokens, reply.output_tokens) == (
        usage["input_tokens"],
        usage["output_tokens"],
    )
    assert reply.request_id == "req_mock"
    assert parse_reply(reply.raw, units) == parse_reply(raw, units)


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (400, "BadRequestError"),
        (401, "AuthenticationError"),
        (429, "RateLimitError"),
        (529, "OverloadedError"),
    ],
)
def test_an_error_reply_becomes_a_model_call_error_with_name_and_request_id_only(
    status: int, error_type: str
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        body = {"type": "error", "error": {"type": "x", "message": "echo of Tariq Whitfield"}}
        return httpx2.Response(status, json=body, headers={"request-id": "req_err"})

    with pytest.raises(ModelCallError) as caught:
        _client(handler).create(["Tariq Whitfield"])
    error = caught.value
    assert (error.error_type, error.request_id) == (error_type, "req_err")
    assert "Tariq" not in str(error)
    assert error.__cause__ is None
    assert error.__suppress_context__ is True


def test_a_connection_failure_becomes_a_model_call_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(ModelCallError) as caught:
        _client(handler).create(["a line"])
    assert caught.value.error_type == "APIConnectionError"
    assert caught.value.request_id is None


def test_timeout_and_retries_come_from_settings() -> None:
    client = AnthropicModelClient(_settings(anthropic_timeout_seconds=45, anthropic_max_retries=3))
    assert client._client.timeout == 45.0
    assert client._client.max_retries == 3


def test_the_client_needs_a_key() -> None:
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        AnthropicModelClient(_settings(anthropic_api_key=None))


def test_count_input_tokens_sends_what_create_sends() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/messages/count_tokens"
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json={"input_tokens": 1234})

    assert _client(handler).count_input_tokens(["A line."]) == 1234
    assert sent == [
        {
            "model": DEFAULT_MODEL,
            "system": SYSTEM_PROMPT,
            "messages": request_messages(["A line."]),
            "output_config": {"effort": "medium"},
        }
    ]


def test_with_a_key_and_no_client_given_the_app_builds_the_real_client(
    settings: Settings, sessions: sessionmaker[Session]
) -> None:
    """Building the client makes no call; the graph is ready for intake."""
    app = create_app(
        build_settings(settings.database_url), sessions=sessions, run_startup_sweep=False
    )
    with TestClient(app):
        assert app.state.graph is not None


def test_without_a_key_the_app_has_no_graph(
    settings: Settings, sessions: sessionmaker[Session]
) -> None:
    app = create_app(
        build_settings(settings.database_url, anthropic_api_key=None),
        sessions=sessions,
        run_startup_sweep=False,
    )
    with TestClient(app):
        assert app.state.graph is None

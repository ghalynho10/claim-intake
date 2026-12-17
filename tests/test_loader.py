"""The loader command (spec 0004, AC-10). Nothing here spends money: posts go
to a stand in, a local stdlib server, or the test app with the fake client."""

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from claim_intake.config import ExtractionSettings, request_timeout_seconds
from claim_intake.db.models import Claim
from claim_intake.generator.pipeline import DEV_COUNT
from claim_intake.llm.fake import scripted_reply
from claim_intake.loader import (
    JsonBody,
    LoaderTimeout,
    describe,
    http_post,
    run,
    worst_case,
)
from conftest import ROOT, IntakeFactory, build_extraction_settings
from intake_helpers import dev_packet, packet_body, packet_lines


class Recorder:
    """A stand in for the HTTP post: records each call, answers from a script."""

    def __init__(self, *answers: tuple[int, JsonBody] | Exception) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, JsonBody, float]] = []

    def __call__(self, url: str, body: JsonBody, timeout: float) -> tuple[int, JsonBody]:
        self.calls.append((url, body, timeout))
        answer = self.answers.pop(0) if self.answers else (201, {"id": "x", "fields": []})
        if isinstance(answer, Exception):
            raise answer
        return answer


SETTINGS = build_extraction_settings(anthropic_max_retries=2)


# --- the timeout and the worst case, pinned ----------------------------------


@pytest.mark.parametrize(
    ("attempts", "retries", "timeout", "expected"),
    [
        (2, 2, 60, 360 + 32 + 39.2),  # the defaults: about 431 seconds
        (3, 3, 120, 1440 + 72 + 151.2),  # the largest allowed: about 28 minutes
        (1, 0, 15, 15 + 0 + 30),  # the smallest: the 30 second margin wins
    ],
)
def test_request_timeout_is_calls_plus_pauses_plus_margin(
    attempts: int, retries: int, timeout: int, expected: float
) -> None:
    settings = build_extraction_settings(
        extraction_max_attempts=attempts,
        anthropic_max_retries=retries,
        anthropic_timeout_seconds=timeout,
    )
    assert request_timeout_seconds(settings) == pytest.approx(expected)


def test_worst_case_counts_every_try_at_its_ceiling() -> None:
    """2 attempts x 3 tries = 6 calls a claim, each at 1,800 + 5,000 input tokens
    and 2,000 output tokens: $0.2016 a claim at $2 and $10 per million."""
    one = worst_case(SETTINGS, 1)
    assert (one.calls, one.input_tokens, one.output_tokens) == (6, 40_800, 12_000)
    assert one.dollars == pytest.approx(0.2016)
    twenty = worst_case(SETTINGS, 20)
    assert twenty.calls == 120
    assert twenty.dollars == pytest.approx(4.032)
    assert "$0.20" in describe(one, SETTINGS.extraction_model)


def test_another_model_gets_tokens_and_price_unknown() -> None:
    settings = build_extraction_settings(extraction_model="claude-opus-5-5")
    estimate = worst_case(settings, 1)
    assert estimate.dollars is None
    text = describe(estimate, settings.extraction_model)
    assert "price unknown for model claude-opus-5-5" in text
    assert "$" not in text
    assert str(estimate.input_tokens) in text


# --- the command line --------------------------------------------------------


def test_without_yes_it_prints_the_cost_and_posts_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    send = Recorder()
    assert run(["--packet", "pkt-001"], SETTINGS, send) == 0
    out = capsys.readouterr().out
    assert "worst case for 1 claim(s): 6 model calls" in out
    assert "nothing sent" in out
    assert send.calls == []


def test_another_model_still_needs_yes(capsys: pytest.CaptureFixture[str]) -> None:
    send = Recorder()
    settings = build_extraction_settings(extraction_model="claude-opus-5-5")
    assert run(["--all"], settings, send) == 0
    assert "price unknown" in capsys.readouterr().out
    assert send.calls == []


def test_only_the_named_packets_are_posted_in_order_and_once() -> None:
    send = Recorder()
    argv = ["--packet", "pkt-003", "--packet", "pkt-001", "--packet", "pkt-003", "--yes"]
    assert run(argv, SETTINGS, send) == 0
    assert [body["source_ref"] for _, body, _ in send.calls] == ["pkt-003/doc-1", "pkt-001/doc-1"]
    url, body, timeout = send.calls[0]
    assert url == "http://127.0.0.1:8000/api/claims"
    assert body == packet_body(dev_packet(2))
    assert timeout == request_timeout_seconds(SETTINGS)


def test_all_posts_every_dev_packet_to_the_given_base_url() -> None:
    send = Recorder()
    assert run(["--all", "--yes", "--base-url", "http://localhost:9000/"], SETTINGS, send) == 0
    assert len(send.calls) == DEV_COUNT
    assert {url for url, _, _ in send.calls} == {"http://localhost:9000/api/claims"}


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--yes"],
        ["--all", "--packet", "pkt-001"],
        ["--packet", "pkt-999"],
    ],
)
def test_a_bad_command_line_exits_2_and_posts_nothing(argv: list[str]) -> None:
    send = Recorder()
    with pytest.raises(SystemExit) as exited:
        run(argv, SETTINGS, send)
    assert exited.value.code == 2
    assert send.calls == []


def test_a_reply_other_than_201_stops_the_run_with_exit_1(
    capsys: pytest.CaptureFixture[str],
) -> None:
    send = Recorder((503, {"detail": "extraction is not configured"}))
    assert run(["--packet", "pkt-001", "--packet", "pkt-002", "--yes"], SETTINGS, send) == 1
    assert len(send.calls) == 1
    assert "pkt-001: HTTP 503, extraction is not configured. Stopping." in capsys.readouterr().out


def test_a_validation_detail_is_not_printed(capsys: pytest.CaptureFixture[str]) -> None:
    """FastAPI's 422 detail can echo the submitted text, so only its status shows."""
    echo = {"detail": [{"msg": "bad", "input": "Tariq Whitfield wrote this"}]}
    send = Recorder((422, echo))
    assert run(["--packet", "pkt-001", "--yes"], SETTINGS, send) == 1
    out = capsys.readouterr().out
    assert "pkt-001: HTTP 422. Stopping." in out
    assert "Tariq" not in out


def test_a_timeout_stops_the_run_and_names_the_claim(capsys: pytest.CaptureFixture[str]) -> None:
    send = Recorder(LoaderTimeout())
    assert run(["--packet", "pkt-001", "--packet", "pkt-002", "--yes"], SETTINGS, send) == 1
    assert len(send.calls) == 1
    out = capsys.readouterr().out
    assert "pkt-001: no reply after 431 s" in out
    assert "may still finish this claim (pkt-001/doc-1)" in out
    assert "no further document posted" in out


@pytest.mark.parametrize(
    "error",
    [
        ConnectionRefusedError(),
        # What `http_post` really raises: urllib wraps the socket error.
        urllib.error.URLError(ConnectionRefusedError()),
    ],
)
def test_an_unreachable_server_stops_the_run(
    capsys: pytest.CaptureFixture[str], error: OSError
) -> None:
    send = Recorder(error)
    assert run(["--packet", "pkt-001", "--packet", "pkt-002", "--yes"], SETTINGS, send) == 1
    assert len(send.calls) == 1
    assert "pkt-001: request failed (ConnectionRefusedError). Stopping." in capsys.readouterr().out


def test_with_yes_it_posts_to_the_test_app(
    intake: IntakeFactory, db_session: Session, capsys: pytest.CaptureFixture[str]
) -> None:
    """End to end against the app with the fake client: two claims, two 201s."""
    app = intake(
        scripted_reply(packet_lines(dev_packet(0))), scripted_reply(packet_lines(dev_packet(1)))
    )
    before = db_session.execute(select(func.count()).select_from(Claim)).scalar_one()

    def through_app(url: str, body: JsonBody, timeout: float) -> tuple[int, JsonBody]:
        response = app.client.post("/api/claims", json=body)
        reply: JsonBody = response.json()
        return response.status_code, reply

    assert run(["--packet", "pkt-001", "--packet", "pkt-002", "--yes"], SETTINGS, through_app) == 0
    after = db_session.execute(select(func.count()).select_from(Claim)).scalar_one()
    assert after == before + 2
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("pkt-")]
    assert len(lines) == 2
    assert lines[0].startswith("pkt-001: 201 claim ")
    assert lines[0].endswith("pending_review, 15 found, 4 absent")


# --- the standard library POST ------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        if self.path == "/slow":
            time.sleep(1.0)
        status = {"/big": 413, "/proxy": 502, "/list": 201}.get(self.path, 201)
        reply = json.dumps({"echo_kind": body["kind"]}).encode()
        if self.path == "/proxy":
            reply = b"<html><body>Bad gateway</body></html>"
        elif self.path == "/list":
            reply = b"[1, 2]"
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, format: str, *args: Any) -> None:
        pass


class _QuietServer(ThreadingHTTPServer):
    def handle_error(self, request: Any, client_address: Any) -> None:
        # The slow handler writes after the client gave up (a broken pipe).
        pass


@pytest.fixture
def server() -> Iterator[str]:
    httpd = _QuietServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_http_post_returns_status_and_json(server: str) -> None:
    assert http_post(f"{server}/ok", {"kind": "email"}, 5) == (201, {"echo_kind": "email"})
    assert http_post(f"{server}/big", {"kind": "form"}, 5) == (413, {"echo_kind": "form"})


def test_a_reply_that_is_not_a_json_object_reads_as_empty(server: str) -> None:
    """A proxy's HTML error page or a stray JSON list must not crash the loader."""
    assert http_post(f"{server}/proxy", {"kind": "email"}, 5) == (502, {})
    assert http_post(f"{server}/list", {"kind": "email"}, 5) == (201, {})


def test_a_gateway_error_page_stops_the_run_with_its_status(
    server: str, capsys: pytest.CaptureFixture[str]
) -> None:
    def to_proxy(url: str, body: JsonBody, timeout: float) -> tuple[int, JsonBody]:
        return http_post(f"{server}/proxy", body, timeout)

    assert run(["--packet", "pkt-001", "--yes"], SETTINGS, to_proxy) == 1
    assert "pkt-001: HTTP 502. Stopping." in capsys.readouterr().out


def test_http_post_raises_loader_timeout(server: str) -> None:
    with pytest.raises(LoaderTimeout):
        http_post(f"{server}/slow", {"kind": "email"}, 0.2)


def test_http_post_to_a_closed_port_raises_an_os_error() -> None:
    with pytest.raises(OSError):
        http_post("http://127.0.0.1:1/api/claims", {"kind": "email"}, 5)


# --- the real module entry point ---------------------------------------------


def test_the_module_runs_without_a_database_or_a_key_and_spends_nothing(
    tmp_path: Any,
) -> None:
    """`python -m claim_intake.loader` from an empty folder (so no .env is read)
    with no database URL and no API key: it prints the estimate and exits 0."""
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-m", "claim_intake.loader", "--packet", "pkt-001"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "worst case for 1 claim(s): 6 model calls" in result.stdout
    assert "nothing sent" in result.stdout


def test_settings_type_is_the_narrow_one() -> None:
    """The loader's settings carry no database URL."""
    assert "database_url" not in ExtractionSettings.model_fields

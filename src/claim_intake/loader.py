"""Post generated packets to `POST /api/claims` (spec 0004, AC-10).

    uv run --env-file .env python -m claim_intake.loader --packet pkt-001 [--packet ...]
    uv run --env-file .env python -m claim_intake.loader --all --yes

Every run prints its worst case cost first, and nothing is posted without
`--yes`: each document posted can spend money on the server. The packets are
built in process by `generate_dataset`, so a fresh clone needs no `data/`
folder. Settings come from `ExtractionSettings` (no database URL), so the
loader runs on a machine with no database. HTTP is the standard library's.

Output names packets, claim ids, statuses and counts, never document text or
field values.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from claim_intake.config import (
    DEFAULT_MODEL,
    ExtractionSettings,
    load_or_exit,
    request_timeout_seconds,
)
from claim_intake.generator.models import Packet, document_text
from claim_intake.generator.pipeline import generate_dataset

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

# Prices for the default model only (spec 0004): no per model price table.
PRICE_INPUT_PER_MILLION = 2.0
PRICE_OUTPUT_PER_MILLION = 10.0
# The input token bound per document (spec 0004, Consequences): at most one
# token per character up to the size cap, plus about 1,800 tokens of fixed
# overhead. Build step 8 counted 6,135 tokens for a 5,000 character document,
# under this bound of 6,800.
INPUT_TOKENS_PER_CHAR = 1
FIXED_INPUT_TOKENS = 1800

JsonBody = dict[str, object]


class LoaderTimeout(Exception):
    """No reply within the request timeout; the server may still be working."""


@dataclass(frozen=True)
class Estimate:
    """The worst case for one run: every attempt's every SDK try, each at its
    input bound and the full `max_tokens` of output."""

    claims: int
    calls: int
    input_tokens: int
    output_tokens: int
    dollars: float | None


def worst_case(settings: ExtractionSettings, claims: int) -> Estimate:
    """The run's ceiling from config. `dollars` is None for a model other than
    the default, whose price the loader does not know."""
    calls = claims * settings.extraction_max_attempts * (settings.anthropic_max_retries + 1)
    per_call_input = FIXED_INPUT_TOKENS + INPUT_TOKENS_PER_CHAR * settings.max_document_chars
    input_tokens = calls * per_call_input
    output_tokens = calls * settings.extraction_max_tokens
    dollars = None
    if settings.extraction_model == DEFAULT_MODEL:
        dollars = (
            input_tokens * PRICE_INPUT_PER_MILLION + output_tokens * PRICE_OUTPUT_PER_MILLION
        ) / 1_000_000
    return Estimate(claims, calls, input_tokens, output_tokens, dollars)


def describe(estimate: Estimate, model: str) -> str:
    tokens = (
        f"worst case for {estimate.claims} claim(s): {estimate.calls} model calls, "
        f"{estimate.input_tokens} input tokens, {estimate.output_tokens} output tokens"
    )
    if estimate.dollars is None:
        return f"{tokens}; price unknown for model {model}"
    return (
        f"{tokens}, ${estimate.dollars:.2f} "
        f"({model} at ${PRICE_INPUT_PER_MILLION:g} in and ${PRICE_OUTPUT_PER_MILLION:g} out "
        "per million tokens)"
    )


def request_body(packet: Packet) -> JsonBody:
    """The packet's one document as the endpoint takes it."""
    if len(packet.documents) != 1:
        raise ValueError(f"{packet.packet_id} has {len(packet.documents)} documents, expected 1")
    document = packet.documents[0]
    return {
        "text": document_text(document),
        "kind": document.kind.value,
        "source_ref": document.source_ref,
    }


Send = Callable[[str, JsonBody, float], tuple[int, JsonBody]]


def http_post(url: str, body: JsonBody, timeout: float) -> tuple[int, JsonBody]:
    """POST JSON and return the status and the JSON reply (empty when it has none).

    The server sends nothing until the claim is done, so the socket timeout
    acts as the whole request's timeout. Raises `LoaderTimeout` when it runs
    out, and `OSError` (such as `urllib.error.URLError`) when the request fails.
    """
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, _json(response.read())
    except urllib.error.HTTPError as error:
        return error.code, _json(error.read())
    except TimeoutError as error:
        raise LoaderTimeout from error
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise LoaderTimeout from error
        raise


def _json(data: bytes) -> JsonBody:
    try:
        parsed = json.loads(data)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def select_packets(packets: Sequence[Packet], ids: Sequence[str], every: bool) -> list[Packet]:
    """The packets named on the command line, in that order, each once; or all."""
    if every:
        return list(packets)
    by_id = {p.packet_id: p for p in packets}
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise ValueError(f"unknown packet id(s): {', '.join(unknown)}")
    return [by_id[i] for i in dict.fromkeys(ids)]


def _summary(packet_id: str, status: int, reply: JsonBody) -> str:
    fields = reply.get("fields")
    found = absent = 0
    if isinstance(fields, list):
        found = sum(
            1 for f in fields if isinstance(f, dict) and f.get("evidence_status") == "found"
        )
        absent = len(fields) - found
    return (
        f"{packet_id}: {status} claim {reply.get('id')} {reply.get('status')}, "
        f"{found} found, {absent} absent"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m claim_intake.loader",
        description="Post generated packets to the intake endpoint. Spends money with --yes.",
    )
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--packet", action="append", default=[], metavar="ID", help="e.g. pkt-001")
    which.add_argument("--all", action="store_true", help="every dev packet")
    parser.add_argument("--yes", action="store_true", help="post the documents (paid)")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    return parser


def run(argv: Sequence[str], settings: ExtractionSettings, send: Send = http_post) -> int:
    """The loader. Returns the exit code: 0 when every reply is 201 (or nothing
    was sent), 1 on the first other reply, a timeout or an unreachable server,
    2 on a bad command line."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        packets = select_packets(generate_dataset(), args.packet, args.all)
    except ValueError as error:
        parser.error(str(error))

    print(describe(worst_case(settings, len(packets)), settings.extraction_model))
    if not args.yes:
        print(f"nothing sent: add --yes to post {len(packets)} document(s) and spend up to that")
        return 0

    url = args.base_url.rstrip("/") + "/api/claims"
    timeout = request_timeout_seconds(settings)
    for packet in packets:
        body = request_body(packet)
        try:
            status, reply = send(url, body, timeout)
        except LoaderTimeout:
            print(
                f"{packet.packet_id}: no reply after {timeout:.0f} s. The server may still "
                f"finish this claim ({body['source_ref']}). Stopping: no further document posted."
            )
            return 1
        except OSError as error:
            reason = getattr(error, "reason", error)
            print(f"{packet.packet_id}: request failed ({type(reason).__name__}). Stopping.")
            return 1
        if status != 201:
            # Only a plain text detail is shown: those are the api's fixed
            # messages. A validation detail can echo the submitted text.
            detail = reply.get("detail")
            shown = f", {detail}" if isinstance(detail, str) else ""
            print(f"{packet.packet_id}: HTTP {status}{shown}. Stopping.")
            return 1
        print(_summary(packet.packet_id, status, reply))
    return 0


def main() -> None:
    sys.exit(run(sys.argv[1:], load_or_exit(ExtractionSettings)))


if __name__ == "__main__":
    main()

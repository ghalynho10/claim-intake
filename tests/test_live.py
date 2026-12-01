"""PAID. One dev packet through the real Anthropic API (spec 0004, AC-1 and AC-2).

Never runs in CI or by default (`addopts` deselects `live`). Run it only after
a counted cost estimate and the engineer's go:

    uv run --env-file .env pytest -m live tests/test_live.py -s

It makes exactly one model call: one attempt, no SDK retries, so a transient
API error fails the test instead of paying again. The key comes from the
environment the command above provides; it is never printed.
"""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.api.app import create_app
from claim_intake.config import Settings
from claim_intake.db.models import ExtractionRun
from claim_intake.fields import FieldName
from claim_intake.llm.prompt import PROMPT_LABEL
from conftest import build_settings
from intake_helpers import dev_packet, expected_positions, packet_body

pytestmark = pytest.mark.live

# The live run's limits: one attempt, no SDK retries, so one paid call at most.
LIVE_ATTEMPTS = 1
LIVE_RETRIES = 0

ROOT = Path(__file__).resolve().parent.parent
# Under the gitignored data/ folder, so a live reply is never committed.
LIVE_DIR = ROOT / "data" / "live"


class _LiveEnv(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    anthropic_api_key: SecretStr | None = None


def test_pkt_001_through_the_real_api(
    settings: Settings,
    sessions: sessionmaker[Session],
    db_session: Session,
    capsys: pytest.CaptureFixture[str],
) -> None:
    key = _LiveEnv().anthropic_api_key
    if key is None or not key.get_secret_value().strip():
        pytest.fail("set ANTHROPIC_API_KEY in the environment (uv run --env-file .env ...)")

    app_settings = build_settings(
        settings.database_url,
        anthropic_api_key=key,
        extraction_max_attempts=LIVE_ATTEMPTS,
        anthropic_max_retries=LIVE_RETRIES,
    )
    packet = dev_packet(0)
    app = create_app(app_settings, sessions=sessions, run_startup_sweep=False)
    with TestClient(app) as client:
        response = client.post("/api/claims", json=packet_body(packet))
    assert response.status_code == 201, response.text
    body: dict[str, Any] = response.json()
    claim_id = uuid.UUID(body["id"])

    [run] = db_session.execute(
        select(ExtractionRun).where(ExtractionRun.claim_id == claim_id)
    ).scalars()
    raw = run.raw_reply or {}
    # Saved before any assert, so a failed run still leaves its reply to read.
    # The reply is the API response only; the key is never in it.
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    saved = LIVE_DIR / f"pkt-001-{PROMPT_LABEL}.json"
    saved.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    usage = raw.get("usage")
    details = usage.get("output_tokens_details") if isinstance(usage, dict) else None
    thinking = details.get("thinking_tokens") if isinstance(details, dict) else None

    expected = expected_positions(packet)
    fields = {FieldName(f["name"]): f for f in body["fields"]}
    found = {name for name, f in fields.items() if f["evidence_status"] == "found"}
    off_target = sorted(
        name.value
        for name in found
        if name not in expected
        or not all(
            any(c["start_position"] <= p < c["end_position"] for p in expected[name])
            for c in fields[name]["citations"]
        )
    )
    missed = sorted(name.value for name in expected if name not in found)
    relationship = fields[FieldName.REPORTER_RELATIONSHIP]["value"]

    with capsys.disabled():
        print(
            f"\nlive: status={body['status']} outcome={run.outcome.value} "
            f"stop_reason={run.stop_reason} model={run.model_returned}"
            f"\nlive: input_tokens={run.input_tokens} output_tokens={run.output_tokens} "
            f"thinking_tokens={thinking} max_tokens={run.max_tokens} latency_ms={run.latency_ms}"
            f"\nlive: found={len(found)} missed={missed} off_target={off_target}"
            f"\nlive: reporter_relationship={relationship!r} (the answer key says 'child')"
            f"\nlive: raw reply saved to {saved.relative_to(ROOT)}"
        )

    assert body["status"] == "pending_review"
    assert off_target == [], "a found field is cited off its expected unit"

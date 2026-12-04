"""Config loads and validates at startup, and fails clearly on a bad value."""

import secrets
from pathlib import Path
from typing import Any

import pytest
import yaml

from claim_intake.api.app import create_app
from claim_intake.config import (
    DEFAULT_MODEL,
    ExtractionSettings,
    MigrateSettings,
    Settings,
    load_or_exit,
)

ROOT = Path(__file__).resolve().parent.parent
SECRET = secrets.token_hex(8)

EXTRACTION_ENV = (
    "ANTHROPIC_API_KEY",
    "EXTRACTION_MODEL",
    "EXTRACTION_EFFORT",
    "EXTRACTION_MAX_TOKENS",
    "EXTRACTION_MAX_ATTEMPTS",
    "ANTHROPIC_MAX_RETRIES",
    "ANTHROPIC_TIMEOUT_SECONDS",
    "MAX_DOCUMENT_CHARS",
)


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # No .env in the working directory, and none of the real variables.
    monkeypatch.chdir(tmp_path)
    for name in (
        "DATABASE_URL",
        "MIGRATE_DATABASE_URL",
        "ADMIN_DATABASE_URL",
        "LOG_LEVEL",
        *EXTRACTION_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


def test_valid_settings_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", f"postgresql://claim_app:{SECRET}@db:5432/claim_intake")
    settings = load_or_exit(Settings)
    assert settings.log_level == "INFO"


def test_bad_values_exit_1_naming_each_setting_without_its_value(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"mysql://claim_app:{SECRET}@db:3306/claim_intake")
    monkeypatch.setenv("LOG_LEVEL", "LOUD")

    with pytest.raises(SystemExit) as exit_info:
        create_app()

    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    lines = err.strip().splitlines()
    assert len(lines) == 2
    assert any(line.startswith("config error: DATABASE_URL: ") for line in lines)
    assert any(line.startswith("config error: LOG_LEVEL: ") for line in lines)
    assert SECRET not in err
    assert "LOUD" not in err


def test_missing_required_setting_is_named(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        load_or_exit(Settings)
    assert exit_info.value.code == 1
    assert capsys.readouterr().err.strip() == "config error: DATABASE_URL: Field required"


@pytest.mark.parametrize(
    "url",
    [
        "not a url",
        "postgresql+psycopg://claim_app:x@db:5432/claim_intake",  # driver suffix not allowed
        "postgresql://claim_app:x@db:5432",  # no database
    ],
)
def test_malformed_database_urls_are_rejected(
    url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATABASE_URL", url)
    with pytest.raises(SystemExit):
        load_or_exit(Settings)
    err = capsys.readouterr().err
    assert err.startswith("config error: DATABASE_URL: ")
    assert url not in err


def test_app_settings_never_hold_owner_or_superuser_urls() -> None:
    assert "migrate_database_url" not in Settings.model_fields
    assert "admin_database_url" not in Settings.model_fields
    assert {"migrate_database_url", "admin_database_url"} <= MigrateSettings.model_fields.keys()


# Spec 0004, Configuration required: the extraction settings and their ranges.


def test_extraction_defaults() -> None:
    settings = load_or_exit(ExtractionSettings)
    assert settings.anthropic_api_key is None
    assert settings.extraction_model == DEFAULT_MODEL == "claude-sonnet-5-5"
    assert settings.extraction_effort == "medium"
    assert settings.extraction_max_tokens == 2000
    assert settings.extraction_max_attempts == 2
    assert settings.anthropic_max_retries == 2
    assert settings.anthropic_timeout_seconds == 60
    assert settings.max_document_chars == 5000


def test_without_the_env_file_only_real_environment_variables_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec 0006, AC-5: the scoring commands ignore a `.env` in the working folder."""
    Path(".env").write_text(f"EXTRACTION_MODEL=claude-other\nANTHROPIC_API_KEY={SECRET}\n")
    # Control: by default the file is read.
    assert load_or_exit(ExtractionSettings).extraction_model == "claude-other"

    settings = load_or_exit(ExtractionSettings, read_env_file=False)
    assert settings.extraction_model == DEFAULT_MODEL
    assert settings.anthropic_api_key is None

    monkeypatch.setenv("EXTRACTION_EFFORT", "high")
    assert load_or_exit(ExtractionSettings, read_env_file=False).extraction_effort == "high"


def test_extraction_settings_need_no_database() -> None:
    assert not {name for name in ExtractionSettings.model_fields if "database" in name}
    assert set(ExtractionSettings.model_fields) <= set(Settings.model_fields)


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_blank_api_key_reads_as_not_set(monkeypatch: pytest.MonkeyPatch, blank: str) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", blank)
    assert load_or_exit(ExtractionSettings).anthropic_api_key is None


def test_api_key_is_kept_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    settings = load_or_exit(ExtractionSettings)
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == SECRET
    assert SECRET not in repr(settings)
    assert SECRET not in str(settings)


def test_model_name_is_stripped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXTRACTION_MODEL", "  some-model  ")
    assert load_or_exit(ExtractionSettings).extraction_model == "some-model"


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("EXTRACTION_MODEL", "   "),
        ("EXTRACTION_EFFORT", "xhigh"),
        ("EXTRACTION_MAX_TOKENS", "1023"),
        ("EXTRACTION_MAX_TOKENS", "8001"),
        ("EXTRACTION_MAX_ATTEMPTS", "0"),
        ("EXTRACTION_MAX_ATTEMPTS", "4"),
        ("ANTHROPIC_MAX_RETRIES", "-1"),
        ("ANTHROPIC_MAX_RETRIES", "4"),
        ("ANTHROPIC_TIMEOUT_SECONDS", "14"),
        ("ANTHROPIC_TIMEOUT_SECONDS", "121"),
        ("MAX_DOCUMENT_CHARS", "99"),
        ("MAX_DOCUMENT_CHARS", "20001"),
        ("EXTRACTION_MAX_TOKENS", "lots"),
    ],
)
def test_out_of_range_setting_exits_1_naming_it_without_its_value(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str, bad: str
) -> None:
    monkeypatch.setenv(name, bad)
    with pytest.raises(SystemExit) as exit_info:
        load_or_exit(ExtractionSettings)
    assert exit_info.value.code == 1
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith(f"config error: {name}: ")
    if bad.strip():
        assert bad not in lines[0]


@pytest.mark.parametrize(
    ("name", "edge"),
    [
        ("EXTRACTION_MAX_TOKENS", "1024"),
        ("EXTRACTION_MAX_TOKENS", "8000"),
        ("EXTRACTION_MAX_ATTEMPTS", "1"),
        ("EXTRACTION_MAX_ATTEMPTS", "3"),
        ("ANTHROPIC_MAX_RETRIES", "0"),
        ("ANTHROPIC_MAX_RETRIES", "3"),
        ("ANTHROPIC_TIMEOUT_SECONDS", "15"),
        ("ANTHROPIC_TIMEOUT_SECONDS", "120"),
        ("MAX_DOCUMENT_CHARS", "100"),
        ("MAX_DOCUMENT_CHARS", "20000"),
    ],
)
def test_range_edges_are_accepted(monkeypatch: pytest.MonkeyPatch, name: str, edge: str) -> None:
    monkeypatch.setenv(name, edge)
    settings = load_or_exit(ExtractionSettings)
    assert getattr(settings, name.lower()) == int(edge)


def _compose_app() -> dict[str, Any]:
    compose: dict[str, Any] = yaml.safe_load((ROOT / "compose.yaml").read_text())
    app: dict[str, Any] = compose["services"]["app"]
    return app


def test_every_extraction_setting_reaches_the_app_container() -> None:
    """The server must run with the values the loader reads from `.env`."""
    environment = _compose_app()["environment"]
    assert {name.upper() for name in ExtractionSettings.model_fields} == set(EXTRACTION_ENV)
    assert set(EXTRACTION_ENV) <= set(environment)


def test_compose_passes_the_tunables_by_name_with_no_default_of_its_own() -> None:
    """No value in compose: set in the shell or `.env` it passes through, unset it
    stays unset, so the default in config.py is the only one."""
    environment = _compose_app()["environment"]
    for name in EXTRACTION_ENV:
        if name != "ANTHROPIC_API_KEY":
            assert environment[name] is None, name


def test_the_app_container_gets_no_env_file() -> None:
    """An env_file would hand the app the owner and superuser URLs too."""
    assert "env_file" not in _compose_app()

"""Typed settings read from the environment (and a local, uncommitted `.env`).

Three classes keep credentials apart:

* `ExtractionSettings` holds the model and limit settings and the API key, and no
  database URL, so the loader can run on a machine with no database.
* `Settings` is what the app process holds: the extraction settings plus the
  `claim_app` URL and the log level.
* `MigrateSettings` is what the one shot migrate job holds: the owner and
  superuser URLs as well. The app never loads it.

Real environment variables win over `.env`. Each tunable setting arrives with the
feature that first uses it (feature 5 brought the extraction ones).
"""

import sys
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, SecretStr, StringConstraints, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError


def _check_postgres_url(value: str) -> str:
    # Never echo the value in an error: URLs carry passwords.
    try:
        url = make_url(value)
    except ArgumentError:
        raise ValueError("is not a valid database URL") from None
    if url.drivername != "postgresql":
        raise ValueError("must start with postgresql:// (no driver suffix)")
    if not url.host or not url.database or not url.username:
        raise ValueError("must include a user, a host and a database name")
    return value


def _blank_is_unset(value: SecretStr | None) -> SecretStr | None:
    # compose passes an empty default, so an empty or blank key means "not set".
    if value is not None and not value.get_secret_value().strip():
        return None
    return value


PostgresUrl = Annotated[str, AfterValidator(_check_postgres_url)]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
Effort = Literal["low", "medium", "high"]
ApiKey = Annotated[SecretStr | None, AfterValidator(_blank_is_unset)]
ModelName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

DEFAULT_MODEL = "claude-sonnet-5-5"

_COMMON = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


class ExtractionSettings(BaseSettings):
    """What one extraction call needs: model, limits and the key (spec 0004).

    Ranges are independent on purpose: tokens per second has never been
    measured, so no setting is checked against another.
    """

    model_config = _COMMON

    anthropic_api_key: ApiKey = None
    extraction_model: ModelName = DEFAULT_MODEL
    extraction_effort: Effort = "medium"
    # Replies use about 520 tokens; a lower cap would cut every one off.
    extraction_max_tokens: Annotated[int, Field(ge=1024, le=8000)] = 2000
    extraction_max_attempts: Annotated[int, Field(ge=1, le=3)] = 2
    anthropic_max_retries: Annotated[int, Field(ge=0, le=3)] = 2
    anthropic_timeout_seconds: Annotated[int, Field(ge=15, le=120)] = 60
    max_document_chars: Annotated[int, Field(ge=100, le=20000)] = 5000


# The SDK's own backoff between tries: 0.5 seconds doubling, capped at 8
# (read in the installed anthropic 2.14.0 source). A server `retry-after` can
# be longer; spec 0004 accepts that as a stated limit.
SDK_MAX_BACKOFF_SECONDS = 8
TIMEOUT_MARGIN_FRACTION = 0.10
TIMEOUT_MARGIN_MIN_SECONDS = 30


def request_timeout_seconds(settings: ExtractionSettings) -> float:
    """How long one intake request can take on the server, plus a margin.

    Every attempt's every SDK try running to its timeout, plus the SDK's
    backoff pauses, plus the larger of 10% or 30 seconds. The loader waits
    this long, so it never gives up on a claim the server is still extracting
    within its own limits. About 431 seconds at the defaults.
    """
    attempts = settings.extraction_max_attempts
    retries = settings.anthropic_max_retries
    calls = attempts * (retries + 1) * settings.anthropic_timeout_seconds
    pauses = attempts * retries * SDK_MAX_BACKOFF_SECONDS
    total = calls + pauses
    return total + max(total * TIMEOUT_MARGIN_FRACTION, TIMEOUT_MARGIN_MIN_SECONDS)


class Settings(ExtractionSettings):
    """Settings for the app process."""

    database_url: PostgresUrl
    log_level: LogLevel = "INFO"


class MigrateSettings(BaseSettings):
    """Settings for the migrate job: bootstrap, Alembic, checkpointer setup."""

    model_config = _COMMON

    # The claim_app URL: bootstrap takes that role's name and password from it.
    database_url: PostgresUrl
    migrate_database_url: PostgresUrl
    admin_database_url: PostgresUrl
    log_level: LogLevel = "INFO"


def load_or_exit[T: BaseSettings](cls: type[T], *, read_env_file: bool = True) -> T:
    """Build settings, or print one line per bad setting and exit 1.

    The lines name the variable and the problem, never the value. With
    `read_env_file=False` only real environment variables count, so a `.env`
    in the working folder cannot change the result (the scoring commands).
    """
    try:
        return cls() if read_env_file else cls(_env_file=None)
    except ValidationError as exc:
        for err in exc.errors(include_input=False, include_url=False):
            name = ".".join(str(part) for part in err["loc"]).upper()
            message = err["msg"].removeprefix("Value error, ")
            print(f"config error: {name}: {message}", file=sys.stderr)
        sys.exit(1)

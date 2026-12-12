# claim-intake

## Stack

- **Language / Runtime**: Python 3.12 (`>=3.12,<3.13`), image `python:3.12-slim`
- **Framework**: FastAPI on Uvicorn (sync endpoints, `create_app()` factory, one worker); LangGraph for the extract, review interrupt, save flow
- **Key dependencies**: PostgreSQL 18 · SQLAlchemy 2 + Alembic + psycopg 3 (sync) · `langgraph-checkpoint-postgres` · Pydantic v2 + `pydantic-settings` · Anthropic SDK behind a `ModelClient` Protocol · Jinja2 + HTMX for the review UI (feature 6)
- **Package manager**: uv (`uv_build` backend, `src/` layout, committed `uv.lock`)
- **Run / CI**: Docker Compose (`db`, one shot `migrate`, `app`); GitHub Actions `test` + `image` jobs
- Source of truth: spec 0001 (private). Three schemas (`public`, `claims_system`, `langgraph`) and three roles (`claim_owner`, `claim_app`, `claim_mcp`).

## Build approach

**Tracer Bullet**: run one claim through every layer first, thin but real, then thicken one segment at a time.

## Commands

```bash
uv sync                                    # install (dev group included)
docker compose up --build                  # whole system, one command
docker compose up -d db && uv run python -m claim_intake.db.migrate   # host loop: db + migrate
uv run uvicorn claim_intake.api.app:create_app --factory --reload     # host loop: app
uv run --env-file .env pytest              # tests (real Postgres via TEST_DATABASE_URL; paid API tests need -m live)
uv run playwright install chromium         # once per machine: the browser for the e2e tests
uv run --env-file .env pytest -m e2e       # browser tests of the review pages (opt in; CI runs them in the test job)
uv run pre-commit install                  # once per clone: pre-commit and commit-msg hooks
uv run ruff check . && uv run ruff format .
uv run mypy src/claim_intake
uv run pre-commit run --all-files
uv run lint-imports                        # import contract: only claim_intake.claims_system imports its table models
uv run python -m claim_intake.generator    # write the 20 synthetic dev packets to data/dev/ (--force replaces them)
uv run --env-file .env python -m claim_intake.loader --packet pkt-001  # show the intake cost estimate without posting
uv run python -m claim_intake.scoring                     # score the dev packets against the committed baseline (offline, exits 1 on any change)
uv run --env-file .env python -m claim_intake.scoring record --all  # paid: prints a worst case estimate; only --yes makes the calls
```

## Specs

Stored in `docs/specs/NNNN-title/` (`index.md`, `rationale.md`, `verify.md`). `docs/` is private and gitignored: no code, image, CI step or public file may depend on a path under it.

## Rules

- Layered monolith with ports and adapters, as spec 0001 sets out. One package per layer: api (HTTP only), graph (the LangGraph workflow), llm (the ModelClient Protocol, its Anthropic implementation and a fake), claims_system (ClaimsSystemClient, the only code that touches claims_system tables), db (engine, session, models, bootstrap). Outside systems sit behind a Protocol with one real implementation and one fake for tests. Logic that needs no I/O (parsing, validation, scoring) is plain functions with typed inputs and outputs, tested without fakes. Prefer a plain function over a class where one works. No extra domain, application or infrastructure folders.
- Folders by layer, as the scaffold has them. `ui/`, `generator/`, `scoring/`, `mcp_server/` arrive with their features, never stubbed early.
- Claim fields: `claim_intake/fields.py` (`FieldName`) is the one list of the 19 fields, in contract order. Every layer imports it, never copies it. `CHOICE_VALUES` there is the one list of allowed words for the three choice fields, and `CLOSE_LOOK_FIELDS` the one list of fields flagged for a hand check.
- Approved payload: `claim_intake/payload.py` (`build_payload`, `payload_hash`) is the one place the claims system payload and its hash are built; its format, and the key `str(claim_decision.id)`, are pinned by `tests/test_write_contract.py` (spec 0009), so a change there breaks every saved record's hash.
- Claim concurrency (spec 0009): any code that changes a pending claim's field values bumps `claim.version` in the same transaction; every writer locks the `claim` row before any child row (decision, field, log); approve and reject act only at the version the reviewer saw; a decision in write state `conflict` is never retried.
- Generated data goes to the ignored `data/` folder and is rebuilt from a seed, never committed.
- Exception to the line above: `tests/fixtures/recordings/` is committed, because recorded model replies cannot be rebuilt from a seed (spec 0006). Re-record only after a measured estimate and the engineer's go.
- Strict typing: every function fully annotated, no implicit `Any`, mypy strict passes.
- Docstrings: a module docstring on every module, and one on public functions and classes saying why, not what.
- Errors: typed exceptions per layer; the api layer maps them to HTTP responses in one place, and the ui layer maps its review errors to HTML pages in one place (`ui/errors.py`); messages never echo secrets, URLs or claim values.
- Config comes from `pydantic-settings`, validated at startup; a bad value prints one line per setting (name, never value) and exits 1. Tunable settings arrive with the feature that first uses them.
- Logs: one JSON line per event to stderr from every entry point, with `request_id` and `claim_id`. Never log claim text or field values.
- Data model: a state column's allowed values are a `StrEnum` in `db/states.py` (no SQLAlchemy import), stored as text with a named CHECK through `db.base.state_column`, never a native Postgres enum. Every constraint takes its naming convention name, and tests pin those names, so renaming one is a breaking change.
- UI meets WCAG AA: works by keyboard, labelled fields, readable contrast.
- Browser tests carry the `e2e` marker: skipped by default (`-m "not live and not e2e"`), run in CI's `test` job after `playwright install`, and drive a live app on the test database with the fake model client.
- Tests: pure logic gets unit tests with no fakes; DB, graph and API paths get integration tests against real Postgres, never a database mock. A feature ships with its tests. Paid model API tests carry the `live` marker, never run in CI, and run only after a measured cost estimate and the engineer's go. Tests never read the developer's `.env`: build settings explicitly and generate every password, key or token at test time with `secrets.token_hex(8)`.
- Conventional commit messages (`feat:`, `fix:`, `chore:`, `docs:`, `test:`, `refactor:`).

## Tooling

Chosen here, installed by `/develop tooling`:
- **Ruff** for lint, import sorting and format (config in `pyproject.toml`).
- **mypy strict** with the official Pydantic plugin, run on `src/claim_intake`. Overrides only per untyped third party module, never a blanket ignore. No SQLAlchemy mypy plugin (deprecated in SQLAlchemy 2.0; `Mapped[]` models type check without it).
- **import-linter**, one `protected` contract: `protected_modules` is the claims_system table models, `allowed_importers` is `claim_intake.claims_system` only, so every other layer, including folders added later, is blocked without being listed. No other layer contracts until a real violation shows up. The contract lives in `pyproject.toml` and runs as a pre-commit hook and a CI step.
- **pre-commit** on every commit: Ruff lint + format, mypy, import-linter, `no-commit-to-branch` for `main`, and a `commit-msg` hook that rejects any commit carrying a `Co-Authored-By` trailer.
- **CI**: one new `lint` job in the existing `.github/workflows/ci.yml` (ruff check, ruff format --check, mypy, lint-imports), same hardening: actions pinned by SHA, `contents: read`, `persist-credentials: false`. No second workflow file.

## Git

- integration: on
- branch prefix: feat/
- commit: per-milestone
- `main` is protected: never commit on it; work lands through a PR (`no-commit-to-branch` locally, a GitHub branch protection rule once the repo is on GitHub). Push and PRs always ask first.
- No `Co-Authored-By` trailer on any commit, and no "Generated with Claude Code" footer on PRs.

## Agent skills

Installed in `.agents/skills/` (gitignored, so these links resolve only on the engineer's machine):
- [fastapi](.agents/skills/fastapi/): `fastapi/fastapi`, FastAPI routes, dependencies, app structure
- [pydantic](.agents/skills/pydantic/): `pydantic/skills`, Pydantic v2 models, validation, settings
- [uv](.agents/skills/uv/): `astral-sh/agent-plugins`, uv envs, lockfile, commands
- [langchain-build-agent](.agents/skills/langchain-build-agent/): `langchain-ai/langchain-skills`, LangGraph guidance only; its Deep Agents advice is not adopted
- [docker-project-foundations](.agents/skills/docker-project-foundations/): `docker/skills`, Dockerfile, Compose and `.dockerignore` setup
- [docker-build-strategies](.agents/skills/docker-build-strategies/): `docker/skills`, multi stage builds, caching, non root images
- [docker-compose-patterns](.agents/skills/docker-compose-patterns/): `docker/skills`, services, healthchecks, dependency order
- [github-actions-hardening](.agents/skills/github-actions-hardening/): `github/awesome-copilot`, CI workflow security

Not yet chosen (offer when their feature starts): `htmx` (offered when feature 7 added `hx-` attributes: "Not now, later", 2026-12-05), a `pytest-playwright` skill (offered when feature 7 added the browser tests: "Not now, later", 2026-12-05), `anthropic-claude-development` (`mindrally/skills`), `python-mcp-server-generator`, `pytest-coverage`.
Declined: `postgresql-best-practices` (conflicts with the naming convention and the accepted columns).
Deferred: `sqlalchemy-alembic-expert-best-practices-code-review` (`wispbit-ai/skills`), pinned to a commit, revisit when migrations first run against data that matters (the Phase 2 deployment).
MCP servers: none connected (GitHub MCP server skipped for now; no PostgreSQL MCP server for now).

## Circuit breaker

If the same problem persists after one corrective prompt, stop and run /recover before trying
again. It diagnoses an isolated bug (routes to /debug), a session gone wrong through repeated
patching (hard reset), or a foundation resting on a wrong assumption (rethink).

/recover states its diagnosis without asking, but pauses for confirmation before a hard reset
ends the session or a rethink changes code. A hard reset note goes to `docs/session-notes.md`,
which /checkpoint reads and ages out.

## Context files

<!-- Nested AGENTS.md files are listed here as they are created -->
- [src/claim_intake/generator/AGENTS.md](src/claim_intake/generator/AGENTS.md): the synthetic packet generator, its command, determinism and label rules
- [src/claim_intake/graph/AGENTS.md](src/claim_intake/graph/AGENTS.md): the extraction graph, its durable state and review interrupt rules
- [src/claim_intake/scoring/AGENTS.md](src/claim_intake/scoring/AGENTS.md): the scoring harness, its recordings, baseline gate and record command
- [src/claim_intake/llm/AGENTS.md](src/claim_intake/llm/AGENTS.md): the model client seam, parsing rules and safe test fake
- [src/claim_intake/ui/AGENTS.md](src/claim_intake/ui/AGENTS.md): the review pages, their form parsing, HTML error mapping, templates and vendored HTMX

_Drafted by /audit from the repo, worth a quick human pass. Edit freely: once a line stops matching this draft, later runs treat it as curated and will flag rather than overwrite it._

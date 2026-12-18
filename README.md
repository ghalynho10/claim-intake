<h1 align="center">claim-intake</h1>

<p align="center">Claim fields extracted with cited evidence, approved by a person, then saved.</p>

<p align="center">
  <a href="https://github.com/ghalynho10/claim-intake/actions/workflows/ci.yml"><img src="https://github.com/ghalynho10/claim-intake/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status on main"></a>
  <img src="https://img.shields.io/badge/python-3.12-blue" alt="Python 3.12">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
</p>

Claims teams retype the details of auto collision claims from emails and forms into their claims system. It is slow, and errors get through. A language model can draft those fields, but a drafted value only helps if the reviewer can see which line of the document it came from, and nothing should reach the system of record until a person has approved it. This project is a working prototype of that flow, built on synthetic claims only.

## What it does

- Takes a claim email or form through an HTTP endpoint and splits it into numbered lines.
- Asks Claude for 19 claim fields with citations back to those lines. Code checks every citation, and a field with no valid citation is marked absent instead of guessed.
- Pauses the workflow until a named reviewer opens the claim, sees each value next to the line that backs it, corrects what is wrong and approves.
- Saves exactly the approved values to a simulated claims system, once, even if the save is retried.
- Scores the extractor against machine checked answer keys on every push to main and every pull request, without calling the model in CI.

## How it works

```mermaid
flowchart TD
    loader["loader.py posts a generated packet"] -->|"POST /api/claims"| intake["api/claims.py: store the document"]
    intake -->|"units.py: one evidence unit per non blank line"| db[("Postgres: claim, document, units")]
    intake -->|"start the LangGraph thread"| extract["graph/flow.py extract node"]
    extract -->|"llm/anthropic_client.py: lines sent as a cited document"| claude["Claude Messages API"]
    claude -->|"one field: value line per field"| parse["llm/parse.py: check values and citations"]
    parse -->|"db/claims.py: save 19 fields"| review["review node: interrupt, the flow pauses"]
    review -.->|"checkpoint holds only the claim id"| checkpoint[("Postgres: langgraph schema")]
    reviewer["Reviewer at /claims/id (ui/router.py)"] -->|"approve: db/review.py, one transaction"| decision[("claim_decision: payload and its hash")]
    decision -->|"resume the paused thread"| save["graph/save.py save_approved"]
    save -->|"claims_system/client.py, keyed by the decision id"| record[("claims_system.claim_record")]
```

The model never decides whether a value is proven. It reads the document as a list of citable lines and answers one `field: value` line per field. The parser keeps a value only when it has at least one citation that points at a real line. The graph state holds nothing but the claim id, so claim text never lands in a checkpoint. On resume, LangGraph reruns the interrupted node from the top, so the paid call lives in the `extract` node and the `review` node does no work before it pauses.

## Key decisions

**One layered app instead of separate services.** The workload is one slow model call per claim, not heavy traffic, so a single FastAPI app with one package per layer (`api`, `graph`, `llm`, `claims_system`, `db`) and one Postgres database is enough. Separate services would roughly triple the build and operating work before there is anything to measure. Outside systems (the model, the claims system) sit behind a Protocol with one real implementation and one fake, so a worker can be split out later without a rewrite.

**Claude's native citations instead of structured outputs.** The API cannot return citations and a JSON schema in the same call, so choosing structured output would mean giving up citations entirely. Instead the model writes plain field lines, and code parses and validates them. The API does not promise every field gets a citation, so the check runs in code on every reply.

**Approve first, then save the frozen payload.** Approval freezes all 19 values into one JSON payload and stores it with its SHA 256 hash, in one transaction with the correction log. The save step then copies that stored payload, never the live field rows, and writes it with the decision's id as an idempotency key, so a retried save is a no op. The database enforces one decision per claim version and one claims system record per idempotency key, so a second approval of the same claim gets a 409, even when two reviewers race. The claims system client refuses a different payload under a key it has already stored. Approval before any write is enforced in code (the single save path, the import rule and tests), not by database permissions: the app's role can write to the claims system's table.

**Separate database roles instead of one login that can do everything.** `claim_owner` runs migrations, `claim_app` is what the running app connects as, and `claim_mcp` exists with no login and no grants, reserved for a read only assistant later, so the database itself will block any write from that side. The app is never handed the owner or superuser credentials. An import contract, checked in pre-commit and CI, says only the `claims_system` package may import the claims system's table models.

**Synthetic data with labels proven in code, instead of found by searching.** The generator builds every packet from a seed in fixed stages, attaching each answer to the line that renders it. A verifier then proves again, on the final noisy text, that every expected value sits on its evidence line and every "absent" field really is absent. Any failure stops the run and writes nothing. Finding labels by searching rendered text would break whenever a value repeats. Packets are rebuilt from the seed, never committed.

**Replaying real model replies in CI, instead of live calls or a fake.** One real reply per dev packet is recorded by hand and committed. CI feeds those recordings through the production parser, so it needs no API key and costs nothing. Each recording stores a fingerprint of the exact request that produced it. If a prompt or setting change would send something different, the recording is stale and the run fails until it is recorded again. Live calls in CI would cost money on every push and vary between runs. A fake built from the answer key would always score perfectly.

**Server rendered pages instead of a React app.** For now the review screen is a form with cited lines, so it is Jinja2 templates served by FastAPI with plain CSS. HTMX is vendored into the package for the redesign, so nothing loads from a CDN at runtime. A single page app would add Node tooling, a second CI path and an API contract to maintain. The planned review UI redesign may revisit this for a heavier screen.

## How quality is measured

CI's `score` job runs `python -m claim_intake.scoring`. It replays the committed recordings for the 70 development packets (20 starter packets, and 50 that each carry one planned hard case, such as two loss dates or a line that gives the model orders) and reports, per field, for the starter and hard packets apart, correct values, wrong values, misses, false finds, and how many found values carry a valid citation, all as raw counts. It compares every per packet label and count with a committed baseline and fails on any difference, up or down, so a change in results always has a visible cause in the diff. It also fails if any recording is stale. It adds one row per hard case, and it counts apart the answers where the right key is conflicting, ambiguous or unreadable, outside the accuracy rate. The recordings and the baseline live in [`evals/`](evals/README.md), which explains how to score offline and when recording again is allowed.

No accuracy figure is published here, on purpose. Seventy packets from three template families, five per hard case, are a development signal, not a result. Reported numbers will come from a larger test set, split by template family and frozen by hash before anything is measured. That work is planned.

## Run it locally

You need Docker with Compose v2.

```sh
docker compose up --build
```

This starts PostgreSQL, runs the one shot `migrate` job (roles and schemas, Alembic migrations, LangGraph checkpoint tables), then starts the app on <http://127.0.0.1:8000>. Check it:

```sh
curl http://127.0.0.1:8000/health
# {"status":"ok","version":"0.1.0"}
```

API docs are at <http://127.0.0.1:8000/docs>. No `.env` is needed: `compose.yaml` has a local default for every value. If port 5432 is taken, start with `DB_PORT=55432 docker compose up --build`.

Without an Anthropic API key the app and `/health` still run, and `POST /api/claims` answers 503. Compose takes `ANTHROPIC_API_KEY` from your shell or from a `.env` file in the project folder, so if your `.env` holds a key, the containers get it and intake makes real, paid calls.

To push one claim through end to end (**paid**, needs a key): the loader prints its worst case cost and sends nothing without `--yes`.

```sh
uv run --env-file .env python -m claim_intake.loader --packet pkt-001        # free: prints the estimate only
uv run --env-file .env python -m claim_intake.loader --packet pkt-001 --yes  # paid: posts the document
```

The second command prints the new claim's id. Open `http://127.0.0.1:8000/claims/<id>` to review and approve it.

### Host loop (faster)

You need [uv](https://docs.astral.sh/uv/).

```sh
cp .env.example .env          # host URLs point at localhost:5432
docker compose up -d db       # just the database
uv sync                       # create .venv from uv.lock
uv run python -m claim_intake.db.migrate
uv run uvicorn claim_intake.api.app:create_app --factory --reload
```

## Development

**Tests** run against a real PostgreSQL, never a database mock. They read their database URLs from the environment only, so load `.env` explicitly:

```sh
uv run --env-file .env pytest
```

The run creates and migrates `claim_intake_test` if needed, and refuses any database name that does not end in `_test`. Tests that call the paid API carry the `live` marker and are left out unless you pass `-m live` (**paid**).

**Checks** run on every commit once the hooks are installed, and again in CI:

```sh
uv run pre-commit install           # once per clone: pre-commit and commit-msg hooks
uv run ruff check . && uv run ruff format .
uv run mypy src/claim_intake        # strict
uv run lint-imports                 # only claims_system imports its table models
uv run pre-commit run --all-files
```

The hooks also block commits on `main` and reject any `Co-Authored-By` trailer.

**Data and scoring:**

```sh
uv run python -m claim_intake.generator             # write the 70 dev packets to data/dev/ (--force replaces them)
uv run python -m claim_intake.scoring               # offline score against the baseline, exits 1 on any change
uv run --env-file .env python -m claim_intake.scoring record --all   # paid with --yes; without it, prints the worst case only
```

The scoring commands read settings from real environment variables only, never from `.env` directly, so a laptop and CI score the same request.

**Configuration** comes from environment variables (a local `.env` is read too, and real variables win). A bad or missing value stops startup with one line per problem, naming the setting but never its value.

| Variable | Used by | Default and range |
| --- | --- | --- |
| `DATABASE_URL` | app, migrate job | The `claim_app` role. Required. |
| `MIGRATE_DATABASE_URL` | migrate job | The `claim_owner` role. |
| `ADMIN_DATABASE_URL` | migrate job | Superuser, used only to create roles and schemas. |
| `TEST_DATABASE_URL` | tests | `claim_app` on a database ending in `_test`. |
| `LOG_LEVEL` | all | `INFO`; one of `DEBUG`, `INFO`, `WARNING`, `ERROR`. |
| `ANTHROPIC_API_KEY` | app, loader, recorder | Unset. Without it intake answers 503. |
| `EXTRACTION_MODEL` | app, loader, scoring | `claude-sonnet-5-5`. |
| `EXTRACTION_EFFORT` | app, loader, scoring | `medium`; one of `low`, `medium`, `high`. |
| `EXTRACTION_MAX_TOKENS` | app, loader, scoring | `2000`; 1024 to 8000. |
| `EXTRACTION_MAX_ATTEMPTS` | app, loader, scoring | `2`; 1 to 3. Attempts per claim when a reply is cut off or has no field line. |
| `ANTHROPIC_MAX_RETRIES` | app, loader, scoring | `2`; 0 to 3. The SDK's own retries per attempt. |
| `ANTHROPIC_TIMEOUT_SECONDS` | app, loader, scoring | `60`; 15 to 120, per attempt. |
| `MAX_DOCUMENT_CHARS` | app, loader, scoring | `5000`; 100 to 20000. |
| `DB_PORT` | Compose | `5432`; the host port for the database. |

URLs use plain `postgresql://`. Logs go to stderr as one JSON object per line, with a request id and a claim id, and never contain claim text or field values.

**Smoke check before you push.** This proves the whole system boots with one command. It uses its own Compose project name, so it never touches your development database volume.

```sh
DB_PORT=55432 docker compose -p claim-intake-smoke up -d --build
for i in $(seq 1 60); do curl -fsS http://127.0.0.1:8000/health && break; sleep 1; done
docker compose -p claim-intake-smoke down -v
```

**Upgrading PostgreSQL.** A data volume from one major version will not start under another. On synthetic data the simple path is to drop the volume and start fresh, which **deletes all local data**:

```sh
docker compose down -v
docker compose up --build
```

## Limitations and what's next

- Synthetic data only: 70 development packets from three email and form templates, one document per claim. Each hard packet carries one planned hard case, never several.
- No sign in. The approver is a typed name, not an identity; real sign in is planned for a later phase, along with cloud deployment, a queue and worker, and tracing.
- The review screen is deliberately plain, and rejecting a claim is not built yet.

Planned next:

- A real review experience: a claim queue, clear states, and reject as well as approve.
- Honest evidence states: flag a field whose cited line does not actually contain its value, and show each field's evidence state (such as found, absent, conflicting or ambiguous) on screen.
- A stricter write contract: the reviewer approves an exact payload tied to the claim's version, and an approval made against an older version is rejected.
- Planned hard cases in the data (missing policy numbers, conflicting dates, misspelled names, instruction-like text in a claim) with results per case.
- Follow up documents on the same claim, such as a correction message.
- A small read only assistant interface over approved records.
- A larger dataset, split by template family and frozen by hash, for the first reported results.

## License

MIT, see [LICENSE](LICENSE).

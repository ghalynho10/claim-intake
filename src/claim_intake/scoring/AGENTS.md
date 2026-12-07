# claim_intake.scoring

Spec 0006 governs this package (`docs/specs/0006-scoring-harness/`, private).

## Layout

`match.py` and `score.py` are pure: matching rules, per packet labels, tallies, the baseline comparison and `SCORING_VERSION`. `report.py` is pure text from counts and labels. `files.py` holds the `Recording` and `Baseline` models and the only file I/O. `record.py` is the paid recorder loop over a `ModelClient`. `__main__.py` wires the score command and the `record` subcommand.

## Commands

```bash
uv run python -m claim_intake.scoring                    # score, exit 1 on any change
uv run python -m claim_intake.scoring --update-baseline  # rewrite baseline.json (never in CI)
uv run --env-file .env python -m claim_intake.scoring record --all   # prints a worst case estimate; --yes makes paid calls
```

## Conventions

CI replays the committed recordings in `tests/fixtures/recordings/` (the stated exception to the `data/` rule) through `parse_reply`. No database, no key, no model call.

A recording is stale when its `request_fingerprint` differs from `request_fingerprint(build_request(...))` for the current code and settings. Stale or missing recordings fail the run before any baseline comparison.

The gate is exact: any change in a label or count fails, up or down. Change `SCORING_VERSION` whenever a matching rule or a counting rule changes, then update the baseline.

`value_not_in_citation` stays out of `CITATION_REASONS`: its citations passed, so a field with that drop is never counted as `absent_all_citations_dropped`.

Settings come from environment variables only, never `.env` (`load_or_exit(..., read_env_file=False)`), so CI and a laptop score the same request. `record` is the only command that needs the key.

Output carries packet ids, field names, labels and counts, never a claim value or claim text. Recordings hold claim text, so a bad file is reported by location only.

`record` never runs without a worst case estimate printed first and the engineer's go.

_Drafted by /sync from the introducing change, worth a quick human pass._

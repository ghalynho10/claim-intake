# claim_intake.scoring

Spec 0006 governs this package (private).

## Layout

`match.py` and `score.py` are pure: matching rules, per packet labels, tallies, the baseline comparison and `SCORING_VERSION`. `report.py` is pure text from counts and labels. `files.py` holds the `Recording` and `Baseline` models and the only file I/O. `record.py` is the paid recorder loop over a `ModelClient`. `__main__.py` wires the score command and the `record` subcommand.

## Commands

```bash
uv run python -m claim_intake.scoring                    # score, exit 1 on any change
uv run python -m claim_intake.scoring --update-baseline  # rewrite baseline.json (never in CI)
uv run --env-file .env python -m claim_intake.scoring record --all   # prints a worst case estimate; --yes makes paid calls
```

## Conventions

CI replays the committed recordings in `evals/recordings/` (the stated exception to the `data/` rule) through `parse_reply`. No database, no key, no model call.

A recording is stale when its `request_fingerprint` differs from `request_fingerprint(build_request(...))` for the current code and settings. Stale or missing recordings fail the run before any baseline comparison.

The gate is exact: any change in a label or count fails, up or down. Change `SCORING_VERSION` whenever a matching rule or a counting rule changes, then update the baseline.

A key the document leaves unsettled (`conflicting`, `ambiguous`, `unreadable`, spec 0010) is labelled `withheld` (no value at the end) or `asserted` (a value), and both stay out of the accuracy rate's numerator and denominator. The report splits starter and hard packets by `Packet.tags` (empty means starter) and adds one row per tag.

Spec 0011 adds two labels, `wrong_state` (another state than the key's own, outside the accuracy rate) and `false_state` (a state on a found or absent key, an error inside the rate). A right state on an unsettled key is the `correct` label counted as `state_correct`, outside the accuracy rate, so the state rate is `state_correct` over `state_correct`, `wrong_state`, `withheld` and `asserted`. `SCORING_VERSION` is 4.

A count added to `FieldCounts` takes a default of 0, so an older baseline still loads and compares.

`value_not_in_citation` stays out of `CITATION_REASONS`: its citations passed, so a field with that drop is never counted as `absent_all_citations_dropped`.

Settings come from environment variables only, never `.env` (`load_or_exit(..., read_env_file=False)`), so CI and a laptop score the same request. `record` is the only command that needs the key.

Output carries packet ids, field names, labels and counts, never a claim value or claim text. Recordings hold claim text, so a bad file is reported by location only.

`record` never runs without a worst case estimate printed first and the engineer's go.

_Drafted by /sync from the introducing change, worth a quick human pass._

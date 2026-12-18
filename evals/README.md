# evals

This folder holds the recorded model replies that the scoring harness replays, and the baseline the harness compares against.

## What is here

- `recordings/pkt-NNN.json`: one real reply from the extraction model for each development packet. Each file also stores a fingerprint of the exact request that produced the reply, plus the prompt, model and settings it was recorded with.
- `recordings/baseline.json`: the labels and counts that the last accepted run produced, for every packet and field. The score command compares each new run with this file.

The packets themselves are not here. The generator rebuilds them from a seed whenever they are needed (see `claim_intake.generator`).

## Why it is committed

Generated data normally stays out of git, because a seed can rebuild it. A model reply can't be rebuilt that way: it comes from a paid call to a model that may answer differently next time. Committing the replies lets CI score the parser on real model output with no API key, no cost, and the same answer on every run.

## Score offline

From the repository root:

```sh
uv run python -m claim_intake.scoring
```

This replays every recording through the production parser and prints the report. It exits 0 when the result equals `baseline.json`, and 1 on any difference, up or down. It also exits 1 when a recording is missing, or stale (the current code would send a different request than the one recorded). It needs no database, no `.env` and no network. CI's `score` job runs the same command.

If you change the matching or counting rules on purpose, raise `SCORING_VERSION` in `src/claim_intake/scoring/score.py` and rewrite the baseline in the same commit:

```sh
uv run python -m claim_intake.scoring --update-baseline
```

The scores themselves live in the command's output and in `baseline.json`. This README doesn't repeat them, so it can't go out of date.

## Recording again is paid

New or stale recordings come from the `record` subcommand, which calls the real model:

```sh
uv run --env-file .env python -m claim_intake.scoring record --all
```

Without `--yes`, it prints a worst case cost estimate and makes no extraction calls. Add `--yes` only after you have read that estimate and the engineer has given the go. `--packet ID` records one packet, and `--force` records every development packet again.

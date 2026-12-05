# claim_intake.graph

## Layout

`extract.py` loads one claim by id, records each extraction attempt, and saves valid parsed fields.

`flow.py` builds the LangGraph flow, `extract → review → save → END`. Its state holds only `claim_id`, because checkpoints must not hold claim text. `resume_after_decision` (used by approve and reject) resumes a thread paused at `review`, or calls the save directly when there is no graph, no paused thread, or the state read or resume raises. After a reject the save finds nothing to write.

`save.py` holds `save_approved`, the one save function for the `save` node, the direct fallback and Retry.

## Conventions

Keep paid extraction work in `extract`. The `review` node must do no work before `interrupt()`, because LangGraph runs that node again when it resumes.

Route a successful claim to `review` and every other terminal state to the graph end. A repeat invoke for a claim that is no longer `extracting` must not call the model.

The database is the source of truth, not the checkpoint. Resume only after the approval or reject has committed, and let the save read the decision by claim id; the graph never decides anything.

`save_approved` writes only for an `approved` claim with a `pending` decision, locks the decision row first, and copies the decision's stored payload and hash, never the field rows. It returns `FAILED` for a claims system or database error and never raises for one, so the `save` node never raises either. A second call after a committed save is an `ALREADY_SAVED` no op.

`GraphDeps` is built in the app lifespan. Graph paths use real Postgres in integration tests and `FakeModelClient` for free deterministic replies.

_Drafted by /sync from the introducing change, worth a quick human pass._

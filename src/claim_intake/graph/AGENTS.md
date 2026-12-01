# claim_intake.graph

## Layout

`extract.py` loads one claim by id, records each extraction attempt, and saves valid parsed fields.

`flow.py` builds the LangGraph flow. Its state holds only `claim_id`, because checkpoints must not hold claim text.

## Conventions

Keep paid extraction work in `extract`. The `review` node must do no work before `interrupt()`, because LangGraph runs that node again when it resumes.

Route a successful claim to `review` and every other terminal state to the graph end. A repeat invoke for a claim that is no longer `extracting` must not call the model.

`GraphDeps` is built in the app lifespan. Graph paths use real Postgres in integration tests and `FakeModelClient` for free deterministic replies.

_Drafted by /sync from the introducing change, worth a quick human pass._

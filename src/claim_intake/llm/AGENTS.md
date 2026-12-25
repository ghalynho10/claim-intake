# claim_intake.llm

## Layout

`client.py` defines the typed `ModelClient` seam and the safe reply and error data.

`anthropic_client.py` is the real Messages API adapter. `fake.py` makes reply shapes for tests without SDK objects or paid calls.

`prompt.py` owns the prompt text, label, and hash. The choice values (`CHOICE_VALUES`) live in `claim_intake/fields.py`, shared with the review form. `parse.py` turns plain reply JSON into checked fields and citation drops.

## Conventions

The parser is pure. Real replies, fake replies, and stored `raw_reply` values all take the same parser path.

Do not retain an SDK error message. `ModelCallError` keeps only its class name and request id, since an error can echo request details.

A field is found only with a usable value and at least one valid citation. Record why every rejected citation or value was dropped, without claim text.

A text field's value must also appear in the text its valid citations quote (whitespace deleted, both sides lowercased), or the field drops once as `value_not_in_citation` and is stored absent. The three choice fields skip this check, so each one must be in `CLOSE_LOOK_FIELDS` (`fields.py`) for a hand check; `tests/test_evidence.py` pins that.

The model may answer a field with `unreadable`, `conflicting` or `ambiguous` (`STATE_WORDS`, prompt `intake-v3`, spec 0011). A state is kept only with a citation that passes `check_citation`, and `conflicting` needs valid citations that cover two or more units; otherwise the field is stored absent as `state_without_citation`. The word is one uncited state word alone after the colon, or (AC-39) one uncited word followed only by cited evidence text; a block that ends before the word is dropped as `before_state_word`. Any other text after the word makes the whole value a value, so `"conflicting."` is not a state. No choice word may be a reserved word (`RESERVED_WORDS`).

Every field stored `absent` after the model tried to answer carries an `UnprovenReason` (`db/states.py`), set by `parse.py` and never on a plain absent. A cited line shaped like an answer (`ANSWER_SHAPE`, `field_name:`) never counts as evidence: the field drops as `cited_line_mimics_answer`. Drops name a field and a reason, never claim text, and a repeated field line drops once per cited line.

`build_request` in `anthropic_client.py` is the one definition of the body `create` sends, and `request_fingerprint` hashes it. The scorer rebuilds both to tell whether a recording is stale, so change the request only there.

Use `FakeModelClient` for normal tests. `pytest -m live` calls the paid provider and runs only after a cost estimate and the engineer's approval.

_Drafted by /sync from the introducing change, worth a quick human pass._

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

`build_request` in `anthropic_client.py` is the one definition of the body `create` sends, and `request_fingerprint` hashes it. The scorer rebuilds both to tell whether a recording is stale, so change the request only there.

Use `FakeModelClient` for normal tests. `pytest -m live` calls the paid provider and runs only after a cost estimate and the engineer's approval.

_Drafted by /sync from the introducing change, worth a quick human pass._

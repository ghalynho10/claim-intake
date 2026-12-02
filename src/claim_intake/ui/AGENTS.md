# claim_intake.ui

The review pages (spec 0005). Deliberately plain; feature 7 redesigns them.

## Layout

`router.py` holds the three HTML routes under `/claims`: `GET /claims/{id}`, `POST /claims/{id}/approve` and `POST /claims/{id}/save` (Retry).

`forms.py` parses the review form into typed values or a list of boxes in error. `pages.py` builds the template environment and holds the fixed page text. `errors.py` maps `ReviewClaimNotFound` (404) and `NotPendingReview` (409) to HTML pages.

`templates/` holds the Jinja2 templates. `static/` holds `review.css`, the vendored `htmx.min.js` and `htmx.version.txt` (its version, SHA 256, source and license), served at `/static`.

## Conventions

Post, redirect, get: every POST ends in a 303 to the claim page, which reads the result from the database. On approve the checks run in a fixed order: 404 (unknown or malformed id), 409 (not pending review), then 422 (the form).

`forms.py` is pure and checks all 19 values together before anything is written. Its messages, the error summary and the logs name a field or the name box, never a submitted value. A 422 refills only the reviewer's own typed values.

`errors.py` is the one place review errors become HTML. They share no base class with the `/api` errors, so the two handler sets cannot clash. Error pages carry fixed text only.

Claim text is untrusted. Keep autoescape on for every template, never use `|safe`, and add no inline script. Write every status as words, never as a colour alone.

Keep the focus outline at 3:1 or more against the white page; `tests/test_review_css.py` pins the ratio.

`htmx.min.js` is unused until feature 7 adds `hx-` attributes. When you replace it, update `htmx.version.txt` with the new version and SHA 256.

Form bodies need `python-multipart`; templates use `jinja2`. Both are pinned by `uv.lock`.

_Drafted by /sync from the introducing change, worth a quick human pass._

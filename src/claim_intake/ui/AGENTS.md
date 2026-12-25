# claim_intake.ui

The review pages: the claims queue, the review screen, reject, and a screen for every claim status and error (specs 0005, 0007 and 0008).

## Layout

`router.py` holds the HTML routes: `GET /claims` (the queue; `GET /` redirects to it), `GET /claims/{id}`, `POST /claims/{id}/approve`, `/reject` and `/save` (Retry). A `GET` of an action path answers 303 to the claim page.

`forms.py` parses the review and reject forms into typed values or a list of boxes in error. `labels.py` holds `FIELD_LABELS` and `FIELD_GROUPS`, the one label table for the pages and the 422 messages. `pages.py` builds the template environment, the view models and the fixed page text. `errors.py` maps `ReviewClaimNotFound` (404), `StaleApproval` (409, the document changed), `NotPendingReview` (409), any unexpected error (500) and Starlette's own 404 and 405 on page paths to HTML pages. The queue query is `db/queue.py`.

`templates/` holds the Jinja2 templates. `static/` holds `review.css`, `review.js`, the vendored `htmx.min.js` and `htmx.version.txt` (its version, SHA 256, source and license), served at `/static`.

## Conventions

Post, redirect, get: every POST ends in a 303 to the claim page, which reads the result from the database. On approve the checks run in a fixed order: 404 (unknown or malformed id), 409 stale (a valid hidden `claim_version` that is not the claim's current one, whatever the status), 409 not pending review (an invalid `claim_version` on a claim that is not pending included), then 422 (the form, a bad `claim_version` included). These early checks only choose the page; the guarded `UPDATE` in `db/review.py` is the real guard. Retry on a decision in `conflict` never calls the save.

`forms.py` is pure and checks all 19 values together before anything is written. Its messages, the error summary and the logs name a field or the name box, never a submitted value. A 422 refills only the reviewer's own typed values and reject ticks.

A field reject is a `reject_<name>` tick box (value `1`) on found rows only, inside the Approve form, and saves the field empty. `forms.py` runs the reject rules before the value rules: a tick on a field that is not found, or a tick with a different value that is not empty, is a 422. A field shows at most one error, and it always targets the value box `f_<name>`, never the tick box. "Check by hand" shows on a found field in `CLOSE_LOOK_FIELDS` (`fields.py`); it is a flag only and never adds a step to Approve.

`errors.py` is the one place review errors become HTML. They share no base class with the `/api` errors, so the two handler sets cannot clash. Error pages carry fixed text only.

A field stored absent after the model's answer was dropped (`unproven_reason` set) shows the badge words in `UNPROVEN_TEXT` ("Not proven: ...") in the `b-unproven` class, in place of "Not in the document" (`evidence_text` and `evidence_class` in `pages.py`, spec 0011). A conflicting, ambiguous or unreadable field shows its own words with its cited lines. Never print the reason word or any claim text on the page.

Claim text is untrusted. Keep autoescape on for every template, never use `|safe`, and add no inline script. Write every status as words, never as a colour alone.

Keep the focus outline at 3:1 or more against the white page; `tests/test_review_css.py` pins the ratio.

Templates hold no logic: a test allows only a short list of Jinja node types, so anything computed (a comparison, a filter, a join) belongs in a view model in `pages.py`. Every colour, length, duration and z index in `review.css` is a custom property in its one `:root` block; a test fails on any literal outside it.

Every page works with no JavaScript. `hx-boost` and `review.js` only improve it, so a boosted link or form keeps its real `href`, `action` and `method`. Pages render through one helper that sets `autofocus` on the h1 only when the request carries `HX-Request` and sends `Vary: HX-Request`, so the skip link stays the first Tab stop on a full load. `review.js` and the CSS share a class and `data-` contract (`.row` with `data-cites` and `data-note`, `.line`, `#pane-note`, `data-model`, `.review-form[data-busy]`, `.action`, `.guard`, and the `aria-describedby` order: error, changed, check, then evidence last, built in `pages.py` and kept by `review.js`); rename one only with the other.

Enter in a text box must send nothing: the review form's first submit button is a hidden, disabled `.guard`, and the busy state disables only `.action` buttons. Reject runs the same checks in the same order, the stale check included, and commits before the thread resumes.

Browser tests (`tests/test_review_browser.py`, marker `e2e`) drive the pages in Chromium; see the root commands.

When you replace `htmx.min.js`, update `htmx.version.txt` with the new version and SHA 256.

Form bodies need `python-multipart`; templates use `jinja2`. Both are pinned by `uv.lock`.

_Drafted by /sync from the introducing change, worth a quick human pass._

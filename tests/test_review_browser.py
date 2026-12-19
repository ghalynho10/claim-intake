"""The review pages in a real browser (spec 0007, AC-5 to AC-9): what only a
browser can show, the `review.js` layer, focus after a load or a boosted swap,
and page width. Opt in with `uv run --env-file .env pytest -m e2e`; needs
`uv run playwright install chromium` once.

The app runs in a thread against the test database with a fake model client
and a random key, built the way the other fixtures build it. Claims are
committed so the app's own connections see them, and deleted after each test.
pytest-playwright gives every test a fresh browser context, so no cached
static file or stored state crosses tests.
"""

import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from typing import Any
from urllib.parse import parse_qs

import pytest
import uvicorn
from playwright.sync_api import Browser, Page, Request, expect
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from claim_intake.api.app import create_app
from claim_intake.config import Settings
from claim_intake.db.review import approve_claim
from claim_intake.fields import FieldName
from claim_intake.llm.fake import FakeModelClient
from claim_intake.ui.forms import VERSION_KEY, VERSION_TARGET, VERSION_TEXT
from claim_intake.ui.pages import REJECTED_TITLE
from conftest import build_settings
from review_helpers import (
    FOUND,
    UNPROVEN_FIELD,
    delete_claim,
    make_pending_claim,
    make_states_claim,
)

pytestmark = pytest.mark.e2e

# Where review_helpers' claim cites each field: its 4 lines are line-1 to line-4.
POLICY_LINE, REPORTER_LINE, LOSS_LINE = "line-1", "line-2", "line-3"

# Every line and row whose background is not transparent: what a person sees as lit.
LIT = """() => {
  const lit = (el) => getComputedStyle(el).backgroundColor !== 'rgba(0, 0, 0, 0)';
  return {
    lines: [...document.querySelectorAll('.line')].filter(lit).map((el) => el.id),
    rows: [...document.querySelectorAll('.row')].filter(lit).map((el) => el.id),
  };
}"""

ACTIVE_ID = "() => document.activeElement && document.activeElement.id"
ACTIVE_TAG = "() => document.activeElement && document.activeElement.tagName"


@pytest.fixture(scope="module")
def live_url(settings: Settings) -> Iterator[str]:
    """The app on a free local port: test database, fake model client, a random key."""
    app = create_app(
        build_settings(settings.database_url),
        model_client=FakeModelClient([]),
        run_startup_sweep=False,
    )
    config = uvicorn.Config(
        app, host="127.0.0.1", port=0, log_config=None, access_log=False, lifespan="on"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            pytest.fail("the app did not start")
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=15)


@pytest.fixture
def browser_context_args(browser_context_args: dict[str, Any]) -> dict[str, Any]:
    """Reduced motion turns the highlight transitions off, so a read of a
    background colour never lands mid fade."""
    return {**browser_context_args, "reduced_motion": "reduce"}


SeedClaim = Callable[..., uuid.UUID]


@pytest.fixture
def seed_claim(engine: Engine) -> Iterator[SeedClaim]:
    """`seed_claim()` commits a claim waiting for review; `approved=True`
    approves it with no save, so it waits for Retry; `states=True` seeds the
    spec 0011 claim (three state rows and a not proven row). All deleted after."""
    made: list[uuid.UUID] = []

    def make(*, approved: bool = False, states: bool = False) -> uuid.UUID:
        with Session(engine) as session:
            claim_id = make_states_claim(session) if states else make_pending_claim(session)
            if approved:
                values = {name: FOUND[name][0] if name in FOUND else "" for name in FieldName}
                approve_claim(session, claim_id, "Dana Reviewer", values, seen_version=1)
            session.commit()
        made.append(claim_id)
        return claim_id

    yield make
    with Session(engine) as session:
        for claim_id in made:
            delete_claim(session, claim_id)
        session.commit()


def _lit(page: Page) -> dict[str, list[str]]:
    result: dict[str, list[str]] = page.evaluate(LIT)
    return result


def _open(page: Page, live_url: str, claim_id: uuid.UUID) -> None:
    page.goto(f"{live_url}/claims/{claim_id}")
    page.mouse.move(0, 0)


def _click(page: Page, selector: str) -> None:
    """Click, then move the pointer off, so no hover style counts as lit."""
    page.locator(selector).click()
    page.mouse.move(0, 0)


def _wait_for_settle(page: Page) -> None:
    """Wait until htmx has finished a boosted swap. Focus alone is no proof:
    the browser focuses a swapped in `[autofocus]` on the next frame, before
    htmx's settle step, which then puts back the server's `class` on every
    element with an id and so drops a highlight set in between."""
    expect(page.locator("body")).not_to_have_class(re.compile(r"\bhtmx-settling\b"))


# --- one field's evidence lit at a time (AC-8, /debug's regression) ---------------


def test_a_chip_click_after_a_focused_field_lights_only_the_chips_line(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-8 (one field lit at a time, 956a8bc)
    _open(page, live_url, seed_claim())
    page.focus("#f_reporter_name")
    assert _lit(page) == {"lines": [REPORTER_LINE], "rows": ["row-f_reporter_name"]}
    expect(page.locator("#pane-note")).to_have_text("Reporter name cites line 2")

    _click(page, f'#row-f_loss_date a.chip[href="#{LOSS_LINE}"]')

    assert page.evaluate("() => document.querySelector(':target').id") == LOSS_LINE
    assert _lit(page) == {"lines": [LOSS_LINE], "rows": []}
    expect(page.locator("#pane-note")).to_have_text("")


def test_focusing_a_third_field_lights_only_its_row_and_lines(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-8 (the old :target line steps aside while a field is lit)
    _open(page, live_url, seed_claim())
    page.focus("#f_reporter_name")
    _click(page, f'#row-f_loss_date a.chip[href="#{LOSS_LINE}"]')

    page.focus("#f_policy_number")

    assert _lit(page) == {"lines": [POLICY_LINE], "rows": ["row-f_policy_number"]}
    expect(page.locator("#pane-note")).to_have_text("Policy number cites line 1")
    assert page.evaluate(ACTIVE_ID) == "f_policy_number"


def test_clicking_the_same_chip_again_lights_its_line_again(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-8 (the hash does not change, yet the line lights again)
    _open(page, live_url, seed_claim())
    chip = f'#row-f_loss_date a.chip[href="#{LOSS_LINE}"]'
    _click(page, chip)
    page.focus("#f_policy_number")

    _click(page, chip)

    assert _lit(page) == {"lines": [LOSS_LINE], "rows": []}
    expect(page.locator("#pane-note")).to_have_text("")


def test_a_field_citing_no_line_lights_its_row_and_says_so(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-8 (a not found field has no line to light)
    _open(page, live_url, seed_claim())

    page.focus("#f_vehicle_make")

    assert _lit(page) == {"lines": [], "rows": ["row-f_vehicle_make"]}
    expect(page.locator("#pane-note")).to_have_text("Vehicle make cites no line")


@pytest.mark.parametrize(("motion", "behavior"), [("reduce", "auto"), ("no-preference", "smooth")])
def test_focus_scrolls_only_the_email_pane_and_honours_reduced_motion(
    browser: Browser, live_url: str, seed_claim: SeedClaim, motion: str, behavior: str
) -> None:
    # covers: AC-8 (1) the pane scrolls to the first cited line, reduced motion honoured
    context = browser.new_context(reduced_motion=motion)  # type: ignore[arg-type]
    try:
        page = context.new_page()
        page.add_init_script(
            """window.__scrolls = [];
            const scrollTo = Element.prototype.scrollTo;
            Element.prototype.scrollTo = function (options) {
              window.__scrolls.push([this.className, options && options.behavior]);
              return scrollTo.apply(this, arguments);
            };"""
        )
        _open(page, live_url, seed_claim())

        page.focus("#f_loss_date")

        assert page.evaluate("() => window.__scrolls") == [["email", behavior]]
        assert page.evaluate(ACTIVE_ID) == "f_loss_date"
    finally:
        context.close()


@pytest.mark.parametrize("settle_ms", [None, 500])
def test_the_listeners_survive_a_boosted_swap(
    page: Page, live_url: str, seed_claim: SeedClaim, settle_ms: int | None
) -> None:
    # covers: AC-8 (listeners sit on `document`, so a swapped body keeps them).
    # /debug's regression: it focused a field before htmx settled the swap, so the
    # settle wiped the highlight. 500 ms widens that window so the race always shows.
    _open(page, live_url, seed_claim())
    if settle_ms is not None:
        page.evaluate(f"() => {{ htmx.config.defaultSettleDelay = {settle_ms}; }}")
    _click(page, "button.action[value=approve]")  # no name: a boosted 422 swap
    expect(page.locator(".summary")).to_be_focused()
    _wait_for_settle(page)

    page.focus("#f_loss_date")
    assert _lit(page) == {"lines": [LOSS_LINE], "rows": ["row-f_loss_date"]}
    page.fill("#f_loss_time", "15:00")
    expect(page.locator("#f_loss_time-changed")).to_be_visible()
    _wait_for_settle(page)
    assert _lit(page) == {"lines": [LOSS_LINE], "rows": ["row-f_loss_time"]}


def test_without_review_js_the_review_still_approves(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-8 ("Without review.js nothing breaks"; htmx still runs)
    page.route("**/static/review.js", lambda route: route.abort())
    _open(page, live_url, seed_claim())
    page.fill("#reviewer_name", "Dana Reviewer")
    page.fill("#f_vehicle_make", "Honda")

    _click(page, "button.action[value=approve]")

    expect(page.get_by_text("Approved by Dana Reviewer")).to_be_visible()
    expect(page.get_by_text("Corrected by you")).to_have_count(1)


def test_with_javascript_off_a_chip_click_still_lights_its_line(
    browser: Browser, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-3, AC-8 (the page works as plain HTML)
    context = browser.new_context(java_script_enabled=False, reduced_motion="reduce")
    try:
        page = context.new_page()
        _open(page, live_url, seed_claim())
        assert page.evaluate("() => typeof window.htmx") == "undefined"

        _click(page, f'#row-f_loss_date a.chip[href="#{LOSS_LINE}"]')

        assert _lit(page) == {"lines": [LOSS_LINE], "rows": []}
    finally:
        context.close()


def test_next_field_then_tab_lands_in_that_fields_box(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-3 (the bar's link goes to the first field that needs attention)
    _open(page, live_url, seed_claim())

    _click(page, ".bar a.btn-link")
    page.keyboard.press("Tab")

    assert page.evaluate(ACTIVE_ID) == "f_reporter_contact"


# --- "Changed by you" follows the typed value (AC-6, AC-8) -------------------------


def test_changed_by_you_follows_the_typed_value_and_ignores_trailing_spaces(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-6, AC-8
    _open(page, live_url, seed_claim())
    box = page.locator("#f_reporter_name")
    marker = page.locator("#f_reporter_name-changed")
    expect(marker).to_be_hidden()

    box.fill("Ana Ruis")
    expect(marker).to_be_visible()
    expect(marker).to_contain_text("Changed by you")
    expect(box).to_have_attribute(
        "aria-describedby", "f_reporter_name-changed f_reporter_name-evidence"
    )

    box.fill("Ana Ruiz   ")
    expect(marker).to_be_hidden()
    expect(box).to_have_attribute("aria-describedby", "f_reporter_name-evidence")


def test_changed_by_you_follows_a_choice_field(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-6, AC-8 (selects fire `change`, not `input` alone)
    _open(page, live_url, seed_claim())
    choice = page.locator("#f_reporter_relationship")
    marker = page.locator("#f_reporter_relationship-changed")

    choice.select_option("agent")
    expect(marker).to_be_visible()
    # Spec 0008: the hand check flag stays between "changed" and the evidence.
    expect(choice).to_have_attribute(
        "aria-describedby",
        "f_reporter_relationship-changed f_reporter_relationship-check "
        "f_reporter_relationship-evidence",
    )

    choice.select_option("self")
    expect(marker).to_be_hidden()
    expect(choice).to_have_attribute(
        "aria-describedby", "f_reporter_relationship-check f_reporter_relationship-evidence"
    )


def test_after_a_422_changed_by_you_goes_right_after_the_error(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: spec 0008 AC-4 (review.js keeps the server's order, error, changed,
    # check, evidence, when the box already carries an error)
    _open(page, live_url, seed_claim())
    box = page.locator("#f_policy_number")
    box.fill("")
    page.fill("#reviewer_name", "Dana Reviewer")
    _click(page, "button.action[value=approve]")
    expect(page.locator(".summary")).to_be_focused()
    error_changed = "f_policy_number-error f_policy_number-changed f_policy_number-evidence"
    expect(box).to_have_attribute("aria-describedby", error_changed)

    box.fill(FOUND[FieldName.POLICY_NUMBER][0])
    expect(box).to_have_attribute(
        "aria-describedby", "f_policy_number-error f_policy_number-evidence"
    )

    box.fill("P-200")
    expect(box).to_have_attribute("aria-describedby", error_changed)


# --- Enter sends nothing; a click on Approve does (AC-5) ----------------------------


def test_enter_in_a_box_sends_nothing_and_a_click_on_approve_does(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-5, AC-6
    claim_id = seed_claim()
    _open(page, live_url, claim_id)
    sent: list[Request] = []
    page.on("request", lambda r: sent.append(r) if "/static/" not in r.url else None)

    page.fill("#reviewer_name", "Dana Reviewer")
    page.press("#reviewer_name", "Enter")
    page.fill("#f_vehicle_make", "Honda")
    page.press("#f_vehicle_make", "Enter")
    page.wait_for_timeout(500)  # proving an absence needs a pause
    assert sent == []

    with page.expect_response(lambda r: r.url.endswith(f"/claims/{claim_id}/approve")) as posted:
        _click(page, "button.action[value=approve]")
    assert posted.value.request.method == "POST"
    expect(page.get_by_text("Corrected by you")).to_have_count(1)


def test_reject_one_field_by_keyboard_and_see_it_saved_empty(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: spec 0008 AC-6 (keyboard only: Tab to the box, Space ticks it, Enter approves)
    claim_id = seed_claim()
    _open(page, live_url, claim_id)

    page.focus("#f_policy_number")
    page.keyboard.press("Tab")
    expect(page.locator("#reject_policy_number")).to_be_focused()
    page.keyboard.press("Space")
    expect(page.locator("#reject_policy_number")).to_be_checked()

    page.focus("#reviewer_name")
    page.keyboard.type("Dana Reviewer")
    page.focus("button.action[value=approve]")
    with page.expect_response(lambda r: r.url.endswith(f"/claims/{claim_id}/approve")):
        page.keyboard.press("Enter")

    expect(page.get_by_text("Approved by Dana Reviewer")).to_be_visible()
    policy = page.locator(".saved-item").filter(has_text="Policy number")
    expect(policy).to_contain_text("Left empty")
    expect(policy).to_contain_text("Rejected by you")
    expect(page.get_by_text("Rejected by you")).to_have_count(1)


def test_each_reject_box_names_its_field_for_a_screen_reader(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: spec 0008 AC-6 (Chromium's computed name and description, not the markup)
    _open(page, live_url, seed_claim())
    for key, label in (("policy_number", "Policy number"), ("loss_date", "Loss date")):
        box = page.locator(f"#reject_{key}")
        # Chromium adds a space before the colon, because the hidden span sits
        # outside the text flow; both read the same aloud.
        expect(box).to_have_accessible_name(
            re.compile(rf"^Wrong value, save this field empty\s?: {label}$")
        )
        expect(box).to_have_accessible_description("Found in the document")
        # The field label is for a screen reader only; the visible text is unchanged.
        row = page.locator(".reject-field").filter(has=box)
        expect(row.locator(".sr-only")).to_have_text(f": {label}")


def test_on_a_phone_a_tap_anywhere_in_the_reject_row_toggles_the_tick(
    browser: Browser, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: spec 0008 AC-6 (the touch target is at least 44 px on phones; /debug's regression:
    # only the 16 px box and the 18 px label took a tap, not the 44 px row around them)
    context = browser.new_context(
        viewport={"width": 360, "height": 800}, has_touch=True, reduced_motion="reduce"
    )
    try:
        page = context.new_page()
        _open(page, live_url, seed_claim())
        box = page.locator("#reject_policy_number")
        row = page.locator(".reject-field").filter(has=box)
        row.scroll_into_view_if_needed()
        area = row.bounding_box()
        tick = box.bounding_box()
        assert area is not None and tick is not None
        assert area["height"] >= 44
        # Spec 0008: the row starts 12 px below the value box (4 px gap, 8 px margin).
        value = page.locator("#f_policy_number").bounding_box()
        assert value is not None
        assert area["y"] - (value["y"] + value["height"]) >= 12

        # Near the top and bottom edges, over the box, the gap after it and the label.
        xs = [tick["x"] + tick["width"] / 2, tick["x"] + tick["width"] + 4, tick["x"] + 60]
        ys = [area["y"] + 4, area["y"] + area["height"] - 4]
        checked = False
        for x in xs:
            for y in ys:
                page.touchscreen.tap(x, y)
                checked = not checked
                assert box.is_checked() is checked, f"a tap at ({x:.0f}, {y:.0f}) did nothing"
    finally:
        context.close()


# --- where focus lands (AC-7, AC-9) ------------------------------------------------


@pytest.mark.parametrize("path", ["/claims", "/claims/{id}"])
def test_a_full_load_starts_at_the_top_with_the_skip_link_first(
    page: Page, live_url: str, seed_claim: SeedClaim, path: str
) -> None:
    # covers: AC-9 (d77fe6d: the h1 autofocus applies to boosted swaps only)
    page.goto(live_url + path.format(id=seed_claim()))

    assert page.evaluate(ACTIVE_TAG) == "BODY"
    assert page.evaluate("() => window.scrollY") == 0
    page.keyboard.press("Tab")

    expect(page.locator(":focus")).to_have_text("Skip to main content")


def test_a_boosted_approve_focuses_the_h1_keeps_the_url_and_stores_no_history(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-7
    claim_id = seed_claim()
    _open(page, live_url, claim_id)
    page.fill("#reviewer_name", "Dana Reviewer")

    _click(page, "button.action[value=approve]")

    expect(page.locator("h1")).to_contain_text("Claim")
    expect(page.get_by_text("Approved by Dana Reviewer")).to_be_visible()
    expect(page.locator("h1.claim-title")).to_be_focused()
    assert page.url == f"{live_url}/claims/{claim_id}"
    stored = page.evaluate("() => [...Object.keys(localStorage), ...Object.keys(sessionStorage)]")
    assert "htmx-history-cache" not in stored


def test_a_boosted_reject_focuses_the_h1(page: Page, live_url: str, seed_claim: SeedClaim) -> None:
    # covers: AC-4, AC-7
    claim_id = seed_claim()
    _open(page, live_url, claim_id)
    page.fill("#reviewer_name", "Dana Reviewer")

    _click(page, "details.reject > summary")
    _click(page, "button.action[value=reject]")

    expect(page.get_by_text(REJECTED_TITLE)).to_be_visible()
    expect(page.locator("h1.claim-title")).to_be_focused()
    assert page.url == f"{live_url}/claims/{claim_id}"


def test_a_boosted_reject_with_no_name_focuses_the_error_summary(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-4, AC-5, AC-7 (422: summary focused, disclosure open, typing kept)
    _open(page, live_url, seed_claim())
    page.fill("#f_vehicle_make", "Honda X")

    _click(page, "details.reject > summary")
    _click(page, "button.action[value=reject]")

    expect(page.locator(".summary")).to_be_focused()
    expect(page.locator(".summary a")).to_have_attribute("href", "#reviewer_name")
    expect(page.locator("details.reject")).to_have_attribute("open", "")
    expect(page.locator("#f_vehicle_make")).to_have_value("Honda X")


def test_a_boosted_retry_saves_and_focuses_the_h1(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-7 (Retry on an approved claim whose save never ran)
    claim_id = seed_claim(approved=True)
    _open(page, live_url, claim_id)

    _click(page, "button.action")

    expect(page.get_by_text("Claim version 1")).to_be_visible()
    expect(page.locator("h1.claim-title")).to_be_focused()


def test_the_pressed_button_says_it_is_busy_until_the_answer_comes(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: AC-7 (busy words, both actions disabled, the guard stays disabled)
    claim_id = seed_claim()
    _open(page, live_url, claim_id)
    page.fill("#reviewer_name", "Dana Reviewer")
    held: list[Any] = []
    page.route(f"**/claims/{claim_id}/approve", lambda route: held.append(route))

    _click(page, "button.action[value=approve]")
    page.wait_for_function("() => document.querySelector('.review-form[data-busy]')")

    expect(page.locator(".review-form")).to_have_attribute("data-busy", "approve")
    expect(page.get_by_text("Approving…")).to_be_visible()
    for button in page.locator("button.action").all():
        expect(button).to_be_disabled()
    expect(page.locator("button.guard")).to_be_disabled()

    assert len(held) == 1
    held[0].continue_()
    expect(page.get_by_text("Approved by Dana Reviewer")).to_be_visible()


# --- the page version (spec 0009) ---------------------------------------------------


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_both_buttons_send_the_page_version(
    page: Page, live_url: str, seed_claim: SeedClaim, action: str
) -> None:
    """What the browser really posts, through htmx's boosted form and the
    Reject button's `formaction`, not what the HTML says it should."""
    # covers: spec 0009 AC-1
    claim_id = seed_claim()
    _open(page, live_url, claim_id)
    page.fill("#reviewer_name", "Dana Reviewer")
    if action == "reject":
        _click(page, "details.reject > summary")

    with page.expect_request(f"**/claims/{claim_id}/{action}") as sent:
        _click(page, f"button.action[value={action}]")

    assert parse_qs(sent.value.post_data or "")[VERSION_KEY] == ["1"]
    # Wait for the answer, so the teardown never races the request.
    expect(page.locator("h1.claim-title")).to_be_focused()


def test_a_bad_page_version_links_the_reviewer_to_the_heading(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    """A hidden input cannot take focus, so the 422's link goes to the h1,
    and following it by keyboard lands there."""
    # covers: spec 0009 AC-3
    claim_id = seed_claim()
    _open(page, live_url, claim_id)
    page.fill("#reviewer_name", "Dana Reviewer")
    page.locator(f"input[name={VERSION_KEY}]").evaluate("(el) => { el.value = 'abc'; }")

    _click(page, "button.action[value=approve]")

    expect(page.locator(".summary")).to_be_focused()
    link = page.locator(f'.summary a[href="#{VERSION_TARGET}"]')
    expect(link).to_have_text(VERSION_TEXT)
    link.focus()
    page.keyboard.press("Enter")
    expect(page.locator(f"#{VERSION_TARGET}")).to_be_focused()
    # Drawn again at the claim's own version, never the sent one.
    expect(page.locator(f"input[name={VERSION_KEY}]")).to_have_value("1")


# --- no sideways page scroll (AC-9) ------------------------------------------------


@pytest.mark.parametrize("width", [375, 1280])
@pytest.mark.parametrize("path", ["/claims", "/claims/{id}"])
def test_no_sideways_page_scroll(
    page: Page, live_url: str, seed_claim: SeedClaim, width: int, path: str
) -> None:
    # covers: AC-9
    page.set_viewport_size({"width": width, "height": 800})

    page.goto(live_url + path.format(id=seed_claim()))

    scroll, client = page.evaluate(
        "() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]"
    )
    assert scroll <= client


# --- Evidence states and not proven rows (spec 0011, AC-22 to AC-24) -----------------

BADGE_COLOURS = """(id) => {
  const style = getComputedStyle(document.getElementById(id));
  return [style.color, style.backgroundColor];
}"""


def test_a_state_row_lights_its_lines_and_takes_a_typed_value_by_keyboard(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: spec 0011 AC-22 (its cited lines), AC-23 (typed value saved), keyboard only
    _open(page, live_url, seed_claim(states=True))
    # Back from the next box: the row's line chips come first, then its box.
    page.focus("#f_loss_time")
    for _ in range(5):
        page.keyboard.press("Shift+Tab")
        if page.evaluate(ACTIVE_ID) == "f_loss_date":
            break
    assert page.evaluate(ACTIVE_ID) == "f_loss_date"

    assert _lit(page) == {"lines": ["line-2", "line-3"], "rows": ["row-f_loss_date"]}
    expect(page.locator("#pane-note")).to_have_text("Loss date cites lines 2 and 3")
    expect(page.locator("#f_loss_date-evidence")).to_have_text(
        "The document gives conflicting values"
    )

    page.keyboard.type("2026-01-02")
    expect(page.locator("#f_loss_date-changed")).to_be_visible()
    page.fill("#reviewer_name", "Dana Reviewer")
    page.focus("button.action[value=approve]")
    page.keyboard.press("Enter")

    expect(page.get_by_text("Approved by Dana Reviewer")).to_be_visible()
    expect(page.get_by_text("Corrected by you")).to_have_count(1)


def test_the_not_proven_badge_has_its_own_colours_and_words(
    page: Page, live_url: str, seed_claim: SeedClaim
) -> None:
    # covers: spec 0011 AC-20, AC-24 (b-unproven drawn from its own tokens)
    _open(page, live_url, seed_claim(states=True))
    badge = f"f_{UNPROVEN_FIELD.value}-evidence"
    expect(page.locator(f"#{badge}")).to_have_text(
        "Not proven: the model's answer could not be verified in the document"
    )
    assert page.evaluate(BADGE_COLOURS, badge) == ["rgb(11, 94, 107)", "rgb(224, 242, 244)"]
    absent = page.evaluate(BADGE_COLOURS, "f_vehicle_year-evidence")
    assert absent != page.evaluate(BADGE_COLOURS, badge)

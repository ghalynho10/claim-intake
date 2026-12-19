"""The review stylesheet's build rules and contrast (spec 0007, AC-9, AC-10).

AC-10: every colour, length, duration and z index outside the one top level
`:root` block is a `var()`. A literal fails, except in a media query condition
and except `0`, `100%`, `1fr`, `auto`, `currentColor`, `transparent`,
unitless numbers and numbers inside `calc()`.

AC-9: the pair table below lists every text and focus colour on every surface
it is drawn on, with the ratio it must reach (4.5:1 text, 3:1 focus and
control lines). Adding a surface or a colour means adding its rows here.
"""

import re
from collections.abc import Iterator
from pathlib import Path

import pytest

import claim_intake.ui

CSS = Path(claim_intake.ui.__file__).parent / "static" / "review.css"
TEXT = 4.5
UI = 3.0

Block = tuple[tuple[str, ...], str, dict[str, str]]


def _blocks(css: str) -> Iterator[Block]:
    """(enclosing at-rules, selector, declarations) for every rule block."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    stack: list[str] = []
    buffer = ""
    for char in css:
        if char == "{":
            stack.append(buffer.strip())
            buffer = ""
        elif char == "}":
            body = buffer.strip()
            if body:
                declarations = {
                    name.strip(): value.strip()
                    for name, _, value in (d.partition(":") for d in body.split(";"))
                    if value.strip()
                }
                yield tuple(stack[:-1]), stack[-1], declarations
            stack.pop()
            buffer = ""
        else:
            buffer += char


BLOCKS = list(_blocks(CSS.read_text(encoding="utf-8")))
[ROOT] = [decls for at, selector, decls in BLOCKS if not at and selector == ":root"]


def token(name: str) -> str:
    value = ROOT[name]
    while (ref := re.fullmatch(r"var\((--[\w-]+)\)", value)) is not None:
        value = ROOT[ref.group(1)]
    return value


def _luminance(hex_colour: str) -> float:
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


BADGES = [
    "found",
    "absent",
    "unreadable",
    "conflicting",
    "ambiguous",
    "unproven",
    "waiting",
    "extracting",
    "unsaved",
    "saved",
    "rejected",
    "failed",
]
BADGE_BGS = [f"--badge-{b}-bg" for b in BADGES]

# (foreground token, surface token, minimum ratio). Surfaces: the page, the
# email pane and group titles (tint), chips, tags and the disabled button
# (tint-strong), hovers, the `:target` and active highlight, the error summary,
# and every badge fill (badges and notices).
PAIRS: list[tuple[str, str, float]] = [
    *[
        ("--color-text", bg, TEXT)
        for bg in [
            "--color-page",
            "--color-tint",
            "--color-tint-strong",
            "--color-tint-hover",
            "--color-row-hover",
            "--color-highlight",
            "--color-error-bg",
            *BADGE_BGS,
        ]
    ],
    *[
        ("--color-text-muted", bg, TEXT)
        for bg in [
            "--color-page",
            "--color-tint",
            "--color-tint-strong",
            "--color-row-hover",
            "--color-highlight",
        ]
    ],
    *[
        ("--color-action", bg, TEXT)
        for bg in [
            "--color-page",
            "--color-tint",
            "--color-tint-strong",
            "--color-tint-hover",
            "--color-highlight",
        ]
    ],
    *[
        ("--color-action-hover", bg, TEXT)
        for bg in ["--color-page", "--color-tint-strong", "--color-tint-hover"]
    ],
    *[
        ("--color-text-on-action", bg, TEXT)
        for bg in ["--color-action", "--color-action-hover", "--color-error", "--color-error-hover"]
    ],
    ("--color-highlight-text", "--color-highlight", TEXT),
    *[
        ("--color-error", bg, TEXT)
        for bg in ["--color-page", "--color-error-bg", "--color-highlight"]
    ],
    *[(f"--badge-{b}", f"--badge-{b}-bg", TEXT) for b in BADGES],
    *[(f"--badge-{b}", "--color-page", TEXT) for b in BADGES],
    *[(f"--badge-{b}", "--color-row-hover", TEXT) for b in BADGES],
    *[
        ("--color-focus", bg, UI)
        for bg in [
            "--color-page",
            "--color-tint",
            "--color-tint-strong",
            "--color-highlight",
            "--color-error-bg",
            *BADGE_BGS,
        ]
    ],
    ("--color-control-line", "--color-page", UI),
    ("--color-control-line", "--color-highlight", UI),
]


def test_contrast_matches_known_pairs() -> None:
    assert round(contrast("#000000", "#FFFFFF"), 2) == 21.0
    assert round(contrast("#FFFFFF", "#FFFFFF"), 2) == 1.0
    assert round(contrast("#ffbf47", "#ffffff"), 2) == 1.64


@pytest.mark.parametrize(("fg", "bg", "minimum"), PAIRS, ids=[f"{f} on {b}" for f, b, _ in PAIRS])
def test_every_pair_reaches_its_ratio(fg: str, bg: str, minimum: float) -> None:
    fg_hex, bg_hex = token(fg), token(bg)
    assert re.fullmatch(r"#[0-9a-fA-F]{6}", fg_hex), fg
    assert re.fullmatch(r"#[0-9a-fA-F]{6}", bg_hex), bg
    assert contrast(fg_hex, bg_hex) >= minimum


def test_every_colour_token_is_in_the_pair_table() -> None:
    """A colour added to :root without a pair row is a gap in the table.
    Decoration only (lines, the highlight edge, the shadow) is listed here."""
    decoration = {"--color-row-line", "--color-highlight-edge", "--color-shadow"}
    in_table = {name for fg, bg, _ in PAIRS for name in (fg, bg)}
    colours = {n for n in ROOT if n.startswith(("--color-", "--badge-"))}
    assert colours - decoration <= in_table


def test_focus_ring_is_two_px_and_uses_the_focus_token() -> None:
    [rule] = [d for at, sel, d in BLOCKS if not at and sel == ":focus-visible"]
    assert rule["outline"] == "var(--line-focus) solid var(--color-focus)"
    assert float(token("--line-focus").removesuffix("px")) >= 2


# --- The literal rule (AC-10) ------------------------------------------------

ALLOWED = {"100%", "1fr"}
DIMENSION = re.compile(r"(?<![\w-])-?\d*\.?\d+(px|rem|em|%|ms|s|deg|fr|vh|vw|ch|ex|pt)\b")
NAMED_COLOURS = re.compile(
    r"\b(white|black|red|green|blue|gray|grey|yellow|orange|purple|pink|navy|silver)\b"
)


def literals(value: str) -> list[str]:
    value = re.sub(r"var\(--[\w-]+\)", "", value)
    while (stripped := re.sub(r"calc\([^()]*\)", "", value)) != value:
        value = stripped
    found = [m.group(0) for m in DIMENSION.finditer(value) if m.group(0) not in ALLOWED]
    found += re.findall(r"#[0-9a-fA-F]{3,8}\b", value)
    found += re.findall(r"\b(?:rgb|rgba|hsl|hsla)\(", value)
    found += NAMED_COLOURS.findall(value)
    return found


def test_the_literal_checker_catches_and_allows_the_right_things() -> None:
    assert literals("12px") == ["12px"]
    assert literals("#fff") == ["#fff"]
    assert literals("rgb(0 0 0)") == ["rgb("]
    assert literals("1px solid white") == ["1px", "white"]
    assert literals("160ms") == ["160ms"]
    assert literals("0 auto 100% 1fr transparent currentColor 2 0.5") == []
    assert literals("calc(var(--a) * -1)") == []
    assert literals("translateY(calc(-100% - var(--space-4)))") == []
    assert literals("minmax(0, 1fr)") == []


def test_no_literal_outside_the_root_block() -> None:
    offenders = [
        (selector, name, value, literals(value))
        for at, selector, decls in BLOCKS
        if at or selector != ":root"
        for name, value in decls.items()
        if literals(value)
    ]
    assert offenders == []


def test_z_index_is_always_a_token() -> None:
    values = [d["z-index"] for at, sel, d in BLOCKS if "z-index" in d]
    assert values
    assert all(re.fullmatch(r"var\(--z-[\w-]+\)", v) for v in values)


def test_there_is_one_top_level_root_block_and_every_var_is_declared() -> None:
    roots = [sel for at, sel, d in BLOCKS if not at and sel == ":root"]
    assert len(roots) == 1
    declared = {name for _, _, decls in BLOCKS for name in decls if name.startswith("--")}
    text = CSS.read_text(encoding="utf-8")
    used = set(re.findall(r"var\((--[\w-]+)\)", text))
    assert used <= declared


def test_media_queries_only_add_breakpoint_widths_and_reduced_motion() -> None:
    conditions = {at for at, _, _ in BLOCKS for at in at if at.startswith("@media")}
    assert conditions == {
        "@media (prefers-reduced-motion: reduce)",
        "@media (min-width: 76rem)",
        "@media (max-width: 47.99rem)",
    }


# --- Sizes the acceptance criteria name (AC-9) ----------------------------------


def _px(name: str) -> float:
    return float(token(name).removesuffix("px"))


def test_line_chips_are_at_least_24_px() -> None:
    [chip] = [d for at, sel, d in BLOCKS if not at and sel == ".chip"]
    assert chip["min-height"] == "var(--size-chip)"
    assert chip["min-width"] == "var(--size-chip)"
    assert _px("--size-chip") >= 24


# The outer container of every page's content, and the header's: the queue,
# the review bar and layout, the decided body, and the 404, 409 and 500
# message. A new page container joins this list.
PAGE_CONTAINERS = (".top-inner", ".page", ".bar", ".layout", ".body", ".message")
PHONE = "@media (max-width: 47.99rem)"


def test_every_page_container_takes_the_phone_gutter() -> None:
    """The side gutter is 24 px, 16 px on phones, on every page."""
    assert _px("--space-5") == 24 and _px("--space-4") == 16
    narrowed = {
        part.strip()
        for at, sel, d in BLOCKS
        if at == (PHONE,) and d.get("padding-inline") == "var(--space-4)"
        for part in sel.split(",")
    }
    for container in PAGE_CONTAINERS:
        [wide] = [d for at, sel, d in BLOCKS if not at and sel == container]
        assert wide["padding"].split()[-1] == "var(--space-5)", container
        assert container in narrowed, f"{container} keeps the 24 px gutter on phones"


def test_on_phones_the_reject_row_sits_12_px_below_the_value_box() -> None:
    """Spec 0008: the row's 4 px gap plus an 8 px margin, so a stray tap near the
    value box does not tick the reject box; and the row keeps its 44 px target."""
    [phone] = [d for at, sel, d in BLOCKS if at == (PHONE,) and sel == ".reject-field"]
    assert phone["margin-top"] == "var(--space-2)"
    assert phone["min-height"] == "var(--size-touch)"
    [value] = [d for at, sel, d in BLOCKS if not at and sel == ".c-value"]
    gap = value["gap"].split()[0]
    assert gap == "var(--space-1)"
    assert _px("--space-1") + _px("--space-2") == 12
    assert _px("--size-touch") >= 44


def test_scroll_padding_keeps_targets_clear_of_the_sticky_bar() -> None:
    [html] = [d for at, sel, d in BLOCKS if not at and sel == "html"]
    assert html["scroll-padding-top"] == "var(--size-bar-offset)"
    # The bar is two rows of controls plus a name error.
    assert _px("--size-bar-offset") >= _px("--size-control") + _px("--size-input") + 3 * _px(
        "--space-3"
    )

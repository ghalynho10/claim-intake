"""The review page's focus indicator against WCAG 1.4.11 (spec 0005, AC-10).

The outline is drawn with an offset, so the page's white sits right next to it.
The test reads the colour from review.css rather than naming one, so any later
colour must still reach 3:1 against white and still cover every focusable
element the templates render.
"""

import re
from pathlib import Path

import claim_intake.ui

CSS = Path(claim_intake.ui.__file__).parent / "static" / "review.css"
WHITE = "#ffffff"
FOCUSABLE = {"a", "button", "input", "select", '[tabindex="-1"]'}


def _rules(css: str) -> list[tuple[list[str], dict[str, str]]]:
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    rules = []
    for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        declarations = {
            name.strip(): value.strip()
            for name, _, value in (d.partition(":") for d in body.split(";"))
            if value.strip()
        }
        rules.append(([s.strip() for s in selectors.split(",")], declarations))
    return rules


def _focus_outline() -> tuple[set[str], str]:
    """The elements the focus rule covers and its resolved outline colour."""
    rules = _rules(CSS.read_text(encoding="utf-8"))
    variables = {
        name: value
        for selectors, body in rules
        if selectors == [":root"]
        for name, value in body.items()
        if name.startswith("--")
    }
    [(selectors, body)] = [
        (selectors, body)
        for selectors, body in rules
        if any(s.endswith(":focus") for s in selectors) and "outline" in body
    ]
    width, style, colour = body["outline"].split()
    assert style == "solid"
    assert float(width.removesuffix("px")) >= 2
    var = re.fullmatch(r"var\((--[\w-]+)\)", colour)
    if var:
        colour = variables[var.group(1)]
    return {s.removesuffix(":focus") for s in selectors}, colour


def _luminance(hex_colour: str) -> float:
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_contrast_matches_known_pairs() -> None:
    assert round(contrast("#000000", WHITE), 2) == 21.0
    assert round(contrast(WHITE, WHITE), 2) == 1.0
    # The old amber ring, the colour the review flagged.
    assert round(contrast("#ffbf47", WHITE), 2) == 1.64


def test_focus_outline_has_3_to_1_against_white_on_every_focusable_element() -> None:
    covered, colour = _focus_outline()
    assert FOCUSABLE.issubset(covered)
    assert re.fullmatch(r"#[0-9a-fA-F]{6}", colour)
    assert contrast(colour, WHITE) >= 3.0

"""Template and label build rules (spec 0007, AC-8, AC-10). Pure: no database.

Templates hold no logic. The check is an allow list of Jinja node types, so a
comparison, arithmetic, concatenation, filter, `set`, call or slice fails, and
the view models in `pages.py` carry booleans, numbers and display text instead.
"""

import re
from pathlib import Path

import pytest
from jinja2 import nodes

from claim_intake.fields import FieldName
from claim_intake.ui.labels import FIELD_GROUPS, FIELD_LABELS
from claim_intake.ui.pages import TEMPLATES_DIR, templates

TEMPLATE_FILES = sorted(Path(TEMPLATES_DIR).glob("*.html"))

ALLOWED: tuple[type[nodes.Node], ...] = (
    nodes.Template,
    nodes.Output,
    nodes.TemplateData,
    nodes.Name,
    nodes.Getattr,
    nodes.Const,
    nodes.If,
    nodes.For,
    nodes.Not,
    nodes.Include,
    nodes.Extends,
    nodes.Block,
)


def _disallowed(source: str) -> list[str]:
    tree = templates.env.parse(source)
    return sorted(
        {type(node).__name__ for node in tree.find_all(nodes.Node)}
        - {cls.__name__ for cls in ALLOWED}
    )


def test_the_allow_list_refuses_logic() -> None:
    assert _disallowed("{% if a %}{{ b.c }}{% endif %}{% for x in y %}{{ x }}{% endfor %}") == []
    assert _disallowed("{% if not a %}x{% endif %}{% include 'base.html' %}") == []
    assert "Compare" in _disallowed('{% if a == "b" %}x{% endif %}')
    assert _disallowed("{{ a + 1 }}") == ["Add"]
    assert _disallowed("{{ a ~ b }}") == ["Concat"]
    assert _disallowed("{{ a|upper }}") == ["Filter"]
    assert _disallowed("{% set a = 1 %}") == ["Assign"]
    assert _disallowed("{{ a() }}") == ["Call"]
    assert "Slice" in _disallowed("{{ a[:3] }}")
    assert _disallowed("{% if a and b %}x{% endif %}") == ["And"]


@pytest.mark.parametrize("template", TEMPLATE_FILES, ids=lambda p: p.name)
def test_every_template_holds_no_logic(template: Path) -> None:
    assert _disallowed(template.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("template", TEMPLATE_FILES, ids=lambda p: p.name)
def test_no_inline_script_handler_or_unescaped_output(template: Path) -> None:
    """Claim text is untrusted: autoescape stays on and no script is inline."""
    source = template.read_text(encoding="utf-8")
    for tag in re.findall(r"<script\b[^>]*>", source):
        assert re.search(r'\bsrc="/static/[\w.-]+\.js"', tag), tag
    assert "</script>" not in source.replace("></script>", "")
    assert not re.search(r"\son[a-z]+\s*=", source)
    assert "javascript:" not in source
    assert "|safe" not in source.replace(" ", "")
    assert "autoescape" not in source


def test_every_field_has_one_label_and_sits_in_exactly_one_group() -> None:
    assert list(FIELD_LABELS) == list(FieldName)
    assert all(label.strip() for label in FIELD_LABELS.values())
    assert len(set(FIELD_LABELS.values())) == len(FieldName)
    grouped = [name for _, names in FIELD_GROUPS for name in names]
    assert grouped == list(FieldName)  # each once, in contract order
    assert [title for title, _ in FIELD_GROUPS] == [
        "Reporter and policy",
        "Loss",
        "Vehicle",
        "Other party",
        "Injuries and police",
    ]


def test_autoescape_is_on() -> None:
    rendered = templates.env.from_string("{{ x }}").render(x="<b>")
    assert rendered == "&lt;b&gt;"

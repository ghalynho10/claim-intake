"""A small HTML reader for the review page tests, on the standard library parser.

It collects what the acceptance criteria check: the page language, landmarks,
the document lines, each form control with its value and label, the error
summary links, buttons in tree order, links, scripts and meta tags, and every
element's text and attributes by id.
"""

from dataclasses import dataclass, field
from html.parser import HTMLParser

VOID = {"input", "meta", "link", "br", "img", "hr"}


@dataclass
class Control:
    tag: str
    name: str | None
    value: str
    attrs: dict[str, str | None]
    options: list[str] = field(default_factory=list)


@dataclass
class Element:
    tag: str
    attrs: dict[str, str | None]
    text: str = ""

    def classes(self) -> list[str]:
        return (self.attrs.get("class") or "").split()


class Page(HTMLParser):
    def __init__(self, html: str) -> None:
        super().__init__(convert_charrefs=True)
        self.lang: str | None = None
        self.mains = 0
        self.lines: list[str] = []
        self.controls: dict[str, Control] = {}
        # Hidden inputs by name: they carry no id or label (a hidden input
        # cannot take focus), so they are kept apart from `controls`.
        self.hidden: dict[str, list[str]] = {}
        self.label_for: dict[str, str] = {}
        self.summary_links: list[tuple[str, str]] = []
        self.text_by_id: dict[str, str] = {}
        self.attrs_by_id: dict[str, dict[str, str | None]] = {}
        self.scripts: list[dict[str, str | None]] = []
        self.metas: list[dict[str, str | None]] = []
        self.buttons: list[Element] = []
        self.links: list[Element] = []
        self.forms: list[dict[str, str | None]] = []
        self.all_attrs: list[tuple[str, dict[str, str | None]]] = []
        self._stack: list[tuple[str, dict[str, str | None]]] = []
        self._select: Control | None = None
        self._option_value: str | None = None
        self._option_selected = False
        self._buffers: dict[int, list[str]] = {}
        self._open: dict[int, Element] = {}
        self.feed(html)
        self.close()

    def _in(self, tag: str, cls: str | None = None) -> bool:
        return any(
            t == tag and (cls is None or cls in (a.get("class") or "").split())
            for t, a in self._stack
        )

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        attrs = dict(attrs_list)
        self.all_attrs.append((tag, attrs))
        if attrs.get("id"):
            self.attrs_by_id[attrs["id"] or ""] = attrs
        if tag == "html":
            self.lang = attrs.get("lang")
        if tag == "main":
            self.mains += 1
        if tag == "script":
            self.scripts.append(attrs)
        if tag == "meta":
            self.metas.append(attrs)
        if tag == "form":
            self.forms.append(attrs)
        if tag == "input" and attrs.get("type") == "hidden":
            self.hidden.setdefault(attrs.get("name") or "", []).append(attrs.get("value") or "")
        elif tag == "input" and attrs.get("id"):
            self.controls[attrs["id"] or ""] = Control(
                tag, attrs.get("name"), attrs.get("value") or "", attrs
            )
        if tag == "select":
            self._select = Control(tag, attrs.get("name"), "", attrs)
            self.controls[attrs.get("id") or ""] = self._select
        if tag == "option":
            self._option_value = attrs.get("value") or ""
            self._option_selected = "selected" in attrs
        if tag in VOID:
            return
        self._stack.append((tag, attrs))
        self._buffers[len(self._stack)] = []
        if tag in ("button", "a"):
            element = Element(tag, attrs)
            (self.buttons if tag == "button" else self.links).append(element)
            self._open[len(self._stack)] = element

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID or not self._stack:
            return
        depth = len(self._stack)
        open_tag, attrs = self._stack.pop()
        text = " ".join("".join(self._buffers.pop(depth, [])).split())
        if depth in self._open:
            self._open.pop(depth).text = text
        is_line = open_tag == "span" and "line-text" in (attrs.get("class") or "").split()
        if is_line and self._in("ol", "email-lines"):
            self.lines.append(text)
        if open_tag == "label" and attrs.get("for"):
            self.label_for[attrs["for"] or ""] = text
        if open_tag == "a" and self._in("div", "summary"):
            self.summary_links.append(((attrs.get("href") or ""), text))
        if open_tag == "option" and self._select is not None:
            assert self._option_value is not None
            self._select.options.append(self._option_value)
            if self._option_selected:
                self._select.value = self._option_value
        if open_tag == "select":
            self._select = None
        if attrs.get("id"):
            self.text_by_id[attrs["id"] or ""] = text

    def handle_data(self, data: str) -> None:
        for depth in self._buffers:
            self._buffers[depth].append(data)

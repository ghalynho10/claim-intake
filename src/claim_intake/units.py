"""Cutting a document into evidence units, one per non blank line (spec 0004).

All cutting lives here, so the unit positions the model cites, the rows the
database stores and the packet lines scoring compares can never disagree.
"""

from collections.abc import Sequence


def _lines(text: str) -> list[str]:
    return text.replace("\r\n", "\n").split("\n")


def _is_blank(line: str) -> bool:
    return not line.strip()


def split_units(text: str) -> list[str]:
    """The non blank lines of `text`, each kept exactly as written.

    Trailing and double spaces stay, because the model cites the text as sent
    and the citation check compares against it. A unit's position is its index
    in the returned list.
    """
    return [line for line in _lines(text) if not _is_blank(line)]


def unit_position(lines: Sequence[str], index: int) -> int:
    """The unit position of line `index` of a document given as lines.

    Counts the non blank lines before it with the same rule as `split_units`.
    Never match by text: a document can repeat a line.
    """
    if _is_blank(lines[index]):
        raise ValueError(f"line {index} is blank, so it has no unit")
    return sum(1 for line in lines[:index] if not _is_blank(line))

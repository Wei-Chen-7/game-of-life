"""Run-length-encoded (RLE) pattern import and export.

RLE is the format Life patterns are actually distributed in — it is what you get
when you copy a pattern off LifeWiki or out of Golly.  A file looks like::

    #N Gosper glider gun
    #C The first known gun, found by Bill Gosper in 1970.
    x = 36, y = 9, rule = B3/S23
    24bo$22bobo$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o$2o8bo3bob2o
    4bobo$10bo5bo7bo$11bo3bo$12b2o!

Lines beginning with ``#`` carry metadata, the ``x = ..., y = ...`` line gives
the bounding box and (optionally) the rule, and the body encodes cells as runs:
``b`` is dead, ``o`` is alive, ``$`` ends a row and ``!`` ends the pattern, each
optionally preceded by a repeat count.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .rules import LIFE, Rule

__all__ = ["RLEPattern", "parse_rle", "format_rle"]

_HEADER_RE = re.compile(
    r"^\s*x\s*=\s*(?P<x>\d+)\s*,\s*y\s*=\s*(?P<y>\d+)\s*(?:,\s*rule\s*=\s*(?P<rule>[^,\s]+))?",
    re.I,
)


@dataclass
class RLEPattern:
    """A pattern decoded from RLE.

    Attributes
    ----------
    cells:
        2-D ``uint8`` board of zeros and ones.
    rule:
        The :class:`~life.rules.Rule` named in the header (Life if unstated).
    name:
        The ``#N`` name, if the file had one.
    comments:
        Any ``#C``/``#c`` comment lines.
    """

    cells: np.ndarray
    rule: Rule = LIFE
    name: str | None = None
    comments: list[str] = field(default_factory=list)

    @property
    def shape(self):
        """The ``(rows, cols)`` shape of the decoded board."""
        return self.cells.shape

    @property
    def population(self) -> int:
        """The number of live cells."""
        return int(self.cells.sum())

    def coordinates(self) -> np.ndarray:
        """Return the live cells as an ``(n, 2)`` array of ``(row, col)``."""
        return np.argwhere(self.cells)

    def __repr__(self) -> str:
        label = f" {self.name!r}" if self.name else ""
        return (
            f"<RLEPattern{label} {self.shape[1]}x{self.shape[0]} "
            f"population={self.population} rule={self.rule.format()}>"
        )


def parse_rle(text: str) -> RLEPattern:
    """Decode an RLE string into an :class:`RLEPattern`.

    The header's ``x``/``y`` set the board size when present; otherwise the
    board is cropped to the cells that were actually decoded.  Both ``b`` and
    ``.`` are accepted for a dead cell, and any other letter counts as alive
    (multi-state files collapse onto "alive", including the two-letter states
    ``pA`` to ``yO``, which are one cell each).
    """
    name: str | None = None
    comments: list[str] = []
    rule: Rule | None = None
    width = height = None
    body_parts: list[str] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            tag, _, value = line[1:2], None, line[2:].strip()
            if tag.upper() == "N":
                name = value
            elif tag.upper() == "C":
                comments.append(value)
            elif tag == "r":
                rule = Rule.parse(value)
            continue
        if width is None:
            m = _HEADER_RE.match(line)
            if m:
                width, height = int(m.group("x")), int(m.group("y"))
                if m.group("rule") and rule is None:
                    rule = Rule.parse(m.group("rule"))
                continue
        body_parts.append(line)

    live: list[tuple[int, int]] = []
    row = col = 0
    run = ""
    # A prefix ``p``..``y`` before ``A``..``X`` extends the state number; it is not
    # a cell of its own, and once everything is "alive" it carries no information.
    body = re.sub(r"[p-y](?=[A-X])", "", "".join(body_parts))
    for ch in body:
        if ch.isdigit():
            run += ch
            continue
        if ch.isspace():
            continue  # keep a pending count: "3 o" is still three cells
        count = int(run) if run else 1
        run = ""
        if ch == "!":
            break
        if ch == "$":
            row += count
            col = 0
        elif ch in "b.":
            col += count
        elif ch.isalpha():
            live.extend((row, col + i) for i in range(count))
            col += count
        # anything else (stray punctuation) is ignored

    if live:
        coords = np.array(live, dtype=int)
        rows = height if height is not None else int(coords[:, 0].max() + 1)
        cols = width if width is not None else int(coords[:, 1].max() + 1)
        # Grow the board if the header under-reported the extent.
        rows = max(rows, int(coords[:, 0].max() + 1))
        cols = max(cols, int(coords[:, 1].max() + 1))
        cells = np.zeros((rows, cols), dtype=np.uint8)
        cells[coords[:, 0], coords[:, 1]] = 1
    else:
        cells = np.zeros((height or 0, width or 0), dtype=np.uint8)

    return RLEPattern(cells=cells, rule=rule or LIFE, name=name, comments=comments)


def format_rle(cells, rule: Rule | None = None, name: str | None = None,
               comments=None, wrap: int = 70) -> str:
    """Encode a board as an RLE string.

    Trailing dead cells in a row and trailing empty rows are omitted, as the
    format intends, and body lines are wrapped at ``wrap`` characters without
    splitting a count from its tag.  ``rule`` defaults to the rule ``cells``
    carries (a :class:`~life.grid.Grid` or :class:`RLEPattern`), else Life.
    """
    if rule is None:
        rule = getattr(cells, "rule", LIFE)
    cells = cells.cells if hasattr(cells, "cells") else np.asarray(cells)
    cells = (cells != 0).astype(np.uint8)
    rows, cols = cells.shape

    lines: list[str] = []
    if name:
        lines.append(f"#N {name}")
    for comment in comments or []:
        lines.append(f"#C {comment}")
    lines.append(f"x = {cols}, y = {rows}, rule = {rule.format()}")

    def encode_row(row: np.ndarray) -> str:
        """Encode one row as runs, dropping trailing dead cells."""
        live_cols = np.flatnonzero(row)
        if live_cols.size == 0:
            return ""
        out = []
        limit = int(live_cols[-1]) + 1  # ignore the dead tail
        i = 0
        while i < limit:
            value = row[i]
            j = i
            while j < limit and row[j] == value:
                j += 1
            count = j - i
            token = "o" if value else "b"
            out.append(token if count == 1 else f"{count}{token}")
            i = j
        return "".join(out)

    encoded = [encode_row(cells[r]) for r in range(rows)]
    # Drop trailing blank rows so the pattern ends at its last live cell.
    while encoded and encoded[-1] == "":
        encoded.pop()

    body = "$".join(encoded) + "!"
    # Collapse runs of empty rows ("$$$" -> "3$") the way the format prefers.
    body = re.sub(r"\${2,}", lambda m: f"{len(m.group(0))}$", body)

    line = ""
    for token in re.findall(r"\d*\D", body):
        if line and len(line) + len(token) > wrap:
            lines.append(line)
            line = ""
        line += token
    lines.append(line)
    return "\n".join(lines) + "\n"

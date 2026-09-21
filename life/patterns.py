"""A library of named Life patterns, stored as ``(row, col)`` coordinates.

Every pattern is a list of live-cell coordinates relative to the top-left of
its own bounding box, so it can be stamped anywhere on a board.  Patterns are
grouped by behaviour:

* **still lifes** — never change: ``block``, ``beehive``, ``loaf``, ``tub``,
  ``boat``, ``ship``, ``pond``;
* **oscillators** — return to their start after a fixed period: ``blinker`` and
  ``toad`` and ``beacon`` (period 2), ``pulsar`` (period 3);
* **spaceships** — translate across the board: ``glider`` and ``lwss``;
* **guns** — emit spaceships forever: the ``gosper_glider_gun``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "PATTERNS",
    "get_pattern",
    "pattern_names",
    "bounding_box",
    "to_board",
]


def _grid_to_coords(rows: list[str]) -> list[tuple[int, int]]:
    """Convert an ASCII drawing (``"O"``/``"."``) into live-cell coordinates."""
    return [
        (r, c)
        for r, line in enumerate(rows)
        for c, ch in enumerate(line)
        if ch not in ".0 "
    ]


# -- still lifes -----------------------------------------------------------
_BLOCK = _grid_to_coords([
    "OO",
    "OO",
])
_BEEHIVE = _grid_to_coords([
    ".OO.",
    "O..O",
    ".OO.",
])
_LOAF = _grid_to_coords([
    ".OO.",
    "O..O",
    ".O.O",
    "..O.",
])
# The other still lifes that random soups throw up constantly; having them
# named lets the census (life.census) identify most of what a soup leaves behind.
_TUB = _grid_to_coords([
    ".O.",
    "O.O",
    ".O.",
])
_BOAT = _grid_to_coords([
    "OO.",
    "O.O",
    ".O.",
])
_SHIP = _grid_to_coords([
    "OO.",
    "O.O",
    ".OO",
])
_POND = _grid_to_coords([
    ".OO.",
    "O..O",
    "O..O",
    ".OO.",
])

# -- oscillators -----------------------------------------------------------
_BLINKER = _grid_to_coords([
    "OOO",
])
_TOAD = _grid_to_coords([
    ".OOO",
    "OOO.",
])
_BEACON = _grid_to_coords([
    "OO..",
    "OO..",
    "..OO",
    "..OO",
])


def _pulsar() -> list[tuple[int, int]]:
    """The 13x13, period-3 pulsar (48 live cells), built from its symmetry."""
    coords = []
    # Horizontal triples appear on rows 0, 5, 7, 12 at columns {2,3,4} and {8,9,10}.
    for r in (0, 5, 7, 12):
        for c in (2, 3, 4, 8, 9, 10):
            coords.append((r, c))
    # Vertical triples appear on columns 0, 5, 7, 12 at rows {2,3,4} and {8,9,10}.
    for r in (2, 3, 4, 8, 9, 10):
        for c in (0, 5, 7, 12):
            coords.append((r, c))
    return coords


_PULSAR = _pulsar()

# -- spaceships ------------------------------------------------------------
_GLIDER = _grid_to_coords([
    ".O.",
    "..O",
    "OOO",
])
# Lightweight spaceship: period 4, travels two cells every period.
_LWSS = _grid_to_coords([
    "O..O.",
    "....O",
    "O...O",
    ".OOOO",
])

# -- guns ------------------------------------------------------------------
_GOSPER_GLIDER_GUN = _grid_to_coords([
    "........................O...........",
    "......................O.O...........",
    "............OO......OO............OO.",
    "...........O...O....OO............OO.",
    "OO........O.....O...OO..............",
    "OO........O...O.OO....O.O...........",
    "..........O.....O.......O...........",
    "...........O...O....................",
    "............OO......................",
])


PATTERNS: dict[str, list[tuple[int, int]]] = {
    "block": _BLOCK,
    "beehive": _BEEHIVE,
    "loaf": _LOAF,
    "tub": _TUB,
    "boat": _BOAT,
    "ship": _SHIP,
    "pond": _POND,
    "blinker": _BLINKER,
    "toad": _TOAD,
    "beacon": _BEACON,
    "pulsar": _PULSAR,
    "glider": _GLIDER,
    "lwss": _LWSS,
    "gosper_glider_gun": _GOSPER_GLIDER_GUN,
}


def pattern_names() -> list[str]:
    """Return the sorted list of registered pattern names."""
    return sorted(PATTERNS)


def get_pattern(name: str) -> np.ndarray:
    """Return a pattern's coordinates as an ``(n, 2)`` integer array.

    Raises ``KeyError`` with the list of valid names if ``name`` is unknown.
    """
    key = name.lower()
    if key not in PATTERNS:
        raise KeyError(f"unknown pattern {name!r}; choose from {pattern_names()}")
    return np.array(PATTERNS[key], dtype=int)


def bounding_box(pattern) -> tuple[int, int]:
    """Return the ``(height, width)`` of a pattern's bounding box."""
    coords = get_pattern(pattern) if isinstance(pattern, str) else np.asarray(pattern)
    coords = coords.reshape(-1, 2)
    return int(coords[:, 0].max() + 1), int(coords[:, 1].max() + 1)


def to_board(pattern, shape=None, pad: int = 0, center: bool = True) -> np.ndarray:
    """Render a pattern into a ``uint8`` board.

    Parameters
    ----------
    pattern:
        A pattern name or an iterable of ``(row, col)`` coordinates.
    shape:
        Optional ``(rows, cols)`` for the output board.  If omitted, the board
        is the pattern's bounding box grown by ``pad`` cells on every side.
    pad:
        Border of empty cells around the pattern (used only when ``shape`` is
        omitted, or together with ``center`` for placement).
    center:
        When ``True`` (and ``shape`` is given) the pattern is centred.
    """
    coords = get_pattern(pattern) if isinstance(pattern, str) else np.asarray(pattern)
    coords = coords.reshape(-1, 2)
    h, w = int(coords[:, 0].max() + 1), int(coords[:, 1].max() + 1)
    if shape is None:
        shape = (h + 2 * pad, w + 2 * pad)
        top, left = pad, pad
    elif center:
        top = (shape[0] - h) // 2
        left = (shape[1] - w) // 2
    else:
        top = left = pad
    board = np.zeros(shape, dtype=np.uint8)
    rows = (coords[:, 0] + top) % shape[0]
    cols = (coords[:, 1] + left) % shape[1]
    board[rows, cols] = 1
    return board

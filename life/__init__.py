"""``life`` — Conway's Game of Life and a small cellular-automata toolkit.

A compact, NumPy-vectorised engine for two-state totalistic cellular automata.
The board is toroidal, the step is a neighbour-count convolution plus a lookup,
and the rule is any ``B{birth}/S{survival}`` string — Conway's Life is just the default.

Quick start
-----------
>>> from life import Grid
>>> g = Grid.empty((20, 20)).place("glider")
>>> g.step(4).population
5

The public API is small on purpose:

* :class:`Grid`            – the board and its evolution;
* :func:`step`, :func:`neighbor_counts` – the functional core;
* :class:`Rule` and the named presets (:data:`LIFE`, :data:`HIGHLIFE`, …);
* the pattern helpers (:func:`get_pattern`, :func:`to_board`, …);
* :func:`parse_rle` / :func:`format_rle` to read and write patterns from the wild;
* :func:`census` to name what a random soup leaves behind;
* :class:`LangtonsAnt` – a different cellular automaton entirely;
* the plotting helpers (:func:`save_board`, :func:`save_montage`, :func:`save_gif`).
"""

from .ant import DIRECTIONS, HIGHWAY_PERIOD, LangtonsAnt, find_highway
from .census import analyze, census, components, identify, settle
from .grid import Grid, neighbor_counts, step
from .patterns import (
    PATTERNS,
    bounding_box,
    get_pattern,
    pattern_names,
    to_board,
)
from .plotting import board_figure, save_board, save_gif, save_montage
from .rle import RLEPattern, format_rle, parse_rle
from .rules import (
    DAY_AND_NIGHT,
    HIGHLIFE,
    LIFE,
    PRESETS,
    SEEDS,
    Rule,
)

__version__ = "0.1.0"

__all__ = [
    # engine
    "Grid",
    "step",
    "neighbor_counts",
    # rules
    "Rule",
    "LIFE",
    "HIGHLIFE",
    "DAY_AND_NIGHT",
    "SEEDS",
    "PRESETS",
    # patterns
    "PATTERNS",
    "get_pattern",
    "pattern_names",
    "bounding_box",
    "to_board",
    # RLE import/export
    "RLEPattern",
    "parse_rle",
    "format_rle",
    # census
    "census",
    "settle",
    "components",
    "analyze",
    "identify",
    # Langton's ant
    "LangtonsAnt",
    "find_highway",
    "DIRECTIONS",
    "HIGHWAY_PERIOD",
    # plotting
    "board_figure",
    "save_board",
    "save_montage",
    "save_gif",
    "__version__",
]

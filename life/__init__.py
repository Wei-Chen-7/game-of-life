"""``life`` — Conway's Game of Life and a small cellular-automata toolkit.

A compact, NumPy-vectorised engine for two-state totalistic cellular automata.
The board is toroidal, the step is a single convolution plus a lookup, and the
rule is any ``B{birth}/S{survival}`` string — Conway's Life is just the default.
"""

from .grid import Grid, neighbor_counts, step
from .patterns import (
    PATTERNS,
    bounding_box,
    get_pattern,
    pattern_names,
    to_board,
)
from .plotting import board_figure, save_board, save_gif, save_montage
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
    # plotting
    "board_figure",
    "save_board",
    "save_montage",
    "save_gif",
    "__version__",
]

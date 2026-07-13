"""``life`` — Conway's Game of Life and a small cellular-automata toolkit.

A compact, NumPy-vectorised engine for two-state totalistic cellular automata.
The board is toroidal, the step is a single convolution plus a lookup, and the
rule is any ``B{birth}/S{survival}`` string — Conway's Life is just the default.
"""

from .grid import Grid, neighbor_counts, step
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
    "Grid",
    "step",
    "neighbor_counts",
    "Rule",
    "LIFE",
    "HIGHLIFE",
    "DAY_AND_NIGHT",
    "SEEDS",
    "PRESETS",
    "__version__",
]

"""The cellular-automaton engine: a toroidal board and a vectorised step.

The board is a 2-D ``uint8`` array of zeros (dead) and ones (live) with
*periodic* (toroidal) boundaries — the top edge wraps to the bottom and the
left edge wraps to the right.  Advancing one generation is two array
operations: count the eight neighbours of every cell at once, then apply the
:class:`~life.rules.Rule`'s lookup tables.  There is no Python loop over cells.
"""

from __future__ import annotations

import numpy as np

from .rules import LIFE, Rule

__all__ = ["neighbor_counts", "step", "Grid"]


def neighbor_counts(board: np.ndarray) -> np.ndarray:
    """Return the number of live neighbours of every cell (toroidal).

    Any non-zero entry is a live cell.  The board is copied into a frame one cell
    larger on every side, filled from the opposite edges so they are periodic.
    The 3x3 box sum is then separable — add three rows, then three columns — and
    subtracting the cell itself leaves its eight neighbours.  The result is a
    ``uint8`` array the same shape as ``board`` with values in ``0..8``.
    """
    b = (np.asarray(board) != 0).astype(np.uint8)
    rows, cols = b.shape
    if b.size == 0:
        return b
    p = np.empty((rows + 2, cols + 2), dtype=np.uint8)
    p[1:-1, 1:-1] = b
    p[0, 1:-1], p[-1, 1:-1] = b[-1], b[0]
    p[:, 0], p[:, -1] = p[:, -2], p[:, 1]  # after the rows, so corners wrap too
    triples = p[:-2] + p[1:-1] + p[2:]
    return triples[:, :-2] + triples[:, 1:-1] + triples[:, 2:] - b


def step(board: np.ndarray, rule: Rule = LIFE) -> np.ndarray:
    """Advance ``board`` by one generation under ``rule`` and return a new array."""
    return rule.apply(np.asarray(board), neighbor_counts(board))


class Grid:
    """A Game-of-Life board that evolves under a given rule.

    Parameters
    ----------
    cells:
        2-D array-like; any non-zero entry is treated as a live cell.
    rule:
        A :class:`~life.rules.Rule` or a rulestring such as ``"B3/S23"``.
        Defaults to Conway's Life.

    The board has toroidal boundaries, so a pattern that runs off one edge
    reappears on the opposite edge.
    """

    def __init__(self, cells, rule: Rule | str = LIFE):
        cells = np.asarray(cells)
        if cells.ndim != 2:
            raise ValueError("cells must be a 2-D array")
        self.cells = (cells != 0).astype(np.uint8)
        self.rule = rule if isinstance(rule, Rule) else Rule.parse(rule)
        self.generation = 0

    # -- constructors ------------------------------------------------------
    @classmethod
    def empty(cls, shape, rule: Rule | str = LIFE) -> "Grid":
        """Return an all-dead board of the given ``shape``."""
        return cls(np.zeros(shape, dtype=np.uint8), rule)

    @classmethod
    def random(cls, shape, density: float = 0.3, seed=None, rule: Rule | str = LIFE) -> "Grid":
        """Return a board seeded with random live cells at ``density`` occupancy.

        ``seed`` is passed to :func:`numpy.random.default_rng`, so a fixed seed
        gives a fully reproducible soup.
        """
        rng = np.random.default_rng(seed)
        cells = (rng.random(shape) < density).astype(np.uint8)
        return cls(cells, rule)

    # -- properties --------------------------------------------------------
    @property
    def shape(self):
        """The ``(rows, cols)`` shape of the board."""
        return self.cells.shape

    @property
    def population(self) -> int:
        """The number of live cells."""
        return int(self.cells.sum())

    # -- editing -----------------------------------------------------------
    def place(self, pattern, top: int = 0, left: int = 0, center: bool = False) -> "Grid":
        """Stamp a pattern onto the board (in place) and return ``self``.

        ``pattern`` may be a registered pattern name (e.g. ``"glider"``) or an
        iterable of ``(row, col)`` coordinates.  Coordinates are placed at the
        offset ``(top, left)`` and wrap around the torus.  With ``center=True``
        the pattern is centred and ``top``/``left`` are ignored.
        """
        from .patterns import get_pattern

        coords = get_pattern(pattern) if isinstance(pattern, str) else np.asarray(pattern)
        coords = np.asarray(coords).reshape(-1, 2)
        if center:
            h = coords[:, 0].max() + 1
            w = coords[:, 1].max() + 1
            top = (self.shape[0] - h) // 2
            left = (self.shape[1] - w) // 2
        rows = (coords[:, 0] + top) % self.shape[0]
        cols = (coords[:, 1] + left) % self.shape[1]
        self.cells[rows, cols] = 1
        return self

    # -- evolution ---------------------------------------------------------
    def step(self, n: int = 1) -> "Grid":
        """Advance the board by ``n`` generations in place and return ``self``."""
        for _ in range(n):
            self.cells = step(self.cells, self.rule)
        self.generation += n
        return self

    def evolved(self, n: int = 1) -> "Grid":
        """Return a *copy* advanced by ``n`` generations, leaving ``self`` intact."""
        return self.copy().step(n)

    def population_history(self, n: int) -> np.ndarray:
        """Advance ``n`` generations in place, returning populations at each step.

        The returned array has length ``n + 1`` and starts with the current
        population.
        """
        pops = [self.population]
        for _ in range(n):
            self.step()
            pops.append(self.population)
        return np.asarray(pops)

    def frames(self, n: int):
        """Yield ``n + 1`` board snapshots (advancing a copy), including the start."""
        g = self.copy()
        yield g.cells.copy()
        for _ in range(n):
            g.step()
            yield g.cells.copy()

    # -- misc --------------------------------------------------------------
    def copy(self) -> "Grid":
        """Return a deep copy of this grid (cells, rule and generation count)."""
        g = Grid(self.cells.copy(), self.rule)
        g.generation = self.generation
        return g

    def __eq__(self, other) -> bool:
        if isinstance(other, Grid):
            return np.array_equal(self.cells, other.cells)
        return np.array_equal(self.cells, np.asarray(other))

    def __array__(self, dtype=None, copy=None):
        if copy is None:
            return self.cells if dtype is None else self.cells.astype(dtype)
        return np.array(self.cells, dtype=dtype, copy=copy)

    def __repr__(self) -> str:
        return (
            f"Grid(shape={self.shape}, population={self.population}, "
            f"rule={self.rule.format()}, generation={self.generation})"
        )

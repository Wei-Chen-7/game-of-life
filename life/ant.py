"""Langton's ant — a different cellular automaton, on the same toroidal board.

The ant sits on a grid of white (0) and black (1) cells facing one of four
directions and obeys two rules:

* on a **white** cell: turn 90° right, flip the cell to black, step forward;
* on a **black** cell: turn 90° left, flip the cell to white, step forward.

That is the whole machine.  It is famous because the behaviour is chaotic for
roughly ten thousand steps and then, without anything in the rules saying so,
the ant locks into a 104-step cycle that builds a diagonal "highway" and runs
off to infinity.

Unlike Life, the ant is inherently *sequential* — each step depends on the cell
the previous step landed on — so the loop here is a genuine Python loop over
steps rather than a vectorised array update.
"""

from __future__ import annotations

import numpy as np

__all__ = ["DIRECTIONS", "HIGHWAY_PERIOD", "LangtonsAnt", "find_highway"]

#: Unit steps for the four headings, in clockwise order: up, right, down, left.
#: Turning right is ``(d + 1) % 4``; turning left is ``(d - 1) % 4``.
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))

#: The period of the emergent highway cycle.
HIGHWAY_PERIOD = 104


class LangtonsAnt:
    """An ant walking a toroidal grid of white/black cells.

    Parameters
    ----------
    shape:
        ``(rows, cols)`` of the board.  Make it large enough that the ant does
        not wrap around during the run you care about.
    position:
        Starting ``(row, col)``; defaults to the centre of the board.
    direction:
        Starting heading, an index into :data:`DIRECTIONS` (0 = up).
    """

    def __init__(self, shape=(600, 600), position=None, direction: int = 0):
        self.cells = np.zeros(shape, dtype=np.uint8)
        if position is None:
            position = (shape[0] // 2, shape[1] // 2)
        self.row, self.col = int(position[0]), int(position[1])
        self.direction = int(direction) % 4
        self.steps = 0

    # -- state -------------------------------------------------------------
    @property
    def shape(self):
        """The ``(rows, cols)`` shape of the board."""
        return self.cells.shape

    @property
    def position(self) -> tuple[int, int]:
        """The ant's current ``(row, col)``."""
        return (self.row, self.col)

    @property
    def state(self) -> tuple[int, int, int]:
        """The ant's ``(row, col, direction)`` — everything but the board."""
        return (self.row, self.col, self.direction)

    @property
    def population(self) -> int:
        """The number of black cells."""
        return int(self.cells.sum())

    # -- evolution ---------------------------------------------------------
    def step(self, n: int = 1) -> "LangtonsAnt":
        """Advance the ant ``n`` steps in place and return ``self``."""
        cells = self.cells
        rows, cols = cells.shape
        r, c, d = self.row, self.col, self.direction
        for _ in range(n):
            if cells[r, c]:
                d = (d - 1) % 4  # black: turn left, and bleach the cell
                cells[r, c] = 0
            else:
                d = (d + 1) % 4  # white: turn right, and blacken the cell
                cells[r, c] = 1
            dr, dc = DIRECTIONS[d]
            r = (r + dr) % rows
            c = (c + dc) % cols
        self.row, self.col, self.direction = r, c, d
        self.steps += n
        return self

    def window(self, radius: int = 15) -> np.ndarray:
        """Return the square patch of cells centred on the ant.

        Used to compare the ant's immediate surroundings between cycles; the
        patch is taken with wrap-around so it works anywhere on the torus.
        """
        rows = (np.arange(-radius, radius + 1) + self.row) % self.shape[0]
        cols = (np.arange(-radius, radius + 1) + self.col) % self.shape[1]
        return self.cells[np.ix_(rows, cols)]

    def __repr__(self) -> str:
        return (
            f"LangtonsAnt(shape={self.shape}, steps={self.steps}, "
            f"position={self.position}, direction={self.direction}, "
            f"black={self.population})"
        )


def find_highway(max_steps: int = 20000, period: int = HIGHWAY_PERIOD,
                 shape=(600, 600), confirm_cycles: int = 8):
    """Locate the step at which the ant settles into its highway.

    The highway is detected from the ant's own state: once it is building the
    highway, its ``(row, col, direction)`` repeats every ``period`` steps up to a
    constant diagonal displacement.  A candidate step is accepted only when that
    same displacement holds for ``confirm_cycles`` consecutive cycles, which
    rules out coincidental matches during the chaotic phase.

    Returns
    -------
    ``(onset, displacement)`` where ``onset`` is the first step of the first
    highway cycle and ``displacement`` is the ``(drow, dcol)`` the ant moves per
    cycle, or ``(None, None)`` if no highway appears within ``max_steps``.
    """
    ant = LangtonsAnt(shape=shape)
    # Record the ant's state after every step; the board is not stored.
    states = [ant.state]
    for _ in range(max_steps):
        ant.step()
        states.append(ant.state)

    needed = confirm_cycles * period
    for t in range(len(states) - needed - 1):
        r0, c0, d0 = states[t]
        r1, c1, d1 = states[t + period]
        if d1 != d0:
            continue
        delta = (r1 - r0, c1 - c0)
        if delta == (0, 0):
            continue
        # Require the same displacement and heading for several more cycles.
        if all(
            states[t + k * period] == (r0 + k * delta[0], c0 + k * delta[1], d0)
            for k in range(2, confirm_cycles + 1)
        ):
            return t, delta
    return None, None

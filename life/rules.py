"""Named cellular-automaton rulesets and ``B{birth}/S{survival}`` parsing.

A *totalistic* two-state rule is fully described by two sets of integers:

* **birth**    – neighbour counts that turn a dead cell alive, and
* **survival** – neighbour counts that keep a live cell alive.

Conway's Life is ``B3/S23``: a dead cell with exactly three live neighbours is
born, and a live cell survives on two or three neighbours.  Everything else in
this module is a small variation on that idea.
"""

from __future__ import annotations

import re

import numpy as np

__all__ = [
    "Rule",
    "LIFE",
    "HIGHLIFE",
    "DAY_AND_NIGHT",
    "SEEDS",
    "PRESETS",
]

# ``B`` followed by zero or more digits, ``/``, ``S`` followed by zero or more
# digits.  Case-insensitive; either order (``B3/S23`` or ``S23/B3``) is accepted.
_RULE_RE = re.compile(r"^(?P<b>[bs])(?P<bd>[0-8]*)/(?P<s>[bs])(?P<sd>[0-8]*)$", re.I)


class Rule:
    """A totalistic 2-state rule ``B{birth}/S{survival}``.

    Parameters
    ----------
    birth, survival:
        Iterables of neighbour counts (integers in ``0..8``).
    name:
        Optional human-readable label (e.g. ``"Life"``).

    The rule pre-computes two length-9 boolean lookup tables so that applying it
    to a whole board is a single fancy-index into the tables — no per-cell Python
    loop.
    """

    __slots__ = ("birth", "survival", "name", "_birth_lut", "_survival_lut")

    def __init__(self, birth, survival, name: str | None = None):
        self.birth = frozenset(int(n) for n in birth)
        self.survival = frozenset(int(n) for n in survival)
        if not all(0 <= n <= 8 for n in self.birth | self.survival):
            raise ValueError("neighbour counts must lie in 0..8")
        self.name = name
        # Boolean lookup tables indexed by neighbour count (0..8).
        self._birth_lut = np.array([n in self.birth for n in range(9)], dtype=bool)
        self._survival_lut = np.array(
            [n in self.survival for n in range(9)], dtype=bool
        )

    # -- construction / serialisation --------------------------------------
    @classmethod
    def parse(cls, rulestring: str, name: str | None = None) -> "Rule":
        """Build a :class:`Rule` from a ``"B3/S23"`` style string.

        Accepts either order and any capitalisation, so ``"b3/s23"`` and
        ``"S23/B3"`` both parse to Conway's Life.  An empty digit run is allowed
        (Seeds is ``"B2/S"``).
        """
        if isinstance(rulestring, cls):
            return rulestring
        m = _RULE_RE.match(rulestring.strip())
        if not m:
            raise ValueError(f"cannot parse rulestring {rulestring!r}")
        parts = {m.group("b").lower(): m.group("bd"), m.group("s").lower(): m.group("sd")}
        if set(parts) != {"b", "s"}:
            raise ValueError(f"rulestring must have one B and one S part: {rulestring!r}")
        birth = (int(d) for d in parts["b"])
        survival = (int(d) for d in parts["s"])
        return cls(birth, survival, name=name)

    def format(self) -> str:
        """Return the canonical ``"B.../S..."`` string for this rule."""
        b = "".join(str(n) for n in sorted(self.birth))
        s = "".join(str(n) for n in sorted(self.survival))
        return f"B{b}/S{s}"

    # -- evaluation --------------------------------------------------------
    def apply(self, board: np.ndarray, neighbors: np.ndarray) -> np.ndarray:
        """Return the next board given the current board and neighbour counts.

        ``board`` and ``neighbors`` are 2-D arrays of the same shape; the result
        is a ``uint8`` array of zeros and ones.  The two boolean lookup tables
        turn the rule into two vectorised fancy-indexes.
        """
        alive = board.astype(bool)
        born = ~alive & self._birth_lut.take(neighbors)
        survives = alive & self._survival_lut.take(neighbors)
        return (born | survives).astype(np.uint8)

    # -- dunder helpers ----------------------------------------------------
    def __eq__(self, other) -> bool:
        return (
            isinstance(other, Rule)
            and self.birth == other.birth
            and self.survival == other.survival
        )

    def __hash__(self) -> int:
        return hash((self.birth, self.survival))

    def __repr__(self) -> str:
        label = f" {self.name!r}" if self.name else ""
        return f"<Rule {self.format()}{label}>"

    def __str__(self) -> str:
        return self.format()


# -- named presets ---------------------------------------------------------
LIFE = Rule({3}, {2, 3}, name="Life")
HIGHLIFE = Rule({3, 6}, {2, 3}, name="HighLife")
DAY_AND_NIGHT = Rule({3, 6, 7, 8}, {3, 4, 6, 7, 8}, name="Day & Night")
SEEDS = Rule({2}, set(), name="Seeds")

#: Presets keyed by lower-case name, for convenient lookup.
PRESETS = {
    "life": LIFE,
    "highlife": HIGHLIFE,
    "day & night": DAY_AND_NIGHT,
    "daynight": DAY_AND_NIGHT,
    "seeds": SEEDS,
}

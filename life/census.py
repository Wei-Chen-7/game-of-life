"""Take a census of the objects a random soup leaves behind.

Run a random field for long enough and what remains is a scattering of *still
lifes* (blocks, beehives, loaves, …), small *oscillators* (overwhelmingly
blinkers) and the occasional *glider* still cruising.  This module finds those
leftovers and names them:

1. evolve the soup (:func:`settle`);
2. split the board into connected clumps of live cells (:func:`components`);
3. evolve each clump on its own to measure its period and how far it travels
   per period (:func:`analyze`);
4. match it against the pattern library, up to translation, the eight square
   symmetries and any phase of its oscillation (:func:`identify`).

Anything unrecognised is still counted, bucketed by period and size, so the
totals always account for every clump on the board.

A caveat worth stating: the board is a torus, so a glider never escapes.  It
circles around, and unless its lane is clear it crashes into the debris, which
restarts local activity.  A soup may therefore take a long time to settle, and the
census reports whatever is genuinely still in motion as ``unsettled`` rather
than pretending otherwise.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.ndimage import binary_dilation, find_objects, label

from .grid import Grid, step
from .patterns import to_board
from .rules import LIFE, Rule

__all__ = [
    "settle",
    "components",
    "analyze",
    "identify",
    "census",
    "CENSUS_PATTERNS",
]

#: Patterns the census tries to name.  The Gosper gun is excluded because it
#: never settles; the spaceships are included so a glider still crossing the
#: board is reported as a glider rather than as debris.
CENSUS_PATTERNS = (
    "block", "beehive", "loaf", "tub", "boat", "ship", "pond",
    "blinker", "toad", "beacon", "pulsar",
    "glider", "lwss",
)

# 8-connectivity: cells touching edge-on *or* diagonally belong to one object.
_CONNECTIVITY = np.ones((3, 3), dtype=int)


def _crop(board: np.ndarray) -> np.ndarray:
    """Return the board cropped to the bounding box of its live cells."""
    live = np.argwhere(board)
    if live.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    (r0, c0), (r1, c1) = live.min(axis=0), live.max(axis=0)
    return board[r0:r1 + 1, c0:c1 + 1].astype(np.uint8)


def _origin(board: np.ndarray) -> tuple[int, int]:
    """Return the top-left corner of the board's live bounding box."""
    live = np.argwhere(board)
    return tuple(live.min(axis=0)) if live.size else (0, 0)


def _key(board: np.ndarray) -> tuple:
    """A hashable canonical key for a cropped board."""
    cropped = _crop(board)
    return (cropped.shape, cropped.tobytes())


def _symmetries(board: np.ndarray):
    """Yield the eight square symmetries (four rotations, each also mirrored)."""
    for flipped in (board, np.fliplr(board)):
        for k in range(4):
            yield np.rot90(flipped, k)


def settle(grid: Grid, max_generations: int = 2000) -> Grid:
    """Evolve ``grid`` in place until it repeats a state exactly, or the cap.

    Returns the grid.  Detection is by exact board hash, so a field that has
    frozen into still lifes and blinkers stops early.  A glider circling a clear
    lane also repeats, but only once it is back where it started: ``4 * n``
    generations on an ``n`` by ``n`` board.
    """
    seen: set[bytes] = set()
    for _ in range(max_generations):
        digest = grid.cells.tobytes()
        if digest in seen:
            break
        seen.add(digest)
        grid.step()
    return grid


def _longest_empty_cut(occupied: np.ndarray) -> int:
    """Return an index in the middle of the longest circular run of empty lines.

    ``occupied`` flags the rows (or columns) that contain live cells.
    """
    n = len(occupied)
    empty = ~occupied
    if not empty.any():
        return 0
    doubled = np.concatenate([empty, empty])
    best_len = best_start = 0
    i = 0
    while i < 2 * n:
        if not doubled[i]:
            i += 1
            continue
        j = i
        while j < 2 * n and doubled[j]:
            j += 1
        if i < n and (j - i) > best_len:
            best_len, best_start = min(j - i, n), i
        i = j
    return (best_start + best_len // 2) % n


def _cut_torus(cells: np.ndarray) -> np.ndarray:
    """Roll the board so its array boundary lies in empty space.

    ``scipy.ndimage`` labelling does not wrap, so an object straddling the array
    edge would be split into two phantom fragments.  The board is a torus, so we
    are free to roll it; cutting through the middle of the longest empty band of
    rows and columns keeps whole objects together.
    """
    shift_r = _longest_empty_cut(cells.any(axis=1))
    shift_c = _longest_empty_cut(cells.any(axis=0))
    return np.roll(np.roll(cells, -shift_r, axis=0), -shift_c, axis=1)


def _join_across_seam(labelled: np.ndarray, count: int) -> set[int]:
    """Merge labels that touch across the array edge, in place.

    Rolling the board (:func:`_cut_torus`) keeps objects whole only when some
    band of rows *and* some band of columns is empty, which a crowded board does
    not offer.  Returns the labels that now span the seam.
    """
    parent = list(range(count + 1))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for first, last in ((labelled[0], labelled[-1]), (labelled[:, 0], labelled[:, -1])):
        for shift in (-1, 0, 1):  # 8-connectivity, so diagonals count
            pairs = np.stack([first, np.roll(last, shift)], axis=1)
            for a, b in np.unique(pairs[(pairs != 0).all(axis=1)], axis=0).tolist():
                a, b = sorted((root(a), root(b)))
                parent[b] = a

    roots = [root(i) for i in range(count + 1)]
    labelled[...] = np.array(roots)[labelled]
    return {r for i, r in enumerate(roots) if r != i}


def components(board, group_neighbours: bool = True) -> list[np.ndarray]:
    """Split a board into independent clumps, each cropped to its own box.

    Two objects only two cells apart are *not* independent: the dead cell
    between them counts live neighbours from both, so it may come alive and the
    pair evolves as one thing.  By default the board is therefore dilated by one
    cell before labelling, which groups anything close enough to interact into a
    single clump.  Pass ``group_neighbours=False`` for plain 8-connectivity.
    """
    cells = board.cells if isinstance(board, Grid) else np.asarray(board)
    cells = _cut_torus((cells != 0).astype(np.uint8))
    if not cells.any():
        return []
    mask = cells
    if group_neighbours:
        wrapped = np.pad(cells, 1, mode="wrap")  # so the dilation is toroidal too
        mask = binary_dilation(wrapped, structure=_CONNECTIVITY)[1:-1, 1:-1]
    labelled, count = label(mask, structure=_CONNECTIVITY)
    spanning = _join_across_seam(labelled, count)
    out = []
    for i, box in enumerate(find_objects(labelled), start=1):
        if box is None:
            continue  # merged into another label
        if i in spanning:
            # Roll this clump on its own: its rows and columns do have a gap.
            out.append(_crop(_cut_torus(((labelled == i) & (cells != 0)).astype(np.uint8))))
            continue
        # Keep only this clump's live cells; a neighbour may share the box.
        patch = ((labelled[box] == i) & (cells[box] != 0)).astype(np.uint8)
        if patch.any():
            out.append(patch)
    return out


def analyze(component: np.ndarray, max_period: int = 16, pad: int = 20,
            rule: Rule = LIFE):
    """Measure a clump's period and the distance it travels per period.

    The clump is placed on a generously padded empty board so it cannot interact
    with anything, then evolved until its *shape* returns to the start. Because
    the comparison is made on the cropped bounding box, a spaceship counts as
    periodic and its displacement is reported.

    Returns
    -------
    ``(period, (drow, dcol))`` — a still life is ``(1, (0, 0))``, a blinker
    ``(2, (0, 0))``, a glider ``(4, (1, 1))``.  Returns ``(None, None)`` if the
    clump does not close a cycle within ``max_period`` generations, which means
    it is still reacting.
    """
    clump = _crop(component)
    h, w = clump.shape
    board = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.uint8)
    board[pad:pad + h, pad:pad + w] = clump
    start_key, start_origin = _key(board), _origin(board)

    current = board
    for period in range(1, max_period + 1):
        current = step(current, rule)
        if not current.any():
            return None, None  # the clump annihilated itself
        if _key(current) == start_key:
            origin = _origin(current)
            return period, (int(origin[0] - start_origin[0]),
                            int(origin[1] - start_origin[1]))
    return None, None


def _build_reference() -> dict[tuple, str]:
    """Map every symmetry and phase of each census pattern to its name."""
    table: dict[tuple, str] = {}
    for name in CENSUS_PATTERNS:
        board = to_board(name, pad=20)
        period, _ = analyze(board)
        phase = board
        for _ in range(period or 1):
            for variant in _symmetries(_crop(phase)):
                table.setdefault(_key(variant), name)
            phase = step(phase, LIFE)
    return table


_REFERENCE: dict[tuple, str] | None = None


def identify(component: np.ndarray) -> str | None:
    """Name a clump by matching it to the pattern library, or return ``None``.

    Matching is up to translation (the clump is cropped), the eight square
    symmetries, and the phase of the oscillation, so a blinker lying on its side
    halfway through its cycle is still a blinker, and so is a glider in any of
    its four phases and eight orientations.
    """
    global _REFERENCE
    if _REFERENCE is None:
        _REFERENCE = _build_reference()
    return _REFERENCE.get(_key(component))


def census(grid: Grid, max_generations: int = 2000) -> Counter:
    """Settle ``grid`` and return a :class:`~collections.Counter` of its objects.

    Recognised objects are counted by name; the rest are bucketed as
    ``"other still life (n cells)"``, ``"other period-k oscillator"``,
    ``"other spaceship (period k)"`` or ``"unsettled (n cells)"``, so the counts
    account for every clump on the board.

    Clumps are analysed under the grid's own rule.  The library names describe
    Life behaviour, so under another rule a clump is only given a name if it
    still behaves the way that name implies.
    """
    settle(grid, max_generations=max_generations)
    tally: Counter = Counter()
    for clump in components(grid):
        name = identify(clump)
        if name is not None and (
            grid.rule == LIFE or analyze(clump, rule=grid.rule) == analyze(clump)
        ):
            tally[name] += 1
            continue
        period, displacement = analyze(clump, rule=grid.rule)
        size = int(clump.sum())
        if period is None:
            tally[f"unsettled ({size} cells)"] += 1
        elif displacement != (0, 0):
            tally[f"other spaceship (period {period})"] += 1
        elif period == 1:
            tally[f"other still life ({size} cells)"] += 1
        else:
            tally[f"other period-{period} oscillator"] += 1
    return tally

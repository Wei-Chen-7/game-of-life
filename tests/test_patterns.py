"""Rule-checking tests for the named pattern library.

These assertions are *exact*, not statistical: still lifes never change,
oscillators return after their period (and differ before it), spaceships
translate by a known offset, and the Gosper gun grows without bound.
"""

import numpy as np
import pytest

from life import Grid, get_pattern, pattern_names, to_board


def shifted(board: np.ndarray, drow: int, dcol: int) -> np.ndarray:
    """Return the board translated by ``(drow, dcol)`` on the torus."""
    return np.roll(np.roll(board, drow, axis=0), dcol, axis=1)


# -- library completeness --------------------------------------------------
def test_library_has_all_named_patterns():
    """Every pattern promised in the README is registered."""
    expected = {
        "block", "beehive", "loaf",
        "blinker", "toad", "beacon", "pulsar",
        "glider", "lwss", "gosper_glider_gun",
    }
    assert expected <= set(pattern_names())


@pytest.mark.parametrize(
    "name,pop",
    [
        ("block", 4), ("beehive", 6), ("loaf", 7),
        ("blinker", 3), ("toad", 6), ("beacon", 8), ("pulsar", 48),
        ("glider", 5), ("lwss", 9), ("gosper_glider_gun", 36),
    ],
)
def test_pattern_cell_counts(name, pop):
    """Each pattern has its canonical number of live cells."""
    assert len(get_pattern(name)) == pop


# -- still lifes -----------------------------------------------------------
@pytest.mark.parametrize("name", ["block", "beehive", "loaf"])
def test_still_lifes_are_unchanged(name):
    """Still lifes are identical after 1 and after many generations."""
    g = Grid(to_board(name, pad=3))
    start = g.cells.copy()
    assert np.array_equal(g.evolved(1).cells, start)
    assert np.array_equal(g.evolved(100).cells, start)


# -- period-2 oscillators --------------------------------------------------
@pytest.mark.parametrize("name", ["blinker", "toad", "beacon"])
def test_period_two_oscillators(name):
    """These return to their start after exactly 2 generations, differing at 1."""
    g = Grid(to_board(name, shape=(16, 16)))
    start = g.cells.copy()
    assert not np.array_equal(g.evolved(1).cells, start)
    assert np.array_equal(g.evolved(2).cells, start)


# -- period-3 oscillator ---------------------------------------------------
def test_pulsar_period_three():
    """The pulsar returns after exactly 3 generations and not before."""
    g = Grid(to_board("pulsar", shape=(21, 21)))
    start = g.cells.copy()
    assert not np.array_equal(g.evolved(1).cells, start)
    assert not np.array_equal(g.evolved(2).cells, start)
    assert np.array_equal(g.evolved(3).cells, start)


# -- spaceships ------------------------------------------------------------
def test_glider_translates_by_one_one_after_four():
    """A glider is its start translated by (+1, +1) after exactly 4 generations."""
    g = Grid(to_board("glider", shape=(30, 30)))
    start = g.cells.copy()
    after4 = g.evolved(4).cells
    assert np.array_equal(after4, shifted(start, 1, 1))
    assert not np.array_equal(after4, start)


def test_lwss_translates_by_two_after_four():
    """The LWSS returns to its shape displaced by two cells after 4 generations."""
    g = Grid(to_board("lwss", shape=(30, 30)))
    start = g.cells.copy()
    after4 = g.evolved(4).cells
    # Verified empirically: the LWSS travels two cells east per period.
    assert np.array_equal(after4, shifted(start, 0, 2))
    assert not np.array_equal(after4, start)


# -- the Gosper glider gun -------------------------------------------------
def test_gosper_gun_is_unbounded():
    """The gun emits one 5-cell glider every 30 generations: +5 population each period.

    The board is large enough that no emitted glider wraps around the torus and
    collides with the gun during the window under test, so growth is monotone.
    """
    g = Grid.empty((100, 100)).place("gosper_glider_gun", top=1, left=1)
    assert g.population == 36  # the gun itself is 36 cells
    pops = g.population_history(180)
    # Sample the population every 30 generations across the first six emissions.
    milestones = [int(pops[k]) for k in range(0, 181, 30)]
    assert milestones == [36, 41, 46, 51, 56, 61, 66]
    # Equivalently: exactly one glider (5 cells) is added every 30 generations.
    for k in range(0, 151, 30):
        assert int(pops[k + 30]) - int(pops[k]) == 5

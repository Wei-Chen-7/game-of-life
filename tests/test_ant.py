"""Rule-checking tests for Langton's ant, including the emergent highway."""

import numpy as np
import pytest

from life import HIGHWAY_PERIOD, LangtonsAnt, find_highway

# Measured on an empty 600x600 board starting at the centre facing up.
# These are observations of this implementation, not tuned constants.
ONSET = 9895
DISPLACEMENT = (2, -2)
CELLS_PER_CYCLE = 12


def test_first_four_steps_draw_a_block():
    """From an empty board the ant turns right four times, blackening a 2x2 block."""
    ant = LangtonsAnt(shape=(21, 21))
    r, c = ant.position
    ant.step(4)
    assert ant.population == 4
    assert set(map(tuple, np.argwhere(ant.cells))) == {
        (r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)
    }
    # Four right turns bring it back to its starting cell and heading.
    assert ant.position == (r, c)
    assert ant.direction == 0


def test_fifth_step_bleaches_a_black_cell():
    """Landing back on a black cell, the ant turns left and clears it."""
    ant = LangtonsAnt(shape=(21, 21)).step(5)
    assert ant.population == 3  # one of the four cells flipped back to white
    assert ant.direction == 3  # turned left from "up" to "left"


def test_ant_is_deterministic():
    """The same start state always produces the same board."""
    a = LangtonsAnt(shape=(60, 60)).step(500)
    b = LangtonsAnt(shape=(60, 60)).step(500)
    assert np.array_equal(a.cells, b.cells)
    assert a.state == b.state


def test_highway_emerges_after_about_ten_thousand_steps():
    """The famous result: chaos until ~10k steps, then a periodic highway."""
    onset, displacement = find_highway(max_steps=20000, shape=(600, 600))
    assert onset == ONSET
    assert displacement == DISPLACEMENT
    # The headline claim is "about ten thousand steps".
    assert 9000 < onset < 11000


def test_highway_is_genuinely_periodic():
    """In the highway the ant's state advances by a constant offset every cycle."""
    ant = LangtonsAnt(shape=(600, 600)).step(ONSET)
    row, col, direction = ant.state
    for k in range(1, 11):
        ant.step(HIGHWAY_PERIOD)
        assert ant.direction == direction
        assert ant.position == (row + k * DISPLACEMENT[0], col + k * DISPLACEMENT[1])


def test_highway_lays_down_a_fixed_number_of_cells_per_cycle():
    """Past the first cycle the highway adds exactly 12 black cells each period."""
    ant = LangtonsAnt(shape=(600, 600)).step(ONSET + HIGHWAY_PERIOD)
    previous = ant.population
    for _ in range(20):
        ant.step(HIGHWAY_PERIOD)
        assert ant.population - previous == CELLS_PER_CYCLE
        previous = ant.population


def test_highway_repeats_its_local_pattern():
    """Once clear of the chaotic blob, the ant's surroundings repeat every cycle."""
    # Twelve cycles is enough for the blob to fall outside a radius-8 window.
    ant = LangtonsAnt(shape=(600, 600)).step(ONSET + 12 * HIGHWAY_PERIOD)
    window = ant.window(8).copy()
    for _ in range(10):
        ant.step(HIGHWAY_PERIOD)
        assert np.array_equal(ant.window(8), window)


def test_chaotic_phase_is_not_periodic():
    """Before the highway the same 104-step displacement does not hold."""
    ant = LangtonsAnt(shape=(600, 600)).step(5000)
    before = ant.state
    ant.step(HIGHWAY_PERIOD)
    moved = (ant.state[0] - before[0], ant.state[1] - before[1])
    assert not (ant.direction == before[2] and moved == DISPLACEMENT)


def test_ant_does_not_wrap_during_the_run():
    """The 600x600 board is big enough that the torus never interferes."""
    ant = LangtonsAnt(shape=(600, 600))
    rows, cols = [], []
    for _ in range(20000):
        ant.step()
        rows.append(ant.row)
        cols.append(ant.col)
    assert 0 < min(rows) and max(rows) < 599
    assert 0 < min(cols) and max(cols) < 599


@pytest.mark.parametrize("steps,expected", [(1000, 118), (5000, 344), (20000, 1872)])
def test_black_cell_counts(steps, expected):
    """Measured black-cell counts at fixed checkpoints (regression guard)."""
    assert LangtonsAnt(shape=(600, 600)).step(steps).population == expected


def test_highway_is_found_at_the_last_step_that_can_confirm_it():
    """Eight cycles after the onset is exactly enough evidence."""
    assert find_highway(max_steps=ONSET + 8 * HIGHWAY_PERIOD) == (ONSET, DISPLACEMENT)

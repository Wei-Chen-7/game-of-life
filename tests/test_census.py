"""Tests for the soup census: period/displacement analysis and identification."""

import numpy as np
import pytest

from life import Grid, analyze, census, components, identify, settle, to_board
from life.census import CENSUS_PATTERNS, _crop, _symmetries
from life.grid import step


@pytest.mark.parametrize(
    "name,expected",
    [
        ("block", (1, (0, 0))), ("beehive", (1, (0, 0))), ("loaf", (1, (0, 0))),
        ("tub", (1, (0, 0))), ("boat", (1, (0, 0))), ("ship", (1, (0, 0))),
        ("pond", (1, (0, 0))),
        ("blinker", (2, (0, 0))), ("toad", (2, (0, 0))), ("beacon", (2, (0, 0))),
        ("pulsar", (3, (0, 0))),
        ("glider", (4, (1, 1))), ("lwss", (4, (0, 2))),
    ],
)
def test_analyze_reports_period_and_displacement(name, expected):
    """Still lifes sit still, oscillators return in place, spaceships travel."""
    assert analyze(to_board(name)) == expected


@pytest.mark.parametrize("name", CENSUS_PATTERNS)
def test_identify_is_invariant_to_phase_and_orientation(name):
    """Every phase, rotation and reflection of a pattern is named correctly."""
    board = to_board(name, pad=20)
    period, _ = analyze(board)
    phase = board
    for _ in range(period or 1):
        for variant in _symmetries(_crop(phase)):
            assert identify(variant) == name
        phase = step(phase)


def test_identify_returns_none_for_an_unknown_shape():
    """An object outside the library is not force-fitted to a name."""
    # A "long boat" — a genuine still life, but not one we have registered.
    long_boat = np.array(
        [[0, 1, 0, 0],
         [1, 0, 1, 0],
         [0, 1, 0, 1],
         [0, 0, 1, 0]], dtype=np.uint8
    )
    assert analyze(long_boat) == (1, (0, 0))  # it really is a still life
    assert identify(long_boat) is None


def test_components_separates_well_spaced_objects():
    """Two objects far apart are two clumps."""
    grid = Grid.empty((40, 40)).place("block", top=2, left=2).place("blinker", top=20, left=20)
    clumps = components(grid)
    assert len(clumps) == 2
    assert {identify(c) for c in clumps} == {"block", "blinker"}


def test_components_groups_objects_close_enough_to_interact():
    """Objects two cells apart share a dead neighbour, so they count as one clump."""
    grid = Grid.empty((40, 40)).place("block", top=10, left=10).place("block", top=10, left=14)
    assert len(components(grid)) == 1
    # With plain 8-connectivity they would look like two separate blocks.
    assert len(components(grid, group_neighbours=False)) == 2


def test_components_handles_objects_straddling_the_torus_seam():
    """A block split across the wrap-around edge is still one block, not two."""
    grid = Grid.empty((30, 30))
    # Place a block so it straddles both the row and the column seam.
    grid.cells[[29, 29, 0, 0], [29, 0, 29, 0]] = 1
    clumps = components(grid)
    assert len(clumps) == 1
    assert identify(clumps[0]) == "block"


def test_settle_detects_a_frozen_board_immediately():
    """A board of still lifes repeats at once, so settling stops early."""
    grid = Grid.empty((30, 30)).place("block", top=5, left=5)
    settle(grid, max_generations=500)
    assert grid.generation < 5


def test_census_of_a_handmade_board_counts_exactly():
    """A board we built by hand is reported back object for object."""
    grid = (
        Grid.empty((60, 60))
        .place("block", top=2, left=2)
        .place("beehive", top=2, left=20)
        .place("blinker", top=2, left=40)
        .place("loaf", top=20, left=2)
        .place("boat", top=20, left=20)
        .place("pond", top=20, left=40)
    )
    tally = census(grid, max_generations=50)
    assert dict(tally) == {
        "block": 1, "beehive": 1, "blinker": 1,
        "loaf": 1, "boat": 1, "pond": 1,
    }


def test_census_of_a_seeded_soup_is_dominated_by_blocks_and_blinkers():
    """The classic soup statistics: blocks and blinkers are the commonest debris.

    Measured on this exact seeded soup, which settles into a period-2 cycle.
    """
    grid = Grid.random((100, 100), density=0.30, seed=2026)
    tally = census(grid, max_generations=2000)
    assert grid.generation == 1056  # the board repeats a state here
    assert tally["block"] == 14
    assert tally["blinker"] == 6
    assert tally["beehive"] == 8
    # Everything on the board is accounted for, and nothing is left reacting.
    assert sum(v for k, v in tally.items() if k.startswith("unsettled")) == 0
    # Blocks are the single most common object.
    assert tally.most_common(1)[0][0] == "block"


@pytest.mark.parametrize(
    "corners,group,expected",
    [
        # Two blocks interact across the only gaps there are to cut through.
        ([(11, 11), (6, 7), (0, 3)], True, [4, 8]),
        # No row or column is empty, so every cut goes through some block.
        ([(8, 2), (10, 10), (3, 6), (1, 4), (11, 8), (3, 0)], False, [4, 4, 8, 8]),
    ],
)
def test_components_do_not_depend_on_where_the_seam_falls(corners, group, expected):
    """A torus has no edge, so shifting a crowded board must not change the split."""
    grid = Grid.empty((12, 12))
    for top, left in corners:
        grid.place("block", top=top, left=left)
    for dr in range(12):
        for dc in range(12):
            clumps = components(np.roll(grid.cells, (dr, dc), axis=(0, 1)), group)
            assert sorted(int(c.sum()) for c in clumps) == expected


def test_census_uses_the_rule_of_the_grid():
    """Three cells in a row are a blinker in Life but frozen if nothing ever changes."""
    grid = Grid.empty((20, 20), rule="B/S012345678").place("blinker", top=5, left=5)
    assert dict(census(grid)) == {"other still life (3 cells)": 1}

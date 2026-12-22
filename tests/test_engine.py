"""Tests for the vectorised engine: neighbour counting and the toroidal step."""

import warnings

import numpy as np
import pytest

from life import Grid, LIFE, neighbor_counts, step


def brute_force_neighbors(board: np.ndarray) -> np.ndarray:
    """Reference 8-neighbour count with explicit wrap-around indexing."""
    board = board.astype(int)
    rows, cols = board.shape
    counts = np.zeros_like(board)
    for r in range(rows):
        for c in range(cols):
            total = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    total += board[(r + dr) % rows, (c + dc) % cols]
            counts[r, c] = total
    return counts


@pytest.mark.parametrize("seed", range(6))
def test_neighbor_counts_match_brute_force(seed):
    """The vectorised count must equal an explicit per-cell count on random boards."""
    rng = np.random.default_rng(seed)
    board = (rng.random((19, 23)) < 0.45).astype(np.uint8)
    assert np.array_equal(neighbor_counts(board), brute_force_neighbors(board))


def test_neighbor_counts_are_toroidal():
    """A live corner cell must contribute to the diagonally opposite corner."""
    board = np.zeros((10, 12), dtype=np.uint8)
    board[0, 0] = 1
    counts = neighbor_counts(board)
    # The wrap-around neighbours of (0, 0) are the three opposite corners/edges.
    assert counts[-1, -1] == 1
    assert counts[-1, 0] == 1
    assert counts[0, -1] == 1
    assert counts[0, 0] == 0  # a cell never counts itself


def test_step_applies_b3_s23():
    """A lone blinker: the centre survives, the two horizontal cells are born."""
    board = np.zeros((5, 5), dtype=np.uint8)
    board[2, 1:4] = 1  # horizontal blinker
    nxt = step(board, LIFE)
    expected = np.zeros((5, 5), dtype=np.uint8)
    expected[1:4, 2] = 1  # vertical blinker
    assert np.array_equal(nxt, expected)


def test_grid_random_is_reproducible():
    """A fixed seed must yield an identical soup; different seeds differ."""
    a = Grid.random((30, 30), density=0.3, seed=7)
    b = Grid.random((30, 30), density=0.3, seed=7)
    c = Grid.random((30, 30), density=0.3, seed=8)
    assert np.array_equal(a.cells, b.cells)
    assert not np.array_equal(a.cells, c.cells)


def test_evolved_does_not_mutate_original():
    """`evolved` returns a copy and leaves the source grid unchanged."""
    g = Grid.empty((12, 12)).place("glider")
    before = g.cells.copy()
    g.evolved(10)
    assert np.array_equal(g.cells, before)
    assert g.generation == 0


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (2, 2), (2, 5), (3, 4), (40, 9)])
def test_neighbor_counts_match_brute_force_on_small_and_oblong_boards(shape):
    """Wrapping stays exact when a cell can be its own neighbour, or counted twice."""
    rng = np.random.default_rng(0)
    for _ in range(10):
        board = (rng.random(shape) < 0.5).astype(np.uint8)
        assert np.array_equal(neighbor_counts(board), brute_force_neighbors(board))


@pytest.mark.parametrize("value", [2, 255, 0.5, True])
def test_any_nonzero_value_is_one_live_cell(value):
    """A board drawn with values other than 1 evolves like the 0/1 board."""
    board = np.zeros((5, 5), dtype=type(value))
    board[2, 1:4] = value
    assert np.array_equal(step(board), step(board != 0))
    assert step(board).sum() == 3


def test_grid_converts_to_an_array_without_warnings():
    """`np.array(grid)` is an independent copy, on NumPy 1.x and 2.x alike."""
    g = Grid.empty((4, 6)).place("block")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        copied = np.array(g)
        assert np.array_equal(np.asarray(g), g.cells)
        assert np.asarray(g, dtype=float).dtype == float
    copied[:] = 0
    assert g.population == 4

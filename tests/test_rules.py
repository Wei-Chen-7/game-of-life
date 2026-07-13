"""Tests for rulestring parsing/formatting and the generalised rulesets."""

import numpy as np
import pytest

from life import DAY_AND_NIGHT, HIGHLIFE, LIFE, PRESETS, SEEDS, Rule, step, to_board


@pytest.mark.parametrize("rulestring", ["B3/S23", "B36/S23", "B3678/S34678", "B2/S", "B/S8"])
def test_rulestring_roundtrips(rulestring):
    """parse -> format -> parse is a fixed point for canonical rulestrings."""
    rule = Rule.parse(rulestring)
    assert rule.format() == rulestring
    assert Rule.parse(rule.format()) == rule


def test_parsing_is_order_and_case_insensitive():
    """`b3/s23`, `S23/B3` and `B3/S23` all denote Conway's Life."""
    assert Rule.parse("b3/s23") == LIFE
    assert Rule.parse("S23/B3") == LIFE
    assert Rule.parse("B3/S23") == LIFE


def test_preset_rulestrings():
    """The named presets format to their well-known rulestrings."""
    assert LIFE.format() == "B3/S23"
    assert HIGHLIFE.format() == "B36/S23"
    assert DAY_AND_NIGHT.format() == "B3678/S34678"
    assert SEEDS.format() == "B2/S"
    assert PRESETS["highlife"] is HIGHLIFE


def test_invalid_rulestrings_raise():
    """Malformed rulestrings are rejected."""
    for bad in ["", "B3", "3/23", "B9/S2", "B3S23"]:
        with pytest.raises(ValueError):
            Rule.parse(bad)


def test_highlife_birth_on_six_differs_from_life():
    """A dead cell with 6 live neighbours is born under HighLife (B36) but not Life (B3)."""
    board = np.zeros((5, 5), dtype=np.uint8)
    for r, c in [(1, 1), (1, 2), (1, 3), (2, 1), (2, 3), (3, 2)]:
        board[r, c] = 1  # centre (2, 2) is dead with exactly 6 live neighbours
    assert step(board, HIGHLIFE)[2, 2] == 1
    assert step(board, LIFE)[2, 2] == 0


def test_seeds_has_no_survivors():
    """Under Seeds (B2/S) every live cell dies the next generation."""
    board = to_board("block", pad=3)
    nxt = step(board, SEEDS)
    assert not np.any(nxt[board.astype(bool)])
    # A single isolated cell (0 neighbours) simply vanishes.
    single = np.zeros((5, 5), dtype=np.uint8)
    single[2, 2] = 1
    assert step(single, SEEDS).sum() == 0

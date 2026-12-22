"""Tests for RLE import/export against real-world pattern files."""

import numpy as np
import pytest

from life import HIGHLIFE, LIFE, format_rle, pattern_names, parse_rle, to_board

# The Gosper glider gun exactly as distributed on LifeWiki / by Golly, including
# the wrapped body line.  Decoding this is an independent check of the
# hand-entered coordinates in life/patterns.py.
GUN_RLE = """#N Gosper glider gun
#C The first known gun, found by Bill Gosper in 1970.
x = 36, y = 9, rule = B3/S23
24bo$22bobo$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o$2o8bo3bob2o
4bobo$10bo5bo7bo$11bo3bo$12b2o!
"""

GLIDER_RLE = "x = 3, y = 3, rule = B3/S23\nbob$2bo$3o!\n"


def test_parses_real_world_gun_file():
    """Metadata, rule and geometry all come through correctly."""
    pattern = parse_rle(GUN_RLE)
    assert pattern.name == "Gosper glider gun"
    assert pattern.comments == ["The first known gun, found by Bill Gosper in 1970."]
    assert pattern.rule == LIFE
    assert pattern.shape == (9, 36)
    assert pattern.population == 36


def test_gun_rle_matches_the_builtin_pattern():
    """The distributed RLE and our coordinate table describe the same gun."""
    parsed = parse_rle(GUN_RLE).cells
    builtin = to_board("gosper_glider_gun", shape=(9, 36), center=False)
    assert np.array_equal(parsed, builtin)


def test_glider_rle_matches_the_builtin_pattern():
    """The canonical three-line glider RLE decodes to our glider."""
    parsed = parse_rle(GLIDER_RLE).cells
    assert np.array_equal(parsed, to_board("glider", shape=(3, 3), center=False))


@pytest.mark.parametrize("name", pattern_names())
def test_every_named_pattern_round_trips(name):
    """format -> parse returns the original board for every library pattern."""
    board = to_board(name, pad=0)
    assert np.array_equal(parse_rle(format_rle(board, name=name)).cells, board)


def test_rule_survives_the_round_trip():
    """A non-Life rule written into the header comes back out."""
    text = format_rle(to_board("block"), rule=HIGHLIFE, name="block")
    assert "rule = B36/S23" in text
    assert parse_rle(text).rule == HIGHLIFE


def test_blank_rows_are_encoded_and_decoded():
    """Runs of empty rows collapse to `n$` and decode back to the same board."""
    board = np.zeros((5, 3), dtype=np.uint8)
    board[0, 0] = 1
    board[4, 2] = 1
    text = format_rle(board)
    assert "4$" in text  # four row-advances between the two live cells
    assert np.array_equal(parse_rle(text).cells, board)


def test_dot_notation_and_missing_rule_are_accepted():
    """`.` is accepted for a dead cell and the rule defaults to Life."""
    pattern = parse_rle("x = 3, y = 1\n.o.!")
    assert pattern.cells.tolist() == [[0, 1, 0]]
    assert pattern.rule == LIFE


def test_parsed_gun_actually_behaves_like_a_gun():
    """The imported gun grows by 5 cells every 30 generations, as it should."""
    from life import Grid

    pattern = parse_rle(GUN_RLE)
    grid = Grid.empty((100, 100)).place(pattern.coordinates(), top=1, left=1)
    assert grid.population == 36
    pops = grid.population_history(60)
    assert int(pops[30]) - int(pops[0]) == 5
    assert int(pops[60]) - int(pops[30]) == 5


def test_exporting_keeps_the_rule_the_pattern_carries():
    """A HighLife grid or pattern must not be written out as Life."""
    from life import Grid

    text = format_rle(Grid.empty((6, 6), rule=HIGHLIFE).place("block"))
    assert parse_rle(text).rule == HIGHLIFE
    assert parse_rle(format_rle(parse_rle(text))).rule == HIGHLIFE
    # An explicit rule still wins.
    assert parse_rle(format_rle(parse_rle(text), rule=LIFE)).rule == LIFE


def test_wrapping_never_splits_a_count_from_its_tag():
    """Other readers may not accept a line break inside a run such as `12b`."""
    board = np.zeros((1, 3000), dtype=np.uint8)
    board[0, ::13] = 1
    text = format_rle(board)
    body = text.splitlines()[1:]
    assert len(body) > 1
    assert all(len(line) <= 70 and not line[-1].isdigit() for line in body)
    assert np.array_equal(parse_rle(text).cells, board)


def test_two_letter_states_are_one_cell():
    """`pA`..`yO` are single multi-state cells, not two live cells."""
    assert parse_rle("x = 5, y = 1\n.2pAAyO!").cells.tolist() == [[0, 1, 1, 1, 1]]


def test_space_between_count_and_tag_keeps_the_count():
    """`3 o` is three cells, not one."""
    assert parse_rle("3 o$ 2 b o!").cells.tolist() == [[1, 1, 1], [0, 0, 1]]

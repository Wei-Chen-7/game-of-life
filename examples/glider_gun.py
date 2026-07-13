"""Animate the Gosper glider gun on a large toroidal board.

Writes ``figures/glider_gun.gif``: the gun sits in the upper-left and streams
gliders diagonally across the board forever.  Run headless with::

    python examples/glider_gun.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from life import Grid, save_gif  # noqa: E402

FIGURES = pathlib.Path(__file__).resolve().parent.parent / "figures"


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    # A board wide enough to show a long diagonal stream of gliders.
    grid = Grid.empty((50, 80)).place("gosper_glider_gun", top=2, left=2)
    out = FIGURES / "glider_gun.gif"
    save_gif(grid, generations=140, path=out, fps=15,
             title="Gosper glider gun (B3/S23)")
    print(f"wrote {out}  (final population {grid.evolved(140).population})")


if __name__ == "__main__":
    main()

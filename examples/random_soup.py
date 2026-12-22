"""Evolve a seeded random soup and watch its population settle.

Writes ``figures/random_soup.png``: the live-cell count over time (which decays
and then flattens as the field freezes into still lifes and blinkers) beside the
final stabilised board.  Run headless with::

    python examples/random_soup.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import life  # noqa: E402, F401  (imported first so the Agg backend is selected)
import matplotlib.pyplot as plt  # noqa: E402
from life import Grid, board_figure  # noqa: E402

FIGURES = pathlib.Path(__file__).resolve().parent.parent / "figures"

SHAPE = (100, 100)
DENSITY = 0.30
SEED = 2026
GENERATIONS = 300


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    grid = Grid.random(SHAPE, density=DENSITY, seed=SEED)
    populations = grid.population_history(GENERATIONS)  # advances grid in place

    fig, (ax_curve, ax_board) = plt.subplots(1, 2, figsize=(11, 4.6))

    ax_curve.plot(populations, color="#c0392b", lw=1.5)
    ax_curve.set_xlabel("generation")
    ax_curve.set_ylabel("live cells")
    ax_curve.set_title(f"Population of a random soup ({SHAPE[0]}x{SHAPE[1]}, seed {SEED})")
    ax_curve.grid(True, alpha=0.3)
    ax_curve.margins(x=0)

    board_figure(grid, ax=ax_board, title=f"After {GENERATIONS} generations")

    fig.tight_layout()
    out = FIGURES / "random_soup.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(
        f"wrote {out}  (population {populations[0]} -> {populations[-1]}, "
        f"{100 * (1 - populations[-1] / populations[0]):.0f}% decay)"
    )


if __name__ == "__main__":
    main()

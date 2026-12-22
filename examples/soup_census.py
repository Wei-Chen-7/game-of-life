"""Census the objects that random soups leave behind.

Writes ``figures/census.png``: one settled soup beside a tally of what the
objects in a batch of soups actually are.  Run headless with::

    python examples/soup_census.py
"""

import pathlib
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import life  # noqa: E402, F401  (imported first so the Agg backend is selected)
import matplotlib.pyplot as plt  # noqa: E402
from life import Grid, board_figure, census  # noqa: E402

FIGURES = pathlib.Path(__file__).resolve().parent.parent / "figures"

SOUPS = 12
SOUP_SHAPE = (80, 80)
SOUP_DENSITY = 0.35
SHOWCASE_SEED = 2026
MAX_GENERATIONS = 2000
TOP_N = 10


def main() -> None:
    FIGURES.mkdir(exist_ok=True)

    # One soup to look at, run with the same settings as the population example.
    showcase = Grid.random((100, 100), density=0.30, seed=SHOWCASE_SEED)
    showcase_tally = census(showcase, max_generations=MAX_GENERATIONS)
    print(f"showcase soup (seed {SHOWCASE_SEED}) settled at generation "
          f"{showcase.generation}, population {showcase.population}")
    for name, count in showcase_tally.most_common(6):
        print(f"    {name:32s} {count}")

    # A batch of soups for statistics.
    totals: Counter = Counter()
    for seed in range(SOUPS):
        grid = Grid.random(SOUP_SHAPE, density=SOUP_DENSITY, seed=seed)
        totals.update(census(grid, max_generations=MAX_GENERATIONS))
    grand = sum(totals.values())
    named = sum(v for k, v in totals.items()
                if not k.startswith(("other", "unsettled")))
    print(f"\n{grand} objects across {SOUPS} soups; {named} ({100 * named / grand:.0f}%) "
          f"matched a named pattern")

    fig, (ax_board, ax_bars) = plt.subplots(1, 2, figsize=(12, 5))

    board_figure(showcase, ax=ax_board,
                 title=f"One soup, settled at generation {showcase.generation}")

    top = totals.most_common(TOP_N)[::-1]
    labels = [name for name, _ in top]
    counts = [count for _, count in top]
    colors = ["#c0392b" if name.startswith(("other", "unsettled")) else "#2c3e50"
              for name in labels]
    ax_bars.barh(labels, counts, color=colors)
    for y, count in enumerate(counts):
        ax_bars.text(count + grand * 0.005, y, f"{100 * count / grand:.0f}%",
                     va="center", fontsize=9, color="0.35")
    ax_bars.set_xlabel("objects found")
    ax_bars.set_title(f"What {SOUPS} soups left behind ({grand} objects)")
    ax_bars.grid(True, axis="x", alpha=0.3)
    ax_bars.set_axisbelow(True)
    ax_bars.margins(x=0.12)

    fig.tight_layout()
    out = FIGURES / "census.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

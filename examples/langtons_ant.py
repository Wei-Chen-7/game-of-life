"""Watch Langton's ant build its highway out of chaos.

Writes ``figures/langtons_ant.png``: the ant's trail mid-chaos and again after
the highway has emerged.  Run headless with::

    python examples/langtons_ant.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import life  # noqa: E402, F401  (imported first so the Agg backend is selected)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from life import HIGHWAY_PERIOD, LangtonsAnt, board_figure, find_highway  # noqa: E402

FIGURES = pathlib.Path(__file__).resolve().parent.parent / "figures"

SHAPE = (600, 600)
CHAOS_STEPS = 5_000
HIGHWAY_STEPS = 20_000


def cropped(ant: LangtonsAnt, margin: int = 6) -> np.ndarray:
    """Return the ant's board trimmed to the region it has actually visited."""
    live = np.argwhere(ant.cells)
    (r0, c0), (r1, c1) = live.min(axis=0) - margin, live.max(axis=0) + margin
    return ant.cells[max(r0, 0):r1 + 1, max(c0, 0):c1 + 1]


def main() -> None:
    FIGURES.mkdir(exist_ok=True)

    onset, displacement = find_highway(max_steps=HIGHWAY_STEPS, shape=SHAPE)
    print(f"highway begins at step {onset}; the ant then moves {displacement} "
          f"every {HIGHWAY_PERIOD} steps")

    chaos = LangtonsAnt(shape=SHAPE).step(CHAOS_STEPS)
    highway = LangtonsAnt(shape=SHAPE).step(HIGHWAY_STEPS)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11, 5.4))
    board_figure(cropped(chaos), ax=ax_left,
                 title=f"{CHAOS_STEPS:,} steps — still chaotic\n{chaos.population} black cells")
    board_figure(cropped(highway), ax=ax_right,
                 title=f"{HIGHWAY_STEPS:,} steps — highway since step {onset:,}\n"
                       f"{highway.population} black cells")
    fig.suptitle("Langton's ant: two rules, no highway written into them", fontsize=13)
    fig.tight_layout()

    out = FIGURES / "langtons_ant.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

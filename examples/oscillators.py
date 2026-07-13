"""Render a labelled montage of the named patterns.

Writes ``figures/patterns.png``: still lifes, oscillators and spaceships, each
in its own panel.  Run headless with::

    python examples/oscillators.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from life import save_montage, to_board  # noqa: E402

FIGURES = pathlib.Path(__file__).resolve().parent.parent / "figures"

# Ordered so the montage reads still lifes -> oscillators -> spaceships.
NAMES = [
    "block", "beehive", "loaf",
    "blinker", "toad", "beacon",
    "pulsar", "glider", "lwss",
]


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    # Render each pattern into a small padded board so panels are comparable.
    panels = {name: to_board(name, pad=2) for name in NAMES}
    out = FIGURES / "patterns.png"
    save_montage(panels, out, cols=3, suptitle="Named patterns")
    print(f"wrote {out}  ({len(panels)} patterns)")


if __name__ == "__main__":
    main()

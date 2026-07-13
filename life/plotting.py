"""Headless plotting helpers for boards, montages and GIF animations.

The Matplotlib **Agg** backend is selected *before* ``pyplot`` is imported, so
everything here works on a machine with no display (CI, a server, a notebook
kernel).  Nothing in this module opens a window; functions either return a
figure or write a file.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # must precede the pyplot import

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from .grid import Grid  # noqa: E402

__all__ = ["board_figure", "save_board", "save_montage", "save_gif"]

_CMAP = "binary"  # live cells black, dead cells white


def _as_array(board) -> np.ndarray:
    """Return a 2-D array of cells from a :class:`Grid` or array-like."""
    return board.cells if isinstance(board, Grid) else np.asarray(board)


def _style_axes(ax) -> None:
    """Hide ticks and draw a thin frame so cells sit on a clean background."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("0.6")
        spine.set_linewidth(0.5)


def board_figure(board, ax=None, title: str | None = None):
    """Draw a single board and return ``(figure, axes)``.

    If ``ax`` is given the board is drawn into it; otherwise a new figure is
    created.  ``board`` may be a :class:`Grid` or a 2-D array.
    """
    cells = _as_array(board)
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    else:
        fig = ax.figure
    ax.imshow(cells, cmap=_CMAP, vmin=0, vmax=1, interpolation="nearest")
    if title:
        ax.set_title(title, fontsize=11)
    _style_axes(ax)
    return fig, ax


def save_board(board, path, title: str | None = None, dpi: int = 130) -> str:
    """Render a board to ``path`` and return the path."""
    fig, _ = board_figure(board, title=title)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def save_montage(items: dict, path, cols: int = 3, dpi: int = 130, suptitle: str | None = None) -> str:
    """Render a labelled grid of boards to ``path``.

    ``items`` maps a title to a board (:class:`Grid` or array).  Panels are laid
    out in ``cols`` columns.
    """
    titles = list(items)
    n = len(titles)
    cols = min(cols, n)
    rows = -(-n // cols)  # ceiling division
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, title in enumerate(titles):
        ax = axes[i // cols][i % cols]
        ax.axis("on")
        board_figure(items[title], ax=ax, title=title)
    if suptitle:
        fig.suptitle(suptitle, fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def save_gif(grid: Grid, generations: int, path, fps: int = 12, dpi: int = 90,
             title: str | None = None) -> str:
    """Animate ``generations`` steps of ``grid`` and save an animated GIF.

    A copy of ``grid`` is evolved, so the caller's grid is left untouched.  The
    animation is written with Matplotlib's Pillow writer.
    """
    snapshots = list(grid.frames(generations))
    fig, ax = plt.subplots(figsize=(6, 6 * snapshots[0].shape[0] / snapshots[0].shape[1]))
    im = ax.imshow(snapshots[0], cmap=_CMAP, vmin=0, vmax=1, interpolation="nearest")
    _style_axes(ax)
    if title:
        ax.set_title(title, fontsize=11)
    fig.tight_layout()

    def update(frame):
        im.set_data(snapshots[frame])
        return (im,)

    anim = FuncAnimation(fig, update, frames=len(snapshots), blit=True)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return str(path)

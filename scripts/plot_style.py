"""Shared look for every figure in docs/figures, sized for print (an A1 poster).

Import this module before making a figure; it sets matplotlib's defaults once.
Then use ``MODE_COLORS`` for the three square modes and ``save`` to write the file.

    from scripts.plot_style import MODE_COLORS, save
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files only, no window
import matplotlib.pyplot as plt  # noqa: E402

MODES = ("baseline", "episode", "frame")

# One fixed color per square mode, in the same order everywhere.
# These are the first three slots of a colorblind-checked categorical palette:
# every pair stays distinguishable under deuteranopia, protanopia and tritanopia.
MODE_COLORS = {
    "baseline": "#257de0",  # blue
    "episode": "#f47230",   # orange: the distractor that breaks the encoder
    "frame": "#00b894",     # aqua
}
MODE_LABELS = {
    "baseline": "no square",
    "episode": "episode square",
    "frame": "frame square",
}

TEXT = "#191919"        # titles, labels, values
TEXT_MUTED = "#666666"  # axis ticks, captions
GRID = "#e4e4e4"        # recessive gridlines

plt.rcParams.update({
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "axes.labelsize": 13,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": "#b0b0b0",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,   # gridlines behind the bars
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_MUTED,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "xtick.major.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 12,
    "lines.linewidth": 2.0,
    "lines.markersize": 7,
    "text.color": TEXT,
})


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    """Write ``name``.png (300 dpi, for slides and preview) and ``name``.pdf (vector, for print)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext, dpi in (("png", 300), ("pdf", None)):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def label_bars(ax: plt.Axes, bars, fmt: str = "{:.0%}", errors=None) -> None:
    """Print each bar's value just above it (below it for negative values).

    ``errors``: the bars' error-bar half-widths, so labels clear the error caps.
    """
    errors = [0] * len(bars) if errors is None else errors
    for bar, err in zip(bars, errors):
        value = bar.get_height()
        x = bar.get_x() + bar.get_width() / 2
        y = value + err if value >= 0 else 0
        ax.annotate(fmt.format(value), (x, y), xytext=(0, 3 if value >= 0 else -14),
                    textcoords="offset points", ha="center", fontsize=11, color=TEXT)

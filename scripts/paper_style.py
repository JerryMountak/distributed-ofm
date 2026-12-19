"""Shared look of the paper figures (IEEEtran: one column 3.5 in, full width 7.16 in)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLUMN_IN = 3.5
FULL_IN = 7.16
# Categorical slots 1-3 of the validated palette, always in this order; marker and line style
# repeat the identity for greyscale print.
SERIES = (
    {"color": "#257de0", "marker": "o", "linestyle": "-"},
    {"color": "#f47230", "marker": "s", "linestyle": "--"},
    {"color": "#00b894", "marker": "^", "linestyle": ":"},
)
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def use() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })

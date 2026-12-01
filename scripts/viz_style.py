"""Shared chart style for every figure in this project (EDA + evaluation),
so everything exported to reports/figures/ reads as one consistent set for
the presentation. Palette is the dataviz skill's validated default
(colorblind-safe categorical order; do not reorder or add ad-hoc colors).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg", force=True)  # headless: these are file exports, never shown interactively
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Fixed categorical order -- never cycled, never reordered.
CATEGORICAL = [
    "#257de0",  # 1 blue
    "#f47230",  # 2 orange
    "#00b894",  # 3 aqua
    "#f2a600",  # 4 yellow
    "#ee7fac",  # 5 magenta
    "#008a17",  # 6 green
    "#6a4ce2",  # 7 violet
    "#ec4647",  # 8 red
]

# Fixed identity for the binary target -- reused on every chart that shows it.
TARGET_COLORS = {"No": CATEGORICAL[0], "Yes": CATEGORICAL[1]}

# Chrome / ink, light mode (this project only ships light-mode static exports).
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
BASELINE = "#c2c2c2"
SURFACE = "#ffffff"

# Sequential single-hue ramp (blue, light -> dark), for magnitude-only charts.
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "sequential_blue",
    ["#cce3fd", "#84b9f3", "#338ced", "#257de0", "#1757ac", "#0e3d7e"],
)

# Diverging blue <-> red with a neutral gray midpoint, for polarity (correlation).
DIVERGING_BLUE_RED = LinearSegmentedColormap.from_list(
    "diverging_blue_red",
    ["#0e3d7e", "#257de0", "#efefef", "#ec4647", "#8a1f20"],
)

FONT_FAMILY = ["Segoe UI", "DejaVu Sans", "sans-serif"]


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK_PRIMARY,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRIDLINE,
        "grid.linewidth": 0.8,
        "text.color": INK_PRIMARY,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.facecolor": SURFACE,
        "savefig.bbox": "tight",
    })


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)

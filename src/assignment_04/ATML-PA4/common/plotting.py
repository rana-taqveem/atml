"""Shared matplotlib style for report figures (NeurIPS column widths, print-safe colours).

Colours follow the method (entity), never its rank; a fixed categorical order is used.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
NEUTRAL = "#8a8985"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SINGLE_COL = 3.25
TEXT_WIDTH = 5.5


def color_map(names: list[str], neutral: tuple[str, ...] = ("fp16", "full", "dense_ref")) -> dict:
    out, i = {}, 0
    for n in names:
        if n in neutral:
            out[n] = NEUTRAL
        else:
            out[n] = SERIES[i % len(SERIES)]
            i += 1
    return out


def setup():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.4, "legend.frameon": False, "savefig.bbox": "tight",
        "savefig.dpi": 300, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
    })


def save(fig, path_no_ext):
    from .utils import rel

    p = rel(path_no_ext)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p.with_suffix(".pdf"))
    fig.savefig(p.with_suffix(".png"))
    plt.close(fig)

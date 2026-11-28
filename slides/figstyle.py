"""Shared matplotlib style for slide figures, matching the colours in theme.tex.

Usage:
    from figstyle import apply, BLUE, ORANGE, AQUA, MUTED, INK2
    apply()
    fig, ax = plt.subplots(figsize=(6, 3.2))   # half-slide: (6, 3.2); full width: (9.5, 3.2)
    ...
    fig.savefig("figures/<your part>/<name>.pdf")   # PDF keeps text sharp in beamer
"""
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # categorical order: use in this order
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e1"


def apply():
    plt.rcParams.update({
        "font.size": 13, "axes.titlesize": 14, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "lines.linewidth": 2, "lines.markersize": 6, "savefig.bbox": "tight",
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, AQUA]),
    })


def ref_line(ax, y, label, x_text, ha="left"):
    """Dashed horizontal reference (e.g. a baseline score) with a direct label."""
    ax.axhline(y, color=INK2, linestyle="--", linewidth=1)
    ax.text(x_text, y, label, va="bottom", ha=ha, color=INK2, fontsize=10)

"""Figure helpers for the hippocampal drift / PV-interneuron demo.

Schematics are drawn in code (no images copied from the paper), and every
data panel is produced from the simulated datasets.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge

INK = "#222222"
MUTED = "#6b6b6b"
BLOCK_NAMES = ("PRE", "PV-STIM", "POST")
BLOCK_COLORS = ("#b8a26b", "#e4572e", "#4a4a4a")       # light, mid, dark
DIRECTION_COLORS = {"IN": "#a0441c", "OUT": "#1f3d7a"}
GENOTYPE_COLORS = {"WT": "#8a8a8a", "PV::ChR2": "#e4572e"}
LIGHT_BLUE = "#3b8fd9"


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "legend.frameon": False,
        }
    )


def stars(p: float) -> str:
    for threshold, label in ((1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (0.05, "*")):
        if p < threshold:
            return label
    return "n.s."


def _bracket(ax, x0, x1, y, text, height=0.03):
    """Significance bracket between two x positions (y in data units)."""
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    h = height * span
    ax.plot([x0, x0, x1, x1], [y, y + h, y + h, y], color=INK, lw=0.8, clip_on=False)
    ax.text((x0 + x1) / 2, y + h, text, ha="center", va="bottom", fontsize=9)


# --------------------------------------------------------------------------
# Schematics
# --------------------------------------------------------------------------
def draw_linear_track_schematic(ax, rng=None) -> None:
    """Linear track, running directions, light delivery and block design."""
    rng = rng or np.random.default_rng(3)
    ax.set_xlim(-8, 178)
    ax.set_ylim(-16, 46)
    ax.set_aspect("equal")
    ax.axis("off")

    # Track and running directions
    ax.add_patch(FancyBboxPatch((0, 0), 100, 8, boxstyle="round,pad=0,rounding_size=2",
                                fc="#efe9e4", ec=MUTED, lw=0.8))
    ax.add_patch(FancyArrowPatch((8, -5), (92, -5), arrowstyle="-|>", mutation_scale=10,
                                 color=DIRECTION_COLORS["IN"], lw=1.4))
    ax.add_patch(FancyArrowPatch((92, -11), (8, -11), arrowstyle="-|>", mutation_scale=10,
                                 color=DIRECTION_COLORS["OUT"], lw=1.4))
    ax.text(96, -5, "IN", va="center", fontsize=9)
    ax.text(4, -11, "OUT", va="center", ha="right", fontsize=9)
    ax.text(50, 3.6, "linear track", ha="center", va="center", fontsize=8.5, color=MUTED)

    # Animal (a simple marker) with the light delivered above it
    ax.add_patch(plt.Circle((60, 12.5), 3.2, fc="#555555", ec="none"))
    ax.add_patch(plt.Circle((64.2, 12.9), 1.9, fc="#555555", ec="none"))
    ax.plot([60, 60], [16, 27], color=LIGHT_BLUE, lw=2.2, solid_capstyle="round")
    t = np.linspace(22, 98, 160)
    ax.plot(t, 34 + 3.6 * rng.standard_normal(t.size).cumsum() / 6
            + 2.2 * rng.standard_normal(t.size), color=LIGHT_BLUE, lw=0.8)
    ax.text(60, 43, "White-noise blue light to CA1 PV interneurons (PV::ChR2)",
            ha="center", va="bottom", fontsize=9)

    # Block design
    labels = ("no light", "light while running", "no light")
    for k, (name, color, note) in enumerate(zip(BLOCK_NAMES, BLOCK_COLORS, labels)):
        y = 30 - 15 * k
        ax.add_patch(FancyBboxPatch((122, y), 26, 9, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc=color, ec="none"))
        ax.text(135, y + 4.5, name, ha="center", va="center", fontsize=9,
                color="white" if k else INK, fontweight="bold")
        ax.text(151, y + 4.5, note, va="center", fontsize=8.5, color=MUTED)
        if k < 2:
            ax.add_patch(FancyArrowPatch((135, y - 0.5), (135, y - 5.5), arrowstyle="-|>",
                                         mutation_scale=8, color=INK, lw=0.9))
    ax.text(135, -14, "about 10 trials per block", ha="center", fontsize=8.5, color=MUTED)


def draw_alternation_schematic(ax, stim_blocks=(1, 0, 0, 1, 1, 0)) -> None:
    """Figure-8 maze with a stimulation zone, and the block protocol."""
    ax.set_xlim(-34, 34)
    ax.set_ylim(-52, 30)
    ax.set_aspect("equal")
    ax.axis("off")

    r, w = 24, 5
    grey, blue = "#c9c9c9", "#9cc7ee"
    ax.add_patch(Wedge((0, 0), r, 0, 180, width=w, fc=blue, ec="none"))       # choice arms
    ax.add_patch(Wedge((0, 0), r, 180, 252, width=w, fc=grey, ec="none"))     # return arms
    ax.add_patch(Wedge((0, 0), r, 288, 360, width=w, fc=grey, ec="none"))
    ax.add_patch(Wedge((0, 0), r, 252, 288, width=w, fc=blue, ec="none"))     # base of the stem
    ax.add_patch(Rectangle((-w / 2, -r + w / 2), w, 2 * r - w, fc=blue, ec="none"))  # stem

    # Running direction: up the stem, then back along either return arm
    ax.add_patch(FancyArrowPatch((0, -14), (0, 14), arrowstyle="-|>", mutation_scale=9,
                                 color=INK, lw=1.0))
    for sign in (-1, 1):
        a0, a1 = np.deg2rad(196 if sign < 0 else -16), np.deg2rad(244 if sign < 0 else -64)
        rr = r - w / 2
        ax.add_patch(FancyArrowPatch((rr * np.cos(a0), rr * np.sin(a0)),
                                     (rr * np.cos(a1), rr * np.sin(a1)),
                                     connectionstyle=f"arc3,rad={0.22 * sign}",
                                     arrowstyle="-|>", mutation_scale=8, color=INK, lw=0.9))
    ax.text(-r - 2, 20, "L", ha="right", fontsize=9)
    ax.text(r + 2, 20, "R", ha="left", fontsize=9)

    ax.add_patch(Rectangle((-30, -34), 4, 4, fc=blue, ec="none"))
    ax.text(-24, -32, "stimulation zone", va="center", fontsize=8.5)

    # Block protocol
    for k, is_stim in enumerate(stim_blocks):
        ax.add_patch(Rectangle((-30 + 10 * k, -44), 9, 5,
                               fc=LIGHT_BLUE if is_stim else "#e3e3e3", ec="none"))
        ax.text(-25.5 + 10 * k, -41.5, "STIM" if is_stim else "off", ha="center",
                va="center", fontsize=7, color="white" if is_stim else MUTED)
    ax.text(0, -50, "6 trial blocks, 3 chosen at random for light",
            ha="center", fontsize=8.5, color=MUTED)


# --------------------------------------------------------------------------
# Data panels
# --------------------------------------------------------------------------
def plot_example_cell(axes, rate_maps, block, pos_cm, cell, direction=0) -> None:
    """Trial-by-trial rate maps of one cell, one panel per block."""
    ymax = rate_maps[direction, :, cell].max() * 1.08
    for b, ax in enumerate(axes):
        trials = np.flatnonzero(block == b)
        ramp = LinearSegmentedColormap.from_list("ramp", ["#ffffff", BLOCK_COLORS[b]])
        for k, t in enumerate(trials):
            ax.plot(pos_cm, rate_maps[direction, t, cell],
                    color=ramp(0.35 + 0.65 * k / (trials.size - 1)), lw=1.3)
        ax.set_ylim(0, ymax)
        ax.set_xlim(pos_cm[0], pos_cm[-1])
        ax.add_patch(Rectangle((1.01, 0.1), 0.025, 0.8, transform=ax.transAxes,
                               fc=BLOCK_COLORS[b], ec="none", clip_on=False))
        ax.text(1.05, 0.5, BLOCK_NAMES[b], transform=ax.transAxes, va="center", fontsize=9)
    axes[1].set_ylabel("Firing rate (Hz)")
    axes[-1].set_xlabel("Position (cm)")
    axes[0].set_title("One simulated CA1 place cell, trial by trial\n"
                      "(light to dark lines: first to last trial of the block)", loc="left")


def plot_pv_matrix(ax, corr, block, vmin=0.3, vmax=0.9):
    """Trial-by-trial PV correlation for IN then OUT trials, with block strips."""
    n = block.size
    im = ax.imshow(corr, cmap="viridis", vmin=vmin, vmax=vmax, interpolation="nearest",
                   extent=(0.5, 2 * n + 0.5, 2 * n + 0.5, 0.5))
    edges = np.flatnonzero(np.diff(np.tile(block, 2))) + 1.5
    for e in list(edges) + [n + 0.5]:
        ax.axvline(e, color="white", lw=0.7, ls=(0, (4, 3)))
        ax.axhline(e, color="white", lw=0.7, ls=(0, (4, 3)))

    # Strips on the right: which block and direction each row belongs to
    for d, name in enumerate(("IN", "OUT")):
        for b in range(3):
            rows = np.flatnonzero(block == b) + 1 + d * n
            y0, y1 = rows[0] - 0.5, rows[-1] + 0.5
            ax.add_patch(Rectangle((2 * n + 1.2, y0), 1.6, y1 - y0, fc=BLOCK_COLORS[b],
                                   ec="none", clip_on=False))
            ax.text(2 * n + 3.6, (y0 + y1) / 2, BLOCK_NAMES[b], va="center", fontsize=8)
        ax.add_patch(Rectangle((d * n + 0.5, -2.2), n, 1.4, fc=DIRECTION_COLORS[name],
                               ec="none", clip_on=False))
        ax.text(d * n + 0.5 + n / 2, -3.0, name, ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Trial no.")
    ax.set_ylabel("Trial no.")
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    return im


def plot_block_summary(ax, values, p_pre, p_post) -> None:
    """Within-block PV correlation per session: boxes, paired lines, tests."""
    x = np.arange(3)
    for row in values:
        ax.plot(x, row, color="#bdbdbd", lw=0.8, zorder=1)
    box = ax.boxplot(values, positions=x, widths=0.5, patch_artist=True, showfliers=False,
                     medianprops={"color": INK, "lw": 1.2}, whiskerprops={"lw": 0.8},
                     capprops={"lw": 0.8}, zorder=2)
    for patch, color in zip(box["boxes"], BLOCK_COLORS):
        patch.set(facecolor=color, alpha=0.55, edgecolor=color, lw=1.0)
    for k in range(3):
        ax.scatter(np.full(len(values), x[k]), values[:, k], s=16, color=BLOCK_COLORS[k],
                   edgecolor="white", lw=0.6, zorder=3)
    ax.set_xticks(x, BLOCK_NAMES)
    ax.set_ylabel("Within-block PV correlation (z-score)")
    top = values.max()
    ax.set_ylim(values.min() - 0.25, top + 0.6)
    _bracket(ax, 0, 0.97, top + 0.12, stars(p_pre))
    _bracket(ax, 1.03, 2, top + 0.12, stars(p_post))
    ax.set_title("Simulated sessions (one line each)", loc="left")


def plot_performance(ax, diffs, p_each, p_between) -> None:
    """Accuracy difference (stimulated minus non-stimulated) per genotype."""
    rng = np.random.default_rng(0)
    names = list(diffs)
    for k, name in enumerate(names):
        d = np.asarray(diffs[name])
        color = GENOTYPE_COLORS[name]
        box = ax.boxplot(d, positions=[k], widths=0.5, patch_artist=True, showfliers=False,
                         medianprops={"color": INK, "lw": 1.2}, whiskerprops={"lw": 0.8},
                         capprops={"lw": 0.8}, zorder=2)
        box["boxes"][0].set(facecolor=color, alpha=0.45, edgecolor=color, lw=1.0)
        ax.scatter(k + rng.uniform(-0.16, 0.16, d.size), d, s=14, color=color,
                   edgecolor="white", lw=0.5, zorder=3)
    ax.axhline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax.set_xticks(range(len(names)), names)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel("Accuracy difference (%)\nSTIM minus non-STIM trials")
    top = max(np.max(d) for d in diffs.values())
    bottom = min(np.min(d) for d in diffs.values())
    ax.set_ylim(bottom - 5, top + 22)
    for k, name in enumerate(names):
        ax.text(k, top + 3, stars(p_each[name]), ha="center", va="bottom", fontsize=9)
    _bracket(ax, 0, 1, top + 11, stars(p_between))
    ax.set_title("Simulated sessions (one dot each)", loc="left")

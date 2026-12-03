"""Figure helpers for the territory and place-field demo.

Every panel is drawn in code from the simulated datasets, including the
schematic. Nothing is copied from a poster or a manuscript.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle

INK = "#222222"
MUTED = "#6b6b6b"
STATUS_COLORS = {"resident": "#6f5aa8", "floater": "#b9962f"}
WHERE_NAMES = ("inside", "boundary", "outside")
WHERE_FILLS = {"inside": "#17699f", "boundary": "#4d94c4", "outside": "#a9cfe4"}
WHERE_TITLES = {"inside": "#2a6f9e", "boundary": "#d9742a", "outside": "#5d7f99"}
BOUNDARY_LINE = "#d9742a"
REGION_COLORS = {"CA1": "#8a8a8a", "CA2": "#2a9d8f"}
FIELD_GREEN = "#4f6b3a"
ANIMAL_COLORS = ("#ff5a4d", "#4fd3e8", "#ffe14d")          # bright, for the green field
UNVISITED = "#dcdcdc"

RATE_CMAP = LinearSegmentedColormap.from_list(
    "dark_rainbow",
    ["#1a0f3c", "#2a2f9e", "#1f8fe0", "#35c9b5", "#8fe04a", "#f5e626", "#f58b1e", "#d91e1e"],
)
RATE_CMAP.set_bad(UNVISITED)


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
    return "NS"


# --------------------------------------------------------------------------
# Small shared pieces
# --------------------------------------------------------------------------
def _centres(edges):
    return [(e[:-1] + e[1:]) / 2 for e in edges]


def _extent(edges):
    return (edges[0][0], edges[0][-1], edges[1][0], edges[1][-1])


def _tag_simulated(ax, text="simulated data", color=MUTED) -> None:
    """Small tag so a figure is not mistaken for recorded data."""
    ax.text(0, 1.02, text, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=7.5, color=color)


def _scale_bar(ax, length, label, color=INK, corner=(0.95, 0.06)) -> None:
    """Horizontal scale bar in data units, placed by axes fraction."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    x_end = x0 + corner[0] * (x1 - x0)
    y = y0 + corner[1] * (y1 - y0)
    ax.plot([x_end - length, x_end], [y, y], color=color, lw=1.6, solid_capstyle="butt")
    ax.text(x_end - length / 2, y + 0.03 * (y1 - y0), label, ha="center", va="bottom",
            color=color, fontsize=8)


def _sig_line(ax, x0, x1, y, text) -> None:
    ax.plot([x0, x1], [y, y], color=INK, lw=0.8, clip_on=False)
    ax.text((x0 + x1) / 2, y, text, ha="center", va="bottom", fontsize=10)


def _box(ax, values, position, color, width=0.6) -> float:
    """Filled box with a white median line; returns the top of the upper whisker."""
    box = ax.boxplot(values, positions=[position], widths=width, whis=(5, 95),
                     patch_artist=True, showfliers=False, showcaps=False,
                     medianprops={"color": "white", "lw": 1.2},
                     whiskerprops={"color": color, "lw": 1.0})
    box["boxes"][0].set(facecolor=color, edgecolor=color)
    return max(line.get_ydata().max() for line in box["whiskers"])


def draw_enclosure(ax, tracking, zone_size=0.5, labels=False) -> None:
    """Green field, fence and resource zones, seen from above."""
    w, h = tracking["enclosure"]
    ax.add_patch(Rectangle((0, 0), w, h, fc=FIELD_GREEN, ec="#e8e8e8", lw=1.0, zorder=0))
    for x, y in tracking["zones"]:
        ax.add_patch(Rectangle((x - zone_size / 2, y - zone_size / 2), zone_size, zone_size,
                               fc="#f2f2f2", ec="none", zorder=1))
    ax.set(xlim=(-0.3, w + 0.3), ylim=(-0.3, h + 0.3), aspect="equal")
    ax.axis("off")
    if labels:
        ax.text(w / 2, h + 0.5, "outdoor enclosure, top view", ha="center", va="bottom")


# --------------------------------------------------------------------------
# Figure 1: schematic
# --------------------------------------------------------------------------
def draw_setup_schematic(axes, tracking) -> None:
    """Enclosure with tracked mice, and the processed data the demo starts from."""
    ax = axes[0]
    draw_enclosure(ax, tracking, labels=True)
    w, h = tracking["enclosure"]
    for x, y in ((0, 0), (w, 0), (w, h), (0, h)):
        ax.plot(x, y, marker="^", ms=7, color="#f2f2f2", mec=INK, mew=0.6, clip_on=False, zorder=3)
    for a, color in enumerate(ANIMAL_COLORS):
        path = tracking["xy"][a, -1, 300:900]
        ax.plot(path[:, 0], path[:, 1], color=color, lw=0.8, zorder=2)
        ax.plot(*path[-1], "o", ms=5, color=color, mec=INK, mew=0.5, zorder=3)
    x, y = tracking["zones"][5]
    ax.annotate("resource zone", (x, y + 0.3), (x + 1.5, h - 1.6), color="white", fontsize=8.5,
                arrowprops={"arrowstyle": "-", "color": "white", "lw": 0.7})
    ax.annotate("tracking anchor", (w, 0), (w - 7.5, 1.0), color="white", fontsize=8.5,
                arrowprops={"arrowstyle": "-", "color": "white", "lw": 0.7})
    _scale_bar(ax, 5, "5 m", color="white", corner=(0.2, 0.08))

    rng = np.random.default_rng(1)
    panels = (("position\ntime x (x, y)", rng.normal(size=(9, 2)).cumsum(axis=0), "Greys"),
              ("spike counts\ntime x cell", rng.poisson(0.5, (9, 7)), "Greys"),
              ("events\ntime, place, type", rng.random((5, 3)), "Greys"))
    for ax, (title, values, cmap) in zip(axes[1:], panels):
        ax.imshow(values, cmap=cmap, aspect="equal", vmin=values.min() - 1, vmax=values.max() + 1)
        ax.set_xticks(np.arange(-0.5, values.shape[1]), minor=True)
        ax.set_yticks(np.arange(-0.5, values.shape[0]), minor=True)
        ax.grid(which="minor", color="white", lw=1.0)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(title, fontsize=9)


# --------------------------------------------------------------------------
# Figure 2: trajectories
# --------------------------------------------------------------------------
def plot_trajectories(axes, tracking, nights) -> None:
    """One row per status, one column per night; each animal has its own colour."""
    for row, status in enumerate(("resident", "floater")):
        animals = np.flatnonzero(tracking["status"] == status)
        for col, night in enumerate(nights):
            ax = axes[row, col]
            draw_enclosure(ax, tracking)
            for a, color in zip(animals, ANIMAL_COLORS):
                path = tracking["xy"][a, night]
                ax.plot(path[:, 0], path[:, 1], color=color, lw=0.6, alpha=0.9)
            ax.text(0.6, tracking["enclosure"][1] - 0.6, f"Night {night + 1}", color="white",
                    va="top", fontsize=8.5)
            _scale_bar(ax, 5, "5 m", color="white")
        axes[row, 0].set_title(f"{status.capitalize()}s", loc="left", color=STATUS_COLORS[status],
                               fontweight="bold")
    _tag_simulated(axes[1, 0], "simulated trajectories")
    axes[1, 0].texts[-1].set_position((0, -0.12))


# --------------------------------------------------------------------------
# Figure 3: occupancy and territory
# --------------------------------------------------------------------------
def plot_territory_map(ax, tracking, territories, edges, nights) -> None:
    """Late-night paths with each resident's territory outlined."""
    draw_enclosure(ax, tracking)
    xc, yc = _centres(edges)
    for a, status in enumerate(tracking["status"]):
        path = tracking["xy"][a, nights].reshape(-1, 2)
        color = "#d9c8ff" if status == "resident" else "#e9cf7a"
        ax.plot(path[:, 0], path[:, 1], color=color, lw=0.4, alpha=0.7)
        if status == "resident":
            ax.contour(xc, yc, territories[a].astype(float), levels=[0.5], colors="white",
                       linewidths=1.4, linestyles="--")
    _scale_bar(ax, 5, "5 m", color="white")
    ax.set_title("Late nights: resident territories (white outlines), resident paths (lilac) "
                 "and floater paths (gold)", loc="left", fontsize=9.5)


def plot_occupancy(ax, occupancy, territory, edges, window) -> None:
    """Dwell-time map of one animal with its territory outline."""
    shown = np.where(occupancy > 0.5, occupancy, np.nan)
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#f3f3f3")
    im = ax.imshow(shown, origin="lower", extent=_extent(edges), cmap=cmap,
                   norm=LogNorm(1, np.nanmax(shown)), interpolation="nearest")
    ax.contour(*_centres(edges), territory.astype(float), levels=[0.5], colors=BOUNDARY_LINE,
               linewidths=1.4)
    ax.set(xlim=window[:2], ylim=window[2:], aspect="equal", xticks=(), yticks=())
    for side in ax.spines.values():
        side.set_visible(False)
    _scale_bar(ax, 1, "1 m")
    bar = ax.figure.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04)
    bar.set_label("Dwell time (s)")
    bar.outline.set_visible(False)
    ax.set_title("Occupancy of one resident", loc="left")


def plot_area_by_night(ax, area, status) -> None:
    """Area used per night (mean and s.e.m. across animals), residents and floaters."""
    nights = np.arange(1, area.shape[1] + 1)
    for name, color in STATUS_COLORS.items():
        rows = area[status == name]
        mean, sem = rows.mean(axis=0), rows.std(axis=0, ddof=1) / np.sqrt(len(rows))
        ax.errorbar(nights, mean, sem, color=color, marker="o", ms=4, lw=1.2, label=name.capitalize())
    ax.set(yscale="log", xlabel="Night", ylabel="Area used (m$^2$)", xticks=nights)
    ax.legend(loc="center right", handlelength=1.5)
    _tag_simulated(ax, "simulated animals")


def plot_area_by_status(ax, area, status, nights, p) -> None:
    """Late-night area used: one dot per animal and night, line at the median."""
    rng = np.random.default_rng(0)
    top = 0
    for k, (name, color) in enumerate(STATUS_COLORS.items()):
        values = area[status == name][:, nights].ravel()
        ax.scatter(k + rng.uniform(-0.15, 0.15, values.size), values, s=20, color=color,
                   edgecolor="white", lw=0.5)
        ax.plot([k - 0.28, k + 0.28], [np.median(values)] * 2, color=color, lw=1.6)
        top = max(top, values.max())
    ax.set(yscale="log", ylabel="Area used, late nights (m$^2$)", xlim=(-0.7, 1.7))
    ax.set_xticks((0, 1), [name.capitalize() for name in STATUS_COLORS])
    _sig_line(ax, 0, 1, top * 1.4, stars(p))


# --------------------------------------------------------------------------
# Figure 4: events at the boundary
# --------------------------------------------------------------------------
def plot_event_map(ax, tracking, animal, territory, edges, window, nights) -> None:
    """Fights and chases around one resident's territory."""
    path = tracking["xy"][animal, nights].reshape(-1, 2)
    ax.plot(path[:, 0], path[:, 1], color=STATUS_COLORS["resident"], lw=0.3, alpha=0.35)
    ax.contour(*_centres(edges), territory.astype(float), levels=[0.5],
               colors=STATUS_COLORS["resident"], linewidths=1.4, linestyles="--")
    events = tracking["events"]
    for kind, marker, size in (("chase", "o", 22), ("fight", "^", 30)):
        xy = events["xy"][(events["owner"] == animal) & (events["kind"] == kind)]
        ax.scatter(xy[:, 0], xy[:, 1], marker=marker, s=size, color=INK, edgecolor="white",
                   lw=0.5, zorder=3, label=kind.capitalize())
    ax.set(xlim=window[:2], ylim=window[2:], aspect="equal", xticks=(), yticks=())
    for side in ax.spines.values():
        side.set_visible(False)
    _scale_bar(ax, 1, "1 m")
    ax.legend(loc="upper left", fontsize=8.5, handletextpad=0.2, borderpad=0)
    ax.text(0.5, -0.03, "dashed line: territory boundary", transform=ax.transAxes, ha="center",
            va="top", fontsize=8.5, color=STATUS_COLORS["resident"])


def plot_event_distance(ax, distance_cm, kind, bin_cm=10, limit_cm=150) -> None:
    """Share of fights and chases at each signed distance from the boundary."""
    edges = np.arange(-limit_cm, limit_cm + bin_cm, bin_cm)
    centres = (edges[:-1] + edges[1:]) / 2
    kernel = np.exp(-0.5 * (np.arange(-3, 4) / 1.2) ** 2)
    for name, style in (("fight", "-"), ("chase", "--")):
        values = distance_cm[kind == name]
        share = 100 * np.histogram(values, edges)[0] / values.size
        share = np.convolve(share, kernel / kernel.sum(), mode="same")
        ax.plot(centres, share, color=INK, ls=style, lw=1.3,
                label=f"{name.capitalize()} (n = {values.size})")
    ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set(xlabel="Signed distance to territory boundary (cm)",
           ylabel=f"Events (% per {bin_cm} cm)", xlim=(-limit_cm, limit_cm), ylim=(0, None))
    ax.legend(loc="upper right", fontsize=8.5)
    top = ax.get_ylim()[1]
    ax.text(-limit_cm * 0.95, top * 0.5, "inside", color=MUTED, fontsize=8.5)
    ax.text(limit_cm * 0.95, top * 0.5, "outside", color=MUTED, fontsize=8.5, ha="right")
    _tag_simulated(ax, "simulated events")


# --------------------------------------------------------------------------
# Figure 5: LFP and ripples
# --------------------------------------------------------------------------
def plot_lfp_ripples(axes, lfp, filtered, z, events, z_edge, z_peak) -> None:
    """Raw trace, ripple band, envelope and spike raster, with detected ripples shaded."""
    t, fs = lfp["t"], lfp["fs"]
    axes[0].plot(t, lfp["lfp"], color=INK, lw=0.6)
    axes[1].plot(t, filtered, color=INK, lw=0.5)
    axes[2].plot(t, z, color=INK, lw=0.8)
    for level, style in ((z_edge, (0, (2, 2))), (z_peak, (0, (5, 3)))):
        axes[2].axhline(level, color=BOUNDARY_LINE, lw=0.8, ls=style)
    for unit, times in enumerate(lfp["spike_times"]):
        axes[3].plot(times, np.full(times.size, unit + 1), "|", color=INK, ms=2.5, mew=0.6)
    for ax, label in zip(axes, ("LFP", "Ripple band\n(100–250 Hz)", "Envelope\n(z)", "Units")):
        for start, stop in events:
            ax.axvspan(start / fs, stop / fs, color="#f3d9c2", lw=0, zorder=0)
        ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=6)
        ax.set(xlim=(t[0], t[-1]), xticks=())
        ax.spines["bottom"].set_visible(False)
    for ax in (axes[0], axes[1]):
        ax.set_yticks(())
        ax.spines["left"].set_visible(False)
    axes[3].set(yticks=(1, len(lfp["spike_times"])), ylim=(len(lfp["spike_times"]) + 1, 0))
    across = axes[3].get_xaxis_transform()
    axes[3].plot([t[-1] - 0.25, t[-1]], [-0.05, -0.05], color=INK, lw=1.6, transform=across,
                 clip_on=False, solid_capstyle="butt")
    axes[3].text(t[-1] - 0.125, -0.09, "250 ms", transform=across, ha="center", va="top", fontsize=8)
    _tag_simulated(axes[0], "simulated signal; shaded: detected ripples")


# --------------------------------------------------------------------------
# Figure 6: place fields
# --------------------------------------------------------------------------
def plot_rate_map(ax, rate_map, territory, edges, title, color) -> None:
    """Rate map of one cell with the territory outline; unvisited bins are grey."""
    visited = np.flatnonzero(np.isfinite(rate_map).any(axis=0)), np.flatnonzero(
        np.isfinite(rate_map).any(axis=1))
    xc, yc = _centres(edges)
    ax.imshow(rate_map, origin="lower", extent=_extent(edges), cmap=RATE_CMAP, vmin=0,
              interpolation="nearest")
    ax.contour(xc, yc, territory.astype(float), levels=[0.5], colors=BOUNDARY_LINE, linewidths=1.3)
    pad = 0.2
    ax.set(xlim=(xc[visited[0][0]] - pad, xc[visited[0][-1]] + pad),
           ylim=(yc[visited[1][0]] - pad, yc[visited[1][-1]] + pad), aspect="equal",
           xticks=(), yticks=())
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, color=color, fontweight="bold")
    ax.text(1.0, 1.0, f"{np.nanmax(rate_map):.1f} Hz", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=8.5)
    _scale_bar(ax, 0.5, "50 cm", corner=(0.98, 0.02))


# --------------------------------------------------------------------------
# Figure 7: spatial coding metrics
# --------------------------------------------------------------------------
def plot_metric_by_where(ax, values, where, ylabel, p_values=None) -> None:
    """One metric for cells with fields inside, at, or outside the boundary."""
    tops = [_box(ax, values[where == name], k, WHERE_FILLS[name])
            for k, name in enumerate(WHERE_NAMES)]
    ax.set_xticks(range(3), [name.capitalize() for name in WHERE_NAMES], fontsize=8.5)
    ax.set(ylabel=ylabel, xlim=(-0.7, 2.7), ylim=(0, max(tops) * 1.3))
    if p_values is not None:
        _sig_line(ax, 0, 0.95, max(tops) * 1.05, stars(p_values[0]))
        _sig_line(ax, 1.05, 2, max(tops) * 1.15, stars(p_values[1]))


# --------------------------------------------------------------------------
# Figure 8: social responses
# --------------------------------------------------------------------------
def plot_encounter_response(ax, centres, z, region) -> None:
    """Mean z-scored rate around encounter onset, per region (s.e.m. across cells)."""
    for name, color in REGION_COLORS.items():
        rows = z[region == name]
        mean, sem = rows.mean(axis=0), rows.std(axis=0, ddof=1) / np.sqrt(len(rows))
        ax.fill_between(centres, mean - sem, mean + sem, color=color, alpha=0.25, lw=0)
        ax.plot(centres, mean, color=color, lw=1.4, label=name)
    ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set(xlabel="Time from encounter onset (s)", ylabel="Firing rate (z)")
    ax.legend(loc="upper left")
    _tag_simulated(ax, "simulated cells")


def plot_modulation_index(ax, index, region) -> None:
    """Distribution of the social modulation index per region."""
    edges = np.linspace(-1, 1, 21)
    for name, color in REGION_COLORS.items():
        ax.hist(index[region == name], edges, density=True, histtype="stepfilled",
                color=color, alpha=0.35, lw=0)
        ax.hist(index[region == name], edges, density=True, histtype="step", color=color, lw=1.2)
    ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set(xlabel="Social modulation index", ylabel="Density", xlim=(-1, 1))


def plot_fraction_activated(ax, fraction, p) -> None:
    """Fraction of socially activated cells per session, paired by session."""
    names = list(REGION_COLORS)
    for row in np.column_stack([fraction[name] for name in names]):
        ax.plot((0, 1), row, color="#c9c9c9", lw=0.8, zorder=1)
    for k, name in enumerate(names):
        ax.scatter(np.full(len(fraction[name]), k), fraction[name], s=26, color=REGION_COLORS[name],
                   edgecolor="white", lw=0.6, zorder=2)
    top = max(max(v) for v in fraction.values())
    ax.set_xticks((0, 1), names)
    ax.set(ylabel="Fraction socially activated", xlim=(-0.5, 1.5), ylim=(0, top * 1.3))
    _sig_line(ax, 0, 1, top * 1.1, stars(p))

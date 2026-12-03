"""Analysis functions for the territory and place-field demo.

Simple, self-contained versions of standard methods: occupancy maps,
home-range isopleths, signed distance to a boundary, 2D rate maps, spatial
information, a social modulation index and ripple detection. All maps are
arrays of shape (n_y, n_x). Default values are generic choices for the
simulated data.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal


# --------------------------------------------------------------------------
# Maps on a grid
# --------------------------------------------------------------------------
def make_grid(extent, bin_m: float = 0.1):
    """Bin edges for a region. ``extent`` is (x0, x1, y0, y1) in metres."""
    x0, x1, y0, y1 = extent
    nx, ny = int(round((x1 - x0) / bin_m)), int(round((y1 - y0) / bin_m))
    return x0 + bin_m * np.arange(nx + 1), y0 + bin_m * np.arange(ny + 1)


def _bin_index(xy, edges):
    x_edges, y_edges = edges
    ix = np.clip(np.searchsorted(x_edges, xy[:, 0], side="right") - 1, 0, x_edges.size - 2)
    iy = np.clip(np.searchsorted(y_edges, xy[:, 1], side="right") - 1, 0, y_edges.size - 2)
    inside = ((xy[:, 0] >= x_edges[0]) & (xy[:, 0] < x_edges[-1])
              & (xy[:, 1] >= y_edges[0]) & (xy[:, 1] < y_edges[-1]))
    return iy, ix, inside


def occupancy_map(xy, edges, dt: float, sigma_bins: float = 0.0) -> np.ndarray:
    """Time spent in each bin (seconds), optionally smoothed."""
    iy, ix, inside = _bin_index(xy, edges)
    occupancy = np.zeros((edges[1].size - 1, edges[0].size - 1))
    np.add.at(occupancy, (iy[inside], ix[inside]), dt)
    return ndimage.gaussian_filter(occupancy, sigma_bins) if sigma_bins else occupancy


def sample_map(values, xy, edges) -> np.ndarray:
    """Value of a map at each position."""
    iy, ix, _ = _bin_index(np.atleast_2d(xy), edges)
    return values[iy, ix]


def crop_map(values, edges, window):
    """Cut a map and its bin edges down to ``window`` = (x0, x1, y0, y1)."""
    x_edges, y_edges = edges
    bin_m = x_edges[1] - x_edges[0]
    ix = slice(int(round((window[0] - x_edges[0]) / bin_m)), int(round((window[1] - x_edges[0]) / bin_m)))
    iy = slice(int(round((window[2] - y_edges[0]) / bin_m)), int(round((window[3] - y_edges[0]) / bin_m)))
    return values[iy, ix], (x_edges[ix.start:ix.stop + 1], y_edges[iy.start:iy.stop + 1])


# --------------------------------------------------------------------------
# Territory
# --------------------------------------------------------------------------
def isopleth_mask(occupancy, level: float = 0.95) -> np.ndarray:
    """Smallest set of bins that holds ``level`` of the total dwell time."""
    order = np.sort(occupancy.ravel())[::-1]
    cutoff = order[np.searchsorted(np.cumsum(order), level * order.sum())]
    return occupancy >= cutoff


def territory_mask(occupancy, level: float = 0.95) -> np.ndarray:
    """Territory: the connected patch of the isopleth with the most dwell time."""
    labels, n = ndimage.label(isopleth_mask(occupancy, level))
    dwell = ndimage.sum(occupancy, labels, index=np.arange(1, n + 1))
    return ndimage.binary_fill_holes(labels == 1 + np.argmax(dwell))


def mask_area(mask, bin_m: float) -> float:
    """Area of a mask in square metres."""
    return float(mask.sum()) * bin_m ** 2


def signed_distance_map(mask, bin_m: float) -> np.ndarray:
    """Distance to the mask's edge in metres: negative inside, positive outside."""
    outside = ndimage.distance_transform_edt(~mask)
    inside = ndimage.distance_transform_edt(mask)
    return (outside - inside) * bin_m


# --------------------------------------------------------------------------
# Place fields
# --------------------------------------------------------------------------
def rate_maps(counts, xy, edges, dt: float, sigma_bins: float = 1.5, min_occupancy_s: float = 0.3):
    """Firing-rate map of every cell, and the occupancy used to build them.

    Spike counts and occupancy are binned, smoothed with the same Gaussian,
    and divided. Bins with less than ``min_occupancy_s`` of smoothed
    occupancy are NaN.

    counts : (time bin, cell)   ->   maps : (cell, n_y, n_x) in Hz
    """
    iy, ix, inside = _bin_index(xy, edges)
    shape = (edges[1].size - 1, edges[0].size - 1)
    flat = np.ravel_multi_index((iy[inside], ix[inside]), shape)
    occupancy = np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape) * dt
    occupancy_smooth = ndimage.gaussian_filter(occupancy, sigma_bins)
    visited = occupancy_smooth >= min_occupancy_s

    maps = np.full((counts.shape[1],) + shape, np.nan)
    for cell in range(counts.shape[1]):
        spikes = np.bincount(flat, weights=counts[inside, cell],
                             minlength=shape[0] * shape[1]).reshape(shape)
        rate = ndimage.gaussian_filter(spikes, sigma_bins) / np.maximum(occupancy_smooth, 1e-9)
        maps[cell][visited] = rate[visited]
    return maps, np.where(visited, occupancy_smooth, 0.0)


def spatial_information(maps, occupancy) -> np.ndarray:
    """Skaggs spatial information of each cell, in bits per spike."""
    p = occupancy / occupancy.sum()
    rate = np.nan_to_num(maps)
    mean = (p * rate).sum(axis=(1, 2))
    ratio = rate / mean[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(ratio > 0, p * ratio * np.log2(ratio), 0.0)
    return terms.sum(axis=(1, 2))


def selectivity(maps, occupancy) -> np.ndarray:
    """Peak rate divided by the occupancy-weighted mean rate."""
    p = occupancy / occupancy.sum()
    return np.nanmax(maps, axis=(1, 2)) / (p * np.nan_to_num(maps)).sum(axis=(1, 2))


def primary_field(rate_map, fraction: float = 0.5) -> np.ndarray:
    """Mask of the connected field around the peak, above ``fraction`` of the peak."""
    rate = np.nan_to_num(rate_map)
    labels, _ = ndimage.label(rate >= fraction * rate.max())
    return labels == labels[np.unravel_index(rate.argmax(), rate.shape)]


def field_summary(maps, occupancy, distance_map, bin_m: float, band_m: float = 0.3) -> dict:
    """Per-cell metrics, and where each cell's field sits relative to a boundary.

    A cell is "boundary" if its field peak lies within ``band_m`` of the
    boundary, otherwise "inside" or "outside".
    """
    peak_rate = np.nanmax(maps, axis=(1, 2))
    peak_bin = [np.unravel_index(np.nanargmax(m), m.shape) for m in maps]
    distance = np.array([distance_map[b] for b in peak_bin])
    where = np.where(np.abs(distance) <= band_m, "boundary",
                     np.where(distance < 0, "inside", "outside"))
    return {
        "peak_rate": peak_rate,
        "information": spatial_information(maps, occupancy),
        "selectivity": selectivity(maps, occupancy),
        "field_area": np.array([mask_area(primary_field(m), bin_m) for m in maps]),
        "boundary_distance": distance,
        "where": where,
    }


# --------------------------------------------------------------------------
# Social responses
# --------------------------------------------------------------------------
def encounter_masks(t, encounters, baseline_s: float = 30.0):
    """Boolean masks over time bins: during encounters, and just before them."""
    during = ((t[:, None] >= encounters[:, 0]) & (t[:, None] < encounters[:, 1])).any(axis=1)
    before = ((t[:, None] >= encounters[:, 0] - baseline_s)
              & (t[:, None] < encounters[:, 0])).any(axis=1)
    return during, before & ~during


def social_modulation_index(counts, during, before) -> np.ndarray:
    """(encounter rate - baseline rate) / (their sum), per cell, from -1 to 1."""
    r_enc = counts[during].mean(axis=0)
    r_base = counts[before].mean(axis=0)
    return (r_enc - r_base) / np.maximum(r_enc + r_base, 1e-12)


def socially_activated(counts, during, before, n_shuffles: int = 500, alpha: float = 0.05,
                       seed: int = 0):
    """Cells whose index exceeds a null built by shifting encounter times.

    Both masks are rotated in time by the same random amount, which keeps
    the structure of the spike trains and of the encounter schedule.
    """
    rng = np.random.default_rng(seed)
    observed = social_modulation_index(counts, during, before)
    shifts = rng.integers(during.size // 10, 9 * during.size // 10, n_shuffles)
    null = np.array([social_modulation_index(counts, np.roll(during, s), np.roll(before, s))
                     for s in shifts])
    p = (1 + (null >= observed).sum(axis=0)) / (1 + n_shuffles)
    return observed, p < alpha


def peri_event_rate(counts, t, onsets, window_s=(-30.0, 60.0), bin_s: float = 3.0):
    """Mean rate of each cell around event onsets, z-scored to the pre-event bins.

    returns : bin centres (s), z of shape (cell, bin)
    """
    fs = 1.0 / (t[1] - t[0])
    step = int(round(bin_s * fs))
    offsets = np.arange(int(window_s[0] * fs), int(window_s[1] * fs), step)
    rows = []
    for onset in np.searchsorted(t, onsets):
        if onset + offsets[0] < 0 or onset + offsets[-1] + step > t.size:
            continue
        rows.append([counts[onset + o:onset + o + step].mean(axis=0) * fs for o in offsets])
    rate = np.mean(rows, axis=0).T                                    # (cell, bin)
    centres = (offsets + step / 2) / fs
    pre = rate[:, centres < 0]
    return centres, (rate - pre.mean(axis=1, keepdims=True)) / (pre.std(axis=1, keepdims=True) + 1e-9)


# --------------------------------------------------------------------------
# Sharp-wave ripples
# --------------------------------------------------------------------------
def bandpass(x, fs: float, band=(100.0, 250.0), order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter."""
    sos = signal.butter(order, band, btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def detect_ripples(lfp, fs: float, band=(100.0, 250.0), z_edge: float = 1.5, z_peak: float = 4.0,
                   min_ms: float = 20.0, smooth_ms: float = 6.0):
    """Ripple events from one LFP channel.

    The ripple-band envelope is z-scored; an event is a stretch above
    ``z_edge`` that lasts at least ``min_ms`` and reaches ``z_peak``.

    returns : events (n, 2) as start and stop sample, filtered trace, envelope z
    """
    filtered = bandpass(lfp, fs, band)
    envelope = ndimage.gaussian_filter1d(np.abs(signal.hilbert(filtered)), smooth_ms * fs / 1000)
    z = (envelope - np.median(envelope)) / (1.4826 * np.median(np.abs(envelope - np.median(envelope))))
    above = np.diff(np.concatenate([[0], (z > z_edge).astype(int), [0]]))
    events = [(a, b) for a, b in zip(np.flatnonzero(above == 1), np.flatnonzero(above == -1))
              if (b - a) >= min_ms * fs / 1000 and z[a:b].max() >= z_peak]
    return np.array(events).reshape(-1, 2), filtered, z

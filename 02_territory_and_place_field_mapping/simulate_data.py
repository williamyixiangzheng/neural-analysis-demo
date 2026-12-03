"""Simulated data for the territory and place-field demo.

Three kinds of "processed" data are generated, in the shape an analysis would
start from (not raw recordings):

- position tracking of several male mice over several nights,
- one recording session: position plus a spike-count matrix (time x cell),
- a short LFP snippet with a spike raster.

Every number here is an illustrative choice, not an estimate from recordings,
and every effect in the figures is a declared parameter of these functions.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

ENCLOSURE = (30.0, 12.0)                                   # width, height (m)
ZONES = np.array([[x, y] for y in (4.5, 7.5) for x in (9.0, 13.0, 17.0, 21.0)])
RESIDENT_ZONES = (0, 6, 3)                                 # zones that get an owner
FENCE_INSET = 0.5


# --------------------------------------------------------------------------
# Movement model
# --------------------------------------------------------------------------
def _territory_radius(theta, shape):
    """Radius of an irregular territory outline in direction ``theta``."""
    r0, a2, p2, a3, p3 = shape
    return r0 * (1 + a2 * np.cos(2 * theta + p2) + a3 * np.cos(3 * theta + p3))


def _polar_point(home, theta, radius):
    return home + radius * np.array([np.cos(theta), np.sin(theta)])


def _fence_run(rng, position):
    """A run along the fence: the nearest corner, then one to three more."""
    w, h = ENCLOSURE
    m = FENCE_INSET
    corners = np.array([[m, m], [w - m, m], [w - m, h - m], [m, h - m]])
    first = np.argmin(np.linalg.norm(corners - position, axis=1))
    order = (first + rng.choice((-1, 1)) * np.arange(rng.integers(2, 5))) % 4
    return [corners[k] + rng.normal(0, 0.15, 2) for k in order]


def _bend(rng, start, target):
    """Targets for one leg; long legs across the field get a gentle curve."""
    step = target - start
    length = np.linalg.norm(step)
    near_fence = [min(p[0], p[1], ENCLOSURE[0] - p[0], ENCLOSURE[1] - p[1]) < 1.0
                  for p in (start, target)]
    if length < 3.0 or all(near_fence):
        return [target]
    normal = np.array([-step[1], step[0]]) / length
    return [start + f * step + normal * rng.normal(0, 0.07 * length) for f in (1 / 3, 2 / 3)] + [target]


def _resident_leg(rng, position, home, shape, settle, p_inside=0.93, dwell_scale=1.0):
    """Next movement leg of a resident: a list of targets and a dwell time (s).

    ``settle`` goes from 0 (first night) to 1 (settled). A settled resident
    spends a fraction ``p_inside`` of its legs inside its territory and
    otherwise steps just outside it.
    """
    theta = rng.uniform(0, 2 * np.pi)
    edge = _territory_radius(theta, shape)
    if rng.random() < 0.25 + (p_inside - 0.25) * settle:    # stay inside the territory
        if rng.random() < 0.3:
            return [home + rng.normal(0, 0.15, 2)], rng.exponential(45.0 * dwell_scale)
        target = _polar_point(home, theta, edge * np.sqrt(rng.random()))
        return [target], rng.exponential(8.0 * dwell_scale)
    if rng.random() < 0.85 * (1 - settle):                  # long trip (early nights)
        if rng.random() < 0.5:
            return _fence_run(rng, position), rng.exponential(90.0)
        return [rng.uniform((1, 1), (ENCLOSURE[0] - 1, ENCLOSURE[1] - 1))], rng.exponential(90.0)
    target = _polar_point(home, theta, edge + rng.exponential(0.6))
    return [target], rng.exponential(4.0 * dwell_scale)


def _floater_leg(rng, position, base):
    """Next movement leg of a floater: fence runs, short visits, rests at a base."""
    u = rng.random()
    if u < 0.35:
        return _fence_run(rng, position), rng.exponential(120.0)
    if u < 0.50:
        return [ZONES[rng.integers(len(ZONES))] + rng.normal(0, 0.6, 2)], rng.exponential(40.0)
    if u < 0.60:
        return [rng.uniform((1, 1), (ENCLOSURE[0] - 1, ENCLOSURE[1] - 1))], rng.exponential(60.0)
    return [base + rng.normal(0, 0.6, 2)], rng.exponential(240.0)


def _path(rng, next_leg, start, duration_s, fs, speed=(0.25, 0.55), jitter_m=0.10):
    """Piecewise-linear path through successive legs, sampled at ``fs`` Hz."""
    times, points = [0.0], [np.asarray(start, float)]
    while times[-1] < duration_s:
        targets, dwell = next_leg(rng, points[-1])
        for target in targets:
            for point in _bend(rng, points[-1], np.asarray(target, float)):
                step = np.linalg.norm(point - points[-1]) / rng.uniform(*speed)
                times.append(times[-1] + max(step, 1.0 / fs))
                points.append(point)
        times.append(times[-1] + dwell + 1.0 / fs)
        points.append(points[-1])
    t = np.arange(int(duration_s * fs)) / fs
    points = np.array(points)
    xy = np.column_stack([np.interp(t, times, points[:, k]) for k in range(2)])
    noise = gaussian_filter1d(rng.normal(size=xy.shape), sigma=3 * fs, axis=0)
    xy += jitter_m * noise / noise.std()
    return t, np.clip(xy, 0.05, np.array(ENCLOSURE) - 0.05)


# --------------------------------------------------------------------------
# Dataset 1: position tracking across nights
# --------------------------------------------------------------------------
def simulate_tracking(
    n_nights: int = 9,
    n_floaters: int = 3,
    night_hours: float = 2.0,
    fs: float = 1.0,
    settle_nights: float = 1.5,
    event_offset_m: float = -0.12,
    event_spread_m: float = 0.32,
    n_events: tuple[int, int] = (45, 60),
    seed: int = 0,
) -> dict:
    """Tracking of resident and floater males, plus fight and chase locations.

    Residents own one resource zone each and settle into an irregular
    territory around it over the first nights (time constant
    ``settle_nights``). Floaters never settle. Fights and chases are placed
    around each resident's territory edge: their distance to the edge is
    drawn from a normal distribution with mean ``event_offset_m`` (negative
    means just inside) and width ``event_spread_m``.

    Returns a dict with ``xy`` of shape (animal, night, sample, 2) in metres.
    """
    rng = np.random.default_rng(seed)
    homes = [ZONES[z] for z in RESIDENT_ZONES]
    shapes = [(rng.uniform(1.25, 1.5), rng.uniform(0.08, 0.2), rng.uniform(0, 2 * np.pi),
               rng.uniform(0.04, 0.12), rng.uniform(0, 2 * np.pi)) for _ in homes]
    n_animals = len(homes) + n_floaters
    n_samples = int(night_hours * 3600 * fs)
    xy = np.zeros((n_animals, n_nights, n_samples, 2))

    for night in range(n_nights):
        settle = 1 - np.exp(-night / settle_nights)
        for a, (home, shape) in enumerate(zip(homes, shapes)):
            leg = lambda r, p, home=home, shape=shape: _resident_leg(r, p, home, shape, settle)
            start = home if night else rng.uniform((1, 1), np.array(ENCLOSURE) - 1)
            t, xy[a, night] = _path(rng, leg, start, n_samples / fs, fs)
        for a in range(len(homes), n_animals):
            base = _fence_run(rng, rng.uniform((0, 0), ENCLOSURE))[0] + rng.uniform(0, 1.5, 2)
            t, xy[a, night] = _path(rng, lambda r, p, base=base: _floater_leg(r, p, base),
                                    base, n_samples / fs, fs)

    # Fights and chases around each resident's territory edge
    event_xy, event_kind, event_owner = [], [], []
    for a, (home, shape) in enumerate(zip(homes, shapes)):
        for kind, count, widen in (("fight", n_events[0], 1.0), ("chase", n_events[1], 1.25)):
            theta = rng.uniform(0, 2 * np.pi, count)
            offset = rng.normal(event_offset_m, event_spread_m * widen, count)
            radius = _territory_radius(theta, shape) + offset
            event_xy.append(home + radius[:, None] * np.column_stack([np.cos(theta), np.sin(theta)]))
            event_kind += [kind] * count
            event_owner += [a] * count

    status = np.array(["resident"] * len(homes) + ["floater"] * n_floaters)
    return {
        "t": t,
        "xy": xy,
        "fs": fs,
        "status": status,
        "name": [f"{s.capitalize()} {k + 1}" for s in ("resident", "floater")
                 for k in range((status == s).sum())],
        "zones": ZONES,
        "enclosure": ENCLOSURE,
        "events": {"xy": np.vstack(event_xy), "kind": np.array(event_kind),
                   "owner": np.array(event_owner)},
        "_truth": {"homes": homes, "shapes": shapes},
    }


# --------------------------------------------------------------------------
# Dataset 2: one recording session (position + spike-count matrix)
# --------------------------------------------------------------------------
def simulate_recording_session(
    tracking: dict,
    animal: int = 0,
    minutes: float = 60.0,
    fs: float = 10.0,
    p_inside: float = 0.72,
    n_cells: dict | None = None,
    boundary_band_m: float = 0.35,
    boundary_field_scale: float = 0.7,
    boundary_background_scale: float = 0.3,
    social_fraction: dict | None = None,
    social_gain: tuple[float, float] = (1.8, 3.0),
    n_encounters: int = 14,
    encounter_s: tuple[float, float] = (20.0, 40.0),
    seed: int = 0,
) -> dict:
    """One session from a settled resident: position and spike counts.

    The animal spends a fraction ``p_inside`` of its movement legs inside its
    territory, less than on an average night, so the surroundings of the
    territory are sampled well enough to map place fields there.

    Each cell has one Gaussian place field. Two effects are built in:

    - fields centred within ``boundary_band_m`` of the territory edge are
      sharper: their width is multiplied by ``boundary_field_scale`` and
      their background rate by ``boundary_background_scale`` (1.0 for both
      means no effect);
    - during encounters with another male, a fraction ``social_fraction`` of
      the cells in each region fires more, by a gain drawn from ``social_gain``.

    Encounter times are independent of the animal's position here. In real
    data they are not, and the analysis has to control for that.

    Returns ``counts`` of shape (time bin, cell), the matrix the analysis
    starts from.
    """
    n_cells = n_cells or {"CA1": 60, "CA2": 30}
    social_fraction = social_fraction or {"CA1": 0.12, "CA2": 0.40}
    rng = np.random.default_rng(seed)
    home, shape = tracking["_truth"]["homes"][animal], tracking["_truth"]["shapes"][animal]

    leg = lambda r, p: _resident_leg(r, p, home, shape, 1.0, p_inside, dwell_scale=0.3)
    t, xy = _path(rng, leg, home, minutes * 60, fs, jitter_m=0.06)

    # Encounters: non-overlapping epochs with another male nearby
    slots = np.linspace(60, t[-1] - 120, n_encounters + 1)
    starts = slots[:-1] + rng.uniform(0, 0.4, n_encounters) * np.diff(slots)
    encounters = np.column_stack([starts, starts + rng.uniform(*encounter_s, n_encounters)])
    in_encounter = ((t[:, None] >= encounters[:, 0]) & (t[:, None] < encounters[:, 1])).any(axis=1)

    region = np.repeat(list(n_cells), list(n_cells.values()))
    n = region.size
    theta = rng.uniform(0, 2 * np.pi, n)
    edge = _territory_radius(theta, shape)
    radius = edge * 1.55 * np.sqrt(rng.uniform(0.01, 1, n))
    centre = home + radius[:, None] * np.column_stack([np.cos(theta), np.sin(theta)])
    width = rng.uniform(0.24, 0.38, n)
    peak = np.clip(rng.lognormal(np.log(11), 0.45, n), 4, 35)
    base = rng.uniform(0.05, 0.25, n)
    at_edge = np.abs(radius - edge) < boundary_band_m
    width[at_edge] *= boundary_field_scale
    base[at_edge] *= boundary_background_scale

    gain = np.ones(n)
    for name, fraction in social_fraction.items():
        cells = np.flatnonzero(region == name)
        chosen = rng.choice(cells, int(round(fraction * cells.size)), replace=False)
        gain[chosen] = rng.uniform(*social_gain, chosen.size)

    dist2 = ((xy[:, None, :] - centre[None]) ** 2).sum(axis=2)
    rate = base + peak * np.exp(-dist2 / (2 * width ** 2))
    rate *= np.where(in_encounter[:, None], gain, 1.0)
    counts = rng.poisson(rate / fs).astype(np.uint8)

    return {"t": t, "xy": xy, "fs": fs, "counts": counts, "region": region,
            "encounters": encounters, "animal": animal}


# --------------------------------------------------------------------------
# Dataset 3: a short LFP snippet with sharp-wave ripples
# --------------------------------------------------------------------------
def simulate_lfp(
    seconds: float = 4.0,
    fs: float = 1250.0,
    n_ripples: int = 5,
    ripple_hz: float = 150.0,
    n_units: int = 45,
    seed: int = 0,
) -> dict:
    """LFP with 1/f background, a few sharp-wave ripples, and a spike raster."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs

    spectrum = np.fft.rfft(rng.normal(size=n))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    spectrum[1:] /= freqs[1:] ** 0.9
    spectrum[0] = 0
    lfp = np.fft.irfft(spectrum, n)
    lfp = 0.12 * lfp / lfp.std()

    slots = np.linspace(0.3, seconds - 0.3, n_ripples + 1)
    ripple_t = slots[:-1] + rng.uniform(0.25, 0.75, n_ripples) * np.diff(slots)
    drive = np.zeros(n)
    for centre in ripple_t:
        size = rng.uniform(0.6, 1.3)
        envelope = np.exp(-0.5 * ((t - centre) / rng.uniform(0.012, 0.022)) ** 2)
        lfp += 0.045 * size * envelope * np.sin(2 * np.pi * ripple_hz * (t - centre))
        lfp -= 0.28 * size * np.exp(-0.5 * ((t - centre) / 0.035) ** 2)   # sharp wave
        drive += envelope

    participation = rng.uniform(0, 1, n_units) < 0.6
    rate = rng.uniform(0.5, 4.0, n_units)[:, None] + 90.0 * participation[:, None] * drive[None]
    spikes = rng.random((n_units, n)) < rate / fs
    return {"t": t, "fs": fs, "lfp": lfp, "spike_times": [t[row] for row in spikes],
            "_truth": {"ripple_t": ripple_t}}

"""Simulated datasets for the hippocampal drift / PV-interneuron demo.

Everything here is synthetic. No recorded data, animal identifiers or
results from the paper are used. The generative models are deliberately
simple, and the effect of the manipulation is a parameter of the
simulation (``stim_drift_scale``, ``stim_logit_shift``), not an estimate.

Two datasets are produced:

1. Linear track (``simulate_linear_track_session``)
   CA1 place cells whose fields drift slowly from trial to trial. Trials
   come in three blocks: PRE, PV-STIM and POST. During PV-STIM the drift
   step is scaled down, so fields are more stable while their tuning
   (width, peak rate) and the running speed stay the same.

2. Figure-8 alternation (``simulate_alternation_sessions``)
   Correct/error outcomes in short blocks of trials, half of the blocks
   with stimulation. In PV::ChR2 sessions the probability of a correct
   choice is lowered on stimulated trials; in wild-type sessions the
   light has no effect.

Run ``python simulate_data.py`` to write both datasets to ``data/``.
The notebook calls the functions directly, so that step is optional.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

BLOCKS = ("PRE", "PV-STIM", "POST")
DIRECTIONS = ("IN", "OUT")


# --------------------------------------------------------------------------
# 1. Linear track with a PRE / PV-STIM / POST block design
# --------------------------------------------------------------------------
def simulate_linear_track_session(
    rng: np.random.Generator,
    n_cells: int = 120,
    track_cm: float = 100.0,
    n_pos: int = 100,
    trials_per_block: int = 10,
    field_prob: float = 0.7,
    drift_sd_cm: float = 2.5,
    gain_sd: float = 0.15,
    gain_memory: float = 0.8,
    stim_drift_scale: float = 0.35,
    speed_cm_s: float = 25.0,
    speed_sd: float = 3.0,
    smooth_cm: float = 3.0,
) -> dict:
    """Simulate one session of trial-by-trial CA1 rate maps.

    Each cell may have one place field per running direction (fields in the
    two directions are independent, as on a real linear track). From trial
    to trial the field centre takes a random-walk step and the field gain
    follows an AR(1) process: this is the "representational drift". During
    PV-STIM trials both steps are multiplied by ``stim_drift_scale``.

    Spikes are Poisson counts given the rate and the time spent in each
    position bin; rate maps are counts / occupancy, smoothed along position.

    Returns
    -------
    dict with
        rate_maps : (2 directions, n_trials, n_cells, n_pos) array, Hz
        block     : (n_trials,) int array, 0 = PRE, 1 = PV-STIM, 2 = POST
        speed     : (2, n_trials) mean running speed per trial, cm/s
        pos_cm    : (n_pos,) bin centres
    """
    n_trials = 3 * trials_per_block
    block = np.repeat(np.arange(3), trials_per_block)
    step_scale = np.where(block == 1, stim_drift_scale, 1.0)

    edges = np.linspace(0.0, track_cm, n_pos + 1)
    pos_cm = 0.5 * (edges[:-1] + edges[1:])
    bin_cm = track_cm / n_pos

    rate_maps = np.zeros((2, n_trials, n_cells, n_pos))
    speed = np.zeros((2, n_trials))

    for d in range(2):
        # Static tuning parameters of each cell in this direction
        has_field = rng.random(n_cells) < field_prob
        centre0 = rng.uniform(5.0, track_cm - 5.0, n_cells)
        width = rng.uniform(4.0, 9.0, n_cells)                 # Gaussian SD, cm
        peak = np.clip(rng.lognormal(np.log(10.0), 0.4, n_cells), 4.0, 25.0)
        baseline = rng.uniform(0.05, 0.4, n_cells)             # Hz

        centre = centre0.copy()
        log_gain = np.zeros(n_cells)

        for t in range(n_trials):
            # Drift: slow change of where and how strongly each cell fires
            centre = centre + rng.normal(0.0, drift_sd_cm * step_scale[t], n_cells)
            log_gain = gain_memory * log_gain + rng.normal(
                0.0, gain_sd * step_scale[t], n_cells
            )

            tuning = np.exp(-0.5 * ((pos_cm[None, :] - centre[:, None]) / width[:, None]) ** 2)
            rate = baseline[:, None] + (has_field * peak * np.exp(log_gain))[:, None] * tuning

            # Behaviour is identical in every block
            speed[d, t] = max(rng.normal(speed_cm_s, speed_sd), 10.0)
            occupancy_s = bin_cm / speed[d, t]

            counts = rng.poisson(rate * occupancy_s)
            rate_maps[d, t] = gaussian_filter1d(
                counts / occupancy_s, smooth_cm / bin_cm, axis=1, mode="nearest"
            )

    return {"rate_maps": rate_maps, "block": block, "speed": speed, "pos_cm": pos_cm}


def simulate_linear_track_dataset(
    seed: int = 0,
    n_mice: int = 4,
    sessions_per_mouse: int = 2,
    stim_drift_scale_range: tuple[float, float] = (0.35, 0.85),
    **kwargs,
) -> list[dict]:
    """A small dataset: a few simulated mice, a few sessions each.

    The strength of the manipulation differs between sessions:
    ``stim_drift_scale`` is drawn uniformly from ``stim_drift_scale_range``
    (1.0 would mean no effect of stimulation).
    """
    rng = np.random.default_rng(seed)
    sessions = []
    for mouse in range(n_mice):
        for s in range(sessions_per_mouse):
            session = simulate_linear_track_session(
                rng,
                n_cells=int(rng.integers(70, 150)),
                stim_drift_scale=rng.uniform(*stim_drift_scale_range),
                **kwargs,
            )
            session["mouse"] = f"sim-mouse-{mouse + 1}"
            session["session"] = s + 1
            sessions.append(session)
    return sessions


# --------------------------------------------------------------------------
# 2. Figure-8 delayed alternation with stimulation in half of the blocks
# --------------------------------------------------------------------------
def simulate_alternation_sessions(
    seed: int = 1,
    n_mice: int = 5,
    sessions_per_mouse: int = 5,
    n_blocks: int = 6,
    trials_per_block: int = 5,
    base_accuracy: float = 0.85,
    stim_logit_shift: float = -0.8,
    mouse_sd: float = 0.3,
    session_sd: float = 0.2,
) -> list[dict]:
    """Simulate correct/error outcomes for WT and PV::ChR2 sessions.

    Each session has ``n_blocks`` blocks of trials; half of them, chosen at
    random, are stimulation blocks. The log-odds of a correct choice is
    ``logit(base_accuracy)`` plus a mouse offset and a session offset. Only
    in PV::ChR2 sessions, stimulated trials get an extra ``stim_logit_shift``.

    Returns a list of sessions, each a dict with
        genotype : "WT" or "PV::ChR2"
        mouse    : simulated mouse label
        stim     : (n_trials,) bool, stimulated trial
        correct  : (n_trials,) bool, correct choice
    """
    rng = np.random.default_rng(seed)
    base_logit = np.log(base_accuracy / (1.0 - base_accuracy))
    sessions = []
    for genotype in ("WT", "PV::ChR2"):
        for mouse in range(n_mice):
            mouse_offset = rng.normal(0.0, mouse_sd)
            for _ in range(sessions_per_mouse):
                stim_blocks = np.zeros(n_blocks, dtype=bool)
                stim_blocks[rng.choice(n_blocks, n_blocks // 2, replace=False)] = True
                stim = np.repeat(stim_blocks, trials_per_block)

                logit = base_logit + mouse_offset + rng.normal(0.0, session_sd)
                logit = logit + stim_logit_shift * stim * (genotype == "PV::ChR2")
                p_correct = 1.0 / (1.0 + np.exp(-logit))
                correct = rng.random(stim.size) < p_correct

                sessions.append(
                    {
                        "genotype": genotype,
                        "mouse": f"sim-{genotype}-{mouse + 1}",
                        "stim": stim,
                        "correct": correct,
                    }
                )
    return sessions


# --------------------------------------------------------------------------
if __name__ == "__main__":
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)

    track = simulate_linear_track_dataset()
    np.savez_compressed(
        out / "linear_track_example_session.npz",
        rate_maps=track[0]["rate_maps"].astype(np.float32),
        block=track[0]["block"],
        speed=track[0]["speed"],
        pos_cm=track[0]["pos_cm"],
    )

    behaviour = simulate_alternation_sessions()
    np.savez_compressed(
        out / "alternation_sessions.npz",
        genotype=np.array([s["genotype"] for s in behaviour]),
        mouse=np.array([s["mouse"] for s in behaviour]),
        stim=np.stack([s["stim"] for s in behaviour]),
        correct=np.stack([s["correct"] for s in behaviour]),
    )
    print(f"Wrote {len(track)} simulated track sessions (first one saved) and "
          f"{len(behaviour)} simulated behaviour sessions to {out}/")

"""Analysis functions for the hippocampal drift / PV-interneuron demo.

Python re-implementations of the population-vector analyses, written for
the simulated data in ``simulate_data.py``. They follow the logic of the
published MATLAB code (github.com/williamyixiangzheng/drift_project,
Figure7 folder) but share no code or data with it.
"""

from __future__ import annotations

import numpy as np


def select_place_cells(
    rate_maps: np.ndarray, min_peak_hz: float = 3.0, max_sparsity: float = 0.5
) -> np.ndarray:
    """Cells that are spatially tuned in at least one running direction.

    A cell passes if, in either direction, its trial-averaged rate map has a
    peak above ``min_peak_hz`` and the fraction of the track where it fires
    above 25% of that peak is below ``max_sparsity``.

    rate_maps : (n_directions, n_trials, n_cells, n_pos)
    returns   : (n_cells,) bool
    """
    mean_map = rate_maps.mean(axis=1)                       # (dir, cell, pos)
    peak = mean_map.max(axis=2)
    sparsity = (mean_map > 0.25 * peak[..., None]).mean(axis=2)
    return ((peak > min_peak_hz) & (sparsity < max_sparsity)).any(axis=0)


def pv_correlation_matrix(trial_maps: np.ndarray) -> np.ndarray:
    """Population-vector correlation between every pair of trials.

    Each trial is one long vector (all cells x all position bins); the
    entry (i, j) is the Pearson correlation between trials i and j.

    trial_maps : (n_trials, n_cells, n_pos)
    returns    : (n_trials, n_trials)
    """
    flat = trial_maps.reshape(trial_maps.shape[0], -1)
    return np.corrcoef(flat)


def within_block_pv_correlation(
    rate_maps: np.ndarray, block: np.ndarray, zscore: bool = True
) -> np.ndarray:
    """Mean PV correlation between trials of the same block.

    For each running direction, take every pair of trials that belong to the
    same block, optionally z-score those correlations across the session
    (so sessions with different cell counts are comparable), then average
    per block and across directions. Higher values mean a more stable
    population code, i.e. less drift.

    returns : (n_blocks,) one value per block
    """
    n_blocks = block.max() + 1
    i, j = np.triu_indices(block.size, k=1)
    same = block[i] == block[j]
    out = np.zeros((rate_maps.shape[0], n_blocks))
    for d in range(rate_maps.shape[0]):
        corr = pv_correlation_matrix(rate_maps[d])[i[same], j[same]]
        if zscore:
            corr = (corr - corr.mean()) / corr.std()
        for b in range(n_blocks):
            out[d, b] = corr[block[i[same]] == b].mean()
    return out.mean(axis=0)


def performance_difference(session: dict) -> float:
    """Accuracy on stimulated minus non-stimulated trials, in percent."""
    stim, correct = session["stim"], session["correct"]
    return 100.0 * (correct[stim].mean() - correct[~stim].mean())

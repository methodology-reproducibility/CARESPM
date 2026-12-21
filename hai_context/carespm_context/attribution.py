"""Frozen, two-channel CARESPM attribution for post-alert reporting.

This module never trains a model or changes scores/decisions. It has no
TensorFlow dependency. Reconstruction is supplied by a frozen caller.
"""
from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Callable

import numpy as np


def _reference(mean, std, p: int, epsilon: float):
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    if mean.shape != (p,) or std.shape != (p,):
        raise ValueError("Reference mean and standard deviation must have shape (p,).")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std < 0):
        raise ValueError("Invalid attribution reference values.")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite.")
    return mean, np.maximum(std, epsilon)


def channel_scores(x, reconstruction, mean, std, epsilon: float = 1e-8):
    """Return D and R in shape (n, 2, p), before log1p calibration.

    D is the absolute standardized input-window mean departure; R is mean
    squared standardized reconstruction error across the L observations.
    std is already the retained-fitting pooled standard deviation plus the
    detector's stabilizer; it is not inflated for a second time here.
    """
    x = np.asarray(x, dtype=np.float64)
    reconstruction = np.asarray(reconstruction, dtype=np.float64)
    if x.ndim != 3 or reconstruction.shape != x.shape or x.shape[1] < 1:
        raise ValueError("Input and reconstruction must both have shape (n,L,p).")
    if not np.isfinite(x).all() or not np.isfinite(reconstruction).all():
        raise ValueError("Non-finite input or reconstruction.")
    mean, scale = _reference(mean, std, x.shape[2], epsilon)
    departure = np.abs(x.mean(axis=1) - mean) / scale
    reconstruction_error = np.mean(((x - reconstruction) / scale) ** 2, axis=1)
    return np.stack((departure, reconstruction_error), axis=1)


def calibrate_channels(
    windows,
    reconstruct: Callable[[np.ndarray], np.ndarray],
    mean,
    std,
    *,
    batch_size: int = 128,
    epsilon: float = 1e-8,
    iqr_floor: float = 1e-6,
    scratch_dir=None,
):
    """Fit channel medians/IQRs on the detector's historical internal Xcal.

    Only per-window/channel/variable summaries are stored, in a private
    temporary disk array. Quantiles are computed one variable at a time, so
    full reconstruction arrays are never retained. All calibration windows
    are used; this function does not sample, purify, or use labels.
    """
    if len(windows.shape) != 3 or len(windows) < 2:
        raise ValueError("At least two calibration windows are required.")
    if batch_size < 1 or iqr_floor <= 0 or not np.isfinite(iqr_floor):
        raise ValueError("Invalid batch size or IQR floor.")
    n, _, p = windows.shape
    _reference(mean, std, p, epsilon)
    if scratch_dir is not None:
        Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="carespm_attr_", dir=scratch_dir) as tmp:
        mapped = np.lib.format.open_memmap(
            str(Path(tmp) / "log_channels.npy"), mode="w+", dtype=np.float64,
            shape=(n, 2, p),
        )
        try:
            for start in range(0, n, batch_size):
                stop = min(start + batch_size, n)
                x = np.array(windows[start:stop], dtype=np.float32, copy=True)
                rec = reconstruct(x)
                mapped[start:stop] = np.log1p(channel_scores(x, rec, mean, std, epsilon))
            mapped.flush()
            med = np.empty((2, p), dtype=np.float64)
            iqr = np.empty((2, p), dtype=np.float64)
            for channel in range(2):
                for j in range(p):
                    values = np.asarray(mapped[:, channel, j])
                    q25, q50, q75 = np.quantile(values, [.25, .50, .75])
                    med[channel, j] = q50
                    iqr[channel, j] = max(q75 - q25, iqr_floor)
                    del values
        finally:
            mapped._mmap.close()
            del mapped
    return {
        "median": med, "iqr": iqr, "epsilon": float(epsilon),
        "iqr_floor": float(iqr_floor), "n_calibration_windows": int(n),
    }


def compute_evidence(x, reconstruction, mean, std, calibration):
    """Attributions and descriptive statistics; all shape (n,p).

    signed_mean is in pooled reference standard deviations; slope is the
    OLS within-input slope in reference SDs per observation; dispersion_ratio
    is within-input population SD / pooled reference SD. They are descriptive
    evidence, not tests, disturbance labels, or causal effect estimates.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError("x must have shape (n,L,p).")
    mean, scale = _reference(mean, std, x.shape[-1], calibration["epsilon"])
    channels = channel_scores(x, reconstruction, mean, std, calibration["epsilon"])
    median = np.asarray(calibration["median"], dtype=np.float64)
    iqr = np.asarray(calibration["iqr"], dtype=np.float64)
    if median.shape != (2, x.shape[-1]) or iqr.shape != median.shape:
        raise ValueError("Calibration dimension mismatch.")
    if not np.isfinite(median).all() or not np.isfinite(iqr).all() or np.any(iqr <= 0):
        raise ValueError("Invalid channel calibration.")
    excess = np.maximum((np.log1p(channels) - median) / iqr, 0.0)
    contributions = 0.5 * excess[:, 0, :] + 0.5 * excess[:, 1, :]
    attributions = contributions / (contributions.sum(axis=1, keepdims=True) + calibration["epsilon"])
    length = x.shape[1]
    centered_time = np.arange(length, dtype=np.float64) - (length - 1) / 2
    denominator = float(np.dot(centered_time, centered_time))
    slope = (np.einsum("nlp,l->np", x, centered_time) / denominator / scale
             if denominator > 0 else np.zeros((len(x), x.shape[2]), dtype=float))
    return {
        "attributions": attributions,
        "contributions": contributions,
        "departure_excess": excess[:, 0, :],
        "reconstruction_excess": excess[:, 1, :],
        "signed_mean": (x.mean(axis=1) - mean) / scale,
        "slope": slope,
        "dispersion_ratio": x.std(axis=1, ddof=0) / scale,
    }


def select_alert_starts(predictions, *, startup: int = 0, episode_gap: int = 0,
                        max_episodes: int = 40):
    """First index of each final flagged run, then deterministic gap/cap.

    This is explicitly retrospective selection from the unchanged final
    prediction vector. It does not assert that a run-start flag was available
    online before persistence confirmation. Labels are not an argument.
    """
    values = np.asarray(predictions)
    if values.ndim != 1 or not np.isin(values, (0, 1)).all():
        raise ValueError("Predictions must be a one-dimensional binary vector.")
    if startup < 0 or episode_gap < 0 or max_episodes < 0:
        raise ValueError("Invalid episode selection settings.")
    flagged = values.astype(bool).copy()
    flagged[:startup] = False
    starts = np.flatnonzero(flagged & ~np.r_[False, flagged[:-1]])
    selected = []
    for index in starts:
        if not selected or index - selected[-1] > episode_gap:
            selected.append(int(index))
    selected = np.asarray(selected, dtype=np.int64)
    if max_episodes and len(selected) > max_episodes:
        # Coverage is over the full sequence, not only its earliest alarms.
        keep = np.linspace(0, len(selected) - 1, max_episodes, dtype=np.int64)
        selected = selected[keep]
    return selected

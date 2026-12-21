#!/usr/bin/env python
# coding: utf-8
"""
HAI industrial-control benchmark for ReGEN-TAD and competing methods.

The script supports HAI releases distributed as multiple time-contiguous CSV
files. It automatically detects timestamp columns, numeric process variables,
and attack/anomaly label columns. Windows are created within each file only,
so no forecasting window crosses a discontinuity between files.

Protocols
---------
phase2_clean:
    Fit and calibrate on normal HAI training files, then evaluate each labeled
    HAI test file. Temporal detectors and traditional SPC charts are included.

phase1_contaminated:
    Inject labeled attack observations from the test collection into the
    nominal reference sample before fitting temporal detectors. Traditional
    SPC charts are omitted because their conventional Phase-II interpretation
    assumes an in-control Phase-I reference sample.

Expected layouts
----------------
The loader searches recursively, so common extracted layouts work directly:

    HAI_ROOT/train/*.csv
    HAI_ROOT/test/*.csv

or

    HAI_ROOT/**/train*.csv
    HAI_ROOT/**/test*.csv

Explicit --train-dir and --test-dir arguments may also be supplied.

The competing project models are imported from modules in this script's folder
and its ``competitors`` subfolder, matching the supplied TEP benchmark.
Set NIXTLA_API_KEY to enable TimeGPT.
"""

from __future__ import annotations

import argparse
import gc
import os
import random
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import tensorflow as tf
    try:
        gpus = tf.config.list_physical_devices('GPU')
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass
except ImportError:
    tf = None

from sklearn.covariance import LedoitWolf, MinCovDet
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


# -----------------------------------------------------------------------------
# Project imports
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
COMPETITORS_DIR = PROJECT_ROOT / "competitors"
for _path in (PROJECT_ROOT, COMPETITORS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def optional_imports() -> Dict[str, object]:
    """Import project-specific models without making the whole script fragile."""
    registry: Dict[str, object] = {}
    imports = {
        "AlioghliOkay": ("AlioghliOkay2025", "AlioghliOkay2025"),
        "CARESPM": ("CARESPM", "CARESPM"),
        "CARESPM_rank": ("CARESPM", "CARESPM"),
        "CARESPM_threshold": ("CARESPM", "CARESPM"),
        "CARESPM_threshold_quantile": ("CARESPM", "CARESPM"),
        "DAGMM": ("DAGMM", "DAGMM"),
        "DeepAnt": ("DeepANT", "DeepAnt"),
        "GARCH": ("GARCH_Anomaly", "GARCH_Baseline"),
        "IForest": ("IsolationForestDetector", "IsolationForestDetector"),
        "LSTM_NDT": ("LSTM_NDT", "LSTM_NDT"),
        "OLS": ("OLS_ResidualDetector", "OLS_ResidualDetector"),
        "RRR": ("RRR_ResidualDetector", "RRR_ResidualDetector"),
        "ReGENTAD": ("ReGENTAD", "ReGENTAD"),
        "TGAN-AD": ("TGANAD", "TGANAD"),
        "TimeGPT": ("TimeGPTMultivariateDetector", "TimeGPTMultivariateDetector"),
        "TranAD": ("TranAD", "TranAD"),
    }
    import importlib

    for name, (module_name, class_name) in imports.items():
        try:
            module = importlib.import_module(module_name)
            registry[name] = getattr(module, class_name)
        except Exception as exc:
            print(f"[warning] {name} unavailable: {exc}")
    return registry


MODEL_REGISTRY = optional_imports()

try:
    from nixtla import NixtlaClient
except Exception:
    NixtlaClient = None


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------
def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if tf is not None:
        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start


def clear_backend() -> None:
    if tf is not None:
        tf.keras.backend.clear_session()
    gc.collect()


def safe_auroc(y_true: np.ndarray, scores: Optional[np.ndarray]) -> float:
    if scores is None:
        return np.nan
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(scores) != len(y_true) or len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, scores))


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_pred = np.asarray(y_pred).astype(int).reshape(-1)
    neg = y_true == 0
    fpr = float(np.sum((y_pred == 1) & neg) / max(1, np.sum(neg)))
    return {
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "FPR": fpr,
        "AUROC": safe_auroc(y_true, scores),
    }


def quantile_threshold(scores: np.ndarray, alpha: float) -> float:
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    if len(scores) == 0:
        raise ValueError("Cannot calibrate a threshold from empty/nonfinite scores.")
    return float(np.quantile(scores, 1.0 - alpha))




def contaminate_phase1(
    X_clean: np.ndarray,
    X_fault_source: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
    mode: str = "blocks",
    block_length: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inject fault observations into a copy of the clean Phase-I sample."""
    X_clean = np.asarray(X_clean, dtype=np.float32)
    X_fault_source = np.asarray(X_fault_source, dtype=np.float32)
    if not 0.0 <= fraction < 1.0:
        raise ValueError("Phase-I contamination fraction must lie in [0, 1).")

    Xc = X_clean.copy()
    labels = np.zeros(len(Xc), dtype=int)
    n_contam = int(round(fraction * len(Xc)))
    if n_contam == 0:
        return Xc, labels
    if len(X_fault_source) == 0:
        raise ValueError("Fault source is empty.")

    if mode == "random":
        idx = np.sort(rng.choice(len(Xc), size=min(n_contam, len(Xc)), replace=False))
        src = rng.choice(len(X_fault_source), size=len(idx), replace=True)
        Xc[idx] = X_fault_source[src]
        labels[idx] = 1
        return Xc, labels

    if mode != "blocks":
        raise ValueError("contamination mode must be 'blocks' or 'random'.")

    remaining = n_contam
    occupied = np.zeros(len(Xc), dtype=bool)
    attempts = 0
    while remaining > 0 and attempts < 10000:
        attempts += 1
        length = min(block_length, remaining, len(Xc), len(X_fault_source))
        start = int(rng.integers(0, max(1, len(Xc) - length + 1)))
        target = np.arange(start, start + length)
        target = target[~occupied[target]]
        if len(target) == 0:
            continue
        src_start = int(rng.integers(0, max(1, len(X_fault_source) - len(target) + 1)))
        Xc[target] = X_fault_source[src_start:src_start + len(target)]
        labels[target] = 1
        occupied[target] = True
        remaining -= len(target)

    if remaining > 0:
        free = np.where(~occupied)[0]
        chosen = rng.choice(free, size=min(remaining, len(free)), replace=False)
        src = rng.choice(len(X_fault_source), size=len(chosen), replace=True)
        Xc[chosen] = X_fault_source[src]
        labels[chosen] = 1
    return Xc, labels


def split_fit_calibration(X: np.ndarray, calibration_fraction: float) -> Tuple[np.ndarray, np.ndarray]:
    n = len(X)
    n_cal = max(20, int(round(calibration_fraction * n)))
    if n_cal >= n:
        raise ValueError("Calibration fraction leaves no fitting observations.")
    return X[:-n_cal], X[-n_cal:]


def fit_common_scaler(X_fit: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_fit)
    return scaler


def make_windows(
    X: np.ndarray,
    y: Optional[np.ndarray],
    past_len: int,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Create forecasting windows and return the target-end observation indices."""
    X = np.asarray(X, dtype=np.float32)
    if y is not None:
        y = np.asarray(y).astype(int)
    Xp, Yf, yw, end_idx = [], [], [], []
    max_start = len(X) - past_len - horizon + 1
    for i in range(max(0, max_start)):
        Xp.append(X[i:i + past_len])
        Yf.append(X[i + past_len:i + past_len + horizon])
        if y is not None:
            yw.append(int(np.max(y[i + past_len:i + past_len + horizon])))
        end_idx.append(i + past_len + horizon - 1)
    if not Xp:
        raise ValueError(
            f"Sequence length {len(X)} is too short for past_len={past_len}, horizon={horizon}."
        )
    return (
        np.asarray(Xp, dtype=np.float32),
        np.asarray(Yf, dtype=np.float32),
        np.asarray(yw, dtype=int) if y is not None else None,
        np.asarray(end_idx, dtype=int),
    )


# -----------------------------------------------------------------------------
# Traditional SPC methods (Phase II)
# -----------------------------------------------------------------------------
class HotellingT2Chart:
    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.mean_: Optional[np.ndarray] = None
        self.precision_: Optional[np.ndarray] = None
        self.threshold_: Optional[float] = None

    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray) -> "HotellingT2Chart":
        self.mean_ = np.mean(X_fit, axis=0)
        lw = LedoitWolf().fit(X_fit)
        self.precision_ = lw.precision_
        self.threshold_ = quantile_threshold(self.decision_function(X_cal), self.alpha)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        d = np.asarray(X) - self.mean_
        return np.einsum("ij,jk,ik->i", d, self.precision_, d)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) > self.threshold_).astype(int)


class PCASPEChart:
    def __init__(self, alpha: float = 0.01, variance_explained: float = 0.90):
        self.alpha = alpha
        self.variance_explained = variance_explained
        self.pca_: Optional[PCA] = None
        self.threshold_: Optional[float] = None

    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray) -> "PCASPEChart":
        self.pca_ = PCA(n_components=self.variance_explained, svd_solver="full")
        self.pca_.fit(X_fit)
        self.threshold_ = quantile_threshold(self.decision_function(X_cal), self.alpha)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        z = self.pca_.transform(X)
        rec = self.pca_.inverse_transform(z)
        return np.sum((X - rec) ** 2, axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) > self.threshold_).astype(int)


class MEWMAChart:
    def __init__(self, alpha: float = 0.01, lam: float = 0.20):
        self.alpha = alpha
        self.lam = lam
        self.mean_: Optional[np.ndarray] = None
        self.precision_z_: Optional[np.ndarray] = None
        self.threshold_: Optional[float] = None

    def _scores(self, X: np.ndarray, reset: bool = True) -> np.ndarray:
        z = np.zeros(X.shape[1], dtype=float)
        scores = np.empty(len(X), dtype=float)
        for t, row in enumerate(X):
            z = self.lam * (row - self.mean_) + (1.0 - self.lam) * z
            scores[t] = z @ self.precision_z_ @ z
        return scores

    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray) -> "MEWMAChart":
        self.mean_ = np.mean(X_fit, axis=0)
        cov_x = LedoitWolf().fit(X_fit).covariance_
        cov_z = (self.lam / (2.0 - self.lam)) * cov_x
        self.precision_z_ = np.linalg.pinv(cov_z)
        self.threshold_ = quantile_threshold(self._scores(X_cal), self.alpha)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self._scores(np.asarray(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) > self.threshold_).astype(int)


class MCUSUMChart:
    """Directional multivariate CUSUM based on standardized Mahalanobis distance."""

    def __init__(self, alpha: float = 0.01, k: float = 0.5):
        self.alpha = alpha
        self.k = k
        self.mean_: Optional[np.ndarray] = None
        self.whitener_: Optional[np.ndarray] = None
        self.threshold_: Optional[float] = None

    def _scores(self, X: np.ndarray) -> np.ndarray:
        S = np.zeros(X.shape[1], dtype=float)
        out = np.empty(len(X), dtype=float)
        for i, row in enumerate(X):
            u = (row - self.mean_) @ self.whitener_.T
            norm_u = np.linalg.norm(u)
            if norm_u <= self.k:
                S *= 0.0
            else:
                direction = u / max(norm_u, 1e-12)
                S = S + u - self.k * direction
                # reset when the cumulative vector points back toward the origin
                if np.dot(S, u) < 0:
                    S *= 0.0
            out[i] = np.linalg.norm(S)
        return out

    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray) -> "MCUSUMChart":
        self.mean_ = np.mean(X_fit, axis=0)
        cov = LedoitWolf().fit(X_fit).covariance_
        vals, vecs = np.linalg.eigh(cov)
        vals = np.clip(vals, 1e-8, None)
        self.whitener_ = (vecs / np.sqrt(vals)) @ vecs.T
        self.threshold_ = quantile_threshold(self._scores(X_cal), self.alpha)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self._scores(np.asarray(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) > self.threshold_).astype(int)


class RobustHotellingT2Chart:
    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.mean_: Optional[np.ndarray] = None
        self.precision_: Optional[np.ndarray] = None
        self.threshold_: Optional[float] = None

    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray) -> "RobustHotellingT2Chart":
        try:
            mcd = MinCovDet(random_state=0).fit(X_fit)
            self.mean_ = mcd.location_
            self.precision_ = mcd.precision_
        except ValueError:
            self.mean_ = np.mean(X_fit, axis=0)
            cov = LedoitWolf().fit(X_fit).covariance_
            self.precision_ = np.linalg.pinv(cov)
        self.threshold_ = quantile_threshold(self.decision_function(X_cal), self.alpha)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        d = np.asarray(X) - self.mean_
        return np.einsum("ij,jk,ik->i", d, self.precision_, d)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) > self.threshold_).astype(int)


class RobustPCASPEChart:
    def __init__(self, alpha: float = 0.01, variance_explained: float = 0.90):
        self.alpha = alpha
        self.variance_explained = variance_explained
        self.mean_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.threshold_: Optional[float] = None

    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray) -> "RobustPCASPEChart":
        try:
            mcd = MinCovDet(random_state=0).fit(X_fit)
            self.mean_ = mcd.location_
            cov = mcd.covariance_
        except ValueError:
            self.mean_ = np.mean(X_fit, axis=0)
            cov = LedoitWolf().fit(X_fit).covariance_
            
        vals, vecs = np.linalg.eigh(cov)
        idx = np.argsort(vals)[::-1]
        vals = vals[idx]
        vecs = vecs[:, idx]
        total_var = np.sum(np.clip(vals, 0, None))
        if total_var == 0:
            n_components = 1
        else:
            explained = np.cumsum(np.clip(vals, 0, None)) / total_var
            n_components = int(np.argmax(explained >= self.variance_explained)) + 1
            
        self.components_ = vecs[:, :n_components]
        self.threshold_ = quantile_threshold(self.decision_function(X_cal), self.alpha)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X_c = np.asarray(X) - self.mean_
        z = X_c @ self.components_
        rec = z @ self.components_.T
        return np.sum((X_c - rec) ** 2, axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) > self.threshold_).astype(int)


class RobustMEWMAChart(MEWMAChart):
    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray) -> "RobustMEWMAChart":
        try:
            mcd = MinCovDet(random_state=0).fit(X_fit)
            self.mean_ = mcd.location_
            cov_x = mcd.covariance_
        except ValueError:
            self.mean_ = np.mean(X_fit, axis=0)
            cov_x = LedoitWolf().fit(X_fit).covariance_
            
        cov_z = (self.lam / (2.0 - self.lam)) * cov_x
        self.precision_z_ = np.linalg.pinv(cov_z)
        self.threshold_ = quantile_threshold(self._scores(X_cal), self.alpha)
        return self


class RobustMCUSUMChart(MCUSUMChart):
    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray) -> "RobustMCUSUMChart":
        try:
            mcd = MinCovDet(random_state=0).fit(X_fit)
            self.mean_ = mcd.location_
            cov = mcd.covariance_
        except ValueError:
            self.mean_ = np.mean(X_fit, axis=0)
            cov = LedoitWolf().fit(X_fit).covariance_
            
        vals, vecs = np.linalg.eigh(cov)
        vals = np.clip(vals, 1e-8, None)
        self.whitener_ = (vecs / np.sqrt(vals)) @ vecs.T
        self.threshold_ = quantile_threshold(self._scores(X_cal), self.alpha)
        return self


SPC_MODELS = {
    "HotellingT2": HotellingT2Chart,
    "PCA_SPE": PCASPEChart,
    "MEWMA": MEWMAChart,
    "MCUSUM": MCUSUMChart,
    "RobustHotellingT2": RobustHotellingT2Chart,
    "RobustPCA_SPE": RobustPCASPEChart,
    "RobustMEWMA": RobustMEWMAChart,
    "RobustMCUSUM": RobustMCUSUMChart,
}


# -----------------------------------------------------------------------------
# Existing model runners
# -----------------------------------------------------------------------------
def _require_model(name: str):
    if name not in MODEL_REGISTRY:
        raise ImportError(f"{name} is unavailable in the current project environment.")
    return MODEL_REGISTRY[name]


def run_competing_model(
    model_name: str,
    past_len: int,
    horizon: int,
    dim: int,
    Xp_fit: np.ndarray,
    Yf_fit: np.ndarray,
    Xp_cal: np.ndarray,
    Yf_cal: np.ndarray,
    Xp_eval: np.ndarray,
    Yf_eval: np.ndarray,
    alpha: float,
    epochs_scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit one existing detector and return evaluation labels and scores."""

    def ep(default: int) -> int:
        return max(1, int(round(default * epochs_scale)))

    if model_name == "LSTM_NDT":
        cls = _require_model(model_name)
        model = cls(past_len, horizon, dim, alpha=alpha, use_mae=True)
        model.fit(Xp_fit, Yf_fit, epochs=ep(20), batch_size=32, verbose=0)
        return model.predict(Xp_eval, Yf_eval), model.decision_function(Xp_eval, Yf_eval)

    if model_name == "TranAD":
        cls = _require_model(model_name)
        model = cls(past_len, dim)
        X_train_full = np.concatenate([Xp_fit, Yf_fit[:, :1, :]], axis=1)
        model.fit(X_train_full, epochs=ep(80), verbose=0)
        X_cal_full = np.concatenate([Xp_cal, Yf_cal[:, :1, :]], axis=1)
        X_eval_full = np.concatenate([Xp_eval, Yf_eval[:, :1, :]], axis=1)
        cal_scores = np.asarray(model.decision_function(X_cal_full), dtype=float)
        scores = np.asarray(model.decision_function(X_eval_full), dtype=float)
        threshold = quantile_threshold(cal_scores, alpha)
        return (scores > threshold).astype(int), scores

    if model_name == "DAGMM":
        cls = _require_model(model_name)
        model = cls(past_len, dim)
        model.fit(Xp_fit, epochs=ep(30), batch_size=128, verbose=0)
        cal_scores = np.asarray(model.decision_function(Xp_cal), dtype=float)
        scores = np.asarray(model.decision_function(Xp_eval), dtype=float)
        threshold = quantile_threshold(cal_scores, alpha)
        return (scores > threshold).astype(int), scores

    if model_name == "TGAN-AD":
        cls = _require_model(model_name)
        model = cls(past_len, dim)
        model.fit(Xp_fit, epochs=ep(40), batch_size=32, verbose=0)
        cal_scores = np.asarray(model.decision_function(Xp_cal), dtype=float)
        scores = np.asarray(model.decision_function(Xp_eval), dtype=float)
        threshold = quantile_threshold(cal_scores, alpha)
        return (scores > threshold).astype(int), scores

    if model_name == "DeepAnt":
        cls = _require_model(model_name)
        model = cls(past_len, horizon, dim, alpha=alpha)
        model.fit(Xp_fit, Yf_fit, epochs=ep(20), batch_size=32, verbose=0)
        scores = np.asarray(model.decision_function(Xp_eval, Yf_eval), dtype=float)
        try:
            pred = np.asarray(model.predict(Xp_eval, Yf_eval), dtype=int)
        except Exception:
            cal_scores = np.asarray(model.decision_function(Xp_cal, Yf_cal), dtype=float)
            pred = (scores > quantile_threshold(cal_scores, alpha)).astype(int)
        return pred, scores

    if model_name == "AlioghliOkay":
        cls = _require_model(model_name)
        model = cls(past_len, horizon, dim)
        model.fit(Xp_fit, Yf_fit, epochs=ep(40), batch_size=32, verbose=0)
        scores = np.asarray(model.decision_function(Xp_eval, Yf_eval), dtype=float)
        cal_scores = np.asarray(model.decision_function(Xp_cal, Yf_cal), dtype=float)
        return (scores > quantile_threshold(cal_scores, alpha)).astype(int), scores

    if model_name == "IForest":
        cls = _require_model(model_name)
        model = cls(contamination=alpha, n_estimators=200, random_state=42)
        model.fit(Xp_fit, None, verbose=0)
        scores = np.asarray(model.decision_function(Xp_eval), dtype=float)
        cal_scores = np.asarray(model.decision_function(Xp_cal), dtype=float)
        return (scores > quantile_threshold(cal_scores, alpha)).astype(int), scores

    if model_name == "GARCH":
        cls = _require_model(model_name)
        model = cls(alpha=alpha, k_sigma=3.0)
        model.fit(Xp_fit, Yf_fit, verbose=0)
        scores = np.asarray(model.decision_function(Xp_eval, Yf_eval), dtype=float)
        cal_scores = np.asarray(model.decision_function(Xp_cal, Yf_cal), dtype=float)
        return (scores > quantile_threshold(cal_scores, alpha)).astype(int), scores

    if model_name == "OLS":
        cls = _require_model(model_name)
        model = cls()
        model.fit(Xp_fit, Yf_fit)
        scores = np.asarray(model.decision_function(Xp_eval, Yf_eval), dtype=float)
        cal_scores = np.asarray(model.decision_function(Xp_cal, Yf_cal), dtype=float)
        return (scores > quantile_threshold(cal_scores, alpha)).astype(int), scores

    if model_name == "RRR":
        cls = _require_model(model_name)
        model = cls(rank=None, k_mad=3.5)
        model.fit(Xp_fit, Yf_fit)
        scores = np.asarray(model.decision_function(Xp_eval, Yf_eval), dtype=float)
        cal_scores = np.asarray(model.decision_function(Xp_cal, Yf_cal), dtype=float)
        return (scores > quantile_threshold(cal_scores, alpha)).astype(int), scores

    if model_name.startswith("CARESPM"):
        cls = _require_model(model_name)
        if model_name == "CARESPM_rank":
            decision_rule = "rank"
            predict_kwargs = {}
        elif model_name == "CARESPM_threshold_quantile":
            decision_rule = "adaptive_quantile_threshold"
            predict_kwargs = {"min_history": 25, "quantile_buffer": 0.025}
        elif model_name in ("CARESPM_threshold", "CARESPM_adaptive_threshold"):
            decision_rule = "adaptive_threshold"
            predict_kwargs = {"min_history": 5}
        else:
            decision_rule = "rank"
            predict_kwargs = {}

        model = cls(
            past_len=past_len,
            horizon=horizon,
            n_features=dim,
            alpha=alpha,
            decision_rule=decision_rule,
            random_state=42,
        )

        Xp_tr = np.concatenate([Xp_fit, Xp_cal], axis=0)
        Yf_tr = np.concatenate([Yf_fit, Yf_cal], axis=0)
        val_split = float(len(Xp_cal)) / float(max(1, len(Xp_tr)))

        del Xp_fit, Xp_cal, Yf_fit, Yf_cal
        gc.collect()

        model.fit(
            Xp_tr,
            Yf_tr,
            validation_split=val_split,
            epochs=ep(50),
            batch_size=32,
            verbose=0,
        )

        res = model.predict(
            Xp_eval,
            Yf_eval,
            return_scores=True,
            **predict_kwargs,
        )
        if isinstance(res, tuple):
            pred, scores = res[0], res[1]
        else:
            pred = res
            scores = model.decision_function(Xp_eval, Yf_eval)

        return np.asarray(pred, dtype=int), np.asarray(scores, dtype=float)

    if model_name == "ReGENTAD":
        cls = _require_model(model_name)
        model = cls(past_len, horizon, dim)
        model.fit(Xp_fit, Yf_fit, epochs=ep(80), batch_size=64, verbose=0)
        try:
            pred, scores = model.predict(Xp_eval, Yf_eval, return_scores=True)
        except TypeError:
            pred = model.predict(Xp_eval, Yf_eval, sensitivity=0.8, min_duration=10)
            scores = model.decision_function(Xp_eval, Yf_eval)
        return np.asarray(pred, dtype=int), np.asarray(scores, dtype=float)

    if model_name == "TimeGPT":
        cls = _require_model(model_name)
        api_key = os.environ.get("NIXTLA_API_KEY") or os.environ.get("TIMEGPT_API_KEY")
        if NixtlaClient is None or not api_key:
            raise RuntimeError("TimeGPT requested but NIXTLA_API_KEY is not configured.")
        client = NixtlaClient(api_key=api_key)
        model = cls(client, model="timegpt-1", level=int(round(100 * (1 - alpha))))
        X_series = np.vstack([Xp_eval[0], Yf_eval[:, 0, :]])
        stub = np.zeros(len(Xp_eval), dtype=int)
        scores, pred, _ = model.score(X_series, stub, past_len, horizon)
        scores = np.asarray(scores, dtype=float)[-len(Xp_eval):]
        pred = np.asarray(pred, dtype=int)[-len(Xp_eval):]
        if len(scores) < len(Xp_eval):
            pad = len(Xp_eval) - len(scores)
            scores = np.pad(scores, (pad, 0))
            pred = np.pad(pred, (pad, 0))
        return pred, scores

    raise ValueError(f"Unknown model: {model_name}")





# -----------------------------------------------------------------------------
# HAI data discovery and loading
# -----------------------------------------------------------------------------
TIME_PATTERNS = ("time", "timestamp", "datetime", "date")
LABEL_PATTERNS = ("attack", "label", "anomaly", "fault", "target")


@dataclass
class HAISegment:
    path: Path
    X: np.ndarray
    y: np.ndarray


@dataclass
class HAICollection:
    train_segments: List[HAISegment]
    test_segments: List[HAISegment]
    feature_names: List[str]


def _looks_like_time(name: str) -> bool:
    s = name.strip().lower()
    return any(p == s or s.startswith(p + "_") or s.endswith("_" + p) for p in TIME_PATTERNS)


def _looks_like_label(name: str) -> bool:
    s = name.strip().lower()
    return any(p in s for p in LABEL_PATTERNS)


def _label_to_binary(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce").fillna(0).to_numpy(float)
        return (vals != 0).astype(int)
    text = series.astype(str).str.strip().str.lower()
    normal_tokens = {"0", "false", "normal", "benign", "none", "no", "nan", ""}
    return (~text.isin(normal_tokens)).astype(int).to_numpy()


def _read_hai_frame(path: Path) -> Tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(path, low_memory=False)
    if len(df.columns) == 1 and ";" in str(df.columns[0]):
        df = pd.read_csv(path, sep=";", low_memory=False)
    if df.empty:
        raise ValueError(f"Empty CSV: {path}")

    first_col = str(df.columns[0]).lower()
    first_val = str(df.iloc[0, 0]).lower() if len(df) > 0 and len(df.columns) > 0 else ""
    if "version https://git-lfs" in first_col or "git-lfs.github.com" in first_val or "oid sha256" in first_col or "oid sha256" in first_val:
        raise ValueError(
            f"File '{path}' is a Git LFS pointer file (the actual dataset CSV binary content was not downloaded because the source repo exceeded its GitHub LFS bandwidth quota). Please ensure actual CSV data files are downloaded."
        )

    label_cols = [c for c in df.columns if _looks_like_label(str(c))]
    y = np.zeros(len(df), dtype=int)
    
    # Optional: Load separate label file if no inline label found (e.g. HAI 23.05)
    if not label_cols:
        label_candidates = [
            path.name.replace("hai-", "label-"),
            f"label-{path.name}",
            path.name.replace("test", "label-test"),
        ]
        for cand in label_candidates:
            lp = path.parent / cand
            if lp.exists() and lp != path:
                ldf = pd.read_csv(lp, low_memory=False)
                ext_labels = [c for c in ldf.columns if _looks_like_label(str(c))]
                for col in ext_labels:
                    if len(ldf) == len(df):
                        y = np.maximum(y, _label_to_binary(ldf[col]))
                break

    for col in label_cols:
        y = np.maximum(y, _label_to_binary(df[col]))

    feature_cols: List[str] = []
    for col in df.columns:
        name = str(col)
        if col in label_cols or _looks_like_time(name) or name.lower().startswith("unnamed"):
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().mean() >= 0.95:
            feature_cols.append(col)

    if not feature_cols:
        raise ValueError(f"No numeric HAI process columns found in {path}")

    Xdf = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    Xdf = Xdf.replace([np.inf, -np.inf], np.nan).ffill().bfill()
    med = Xdf.median(axis=0, numeric_only=True)
    Xdf = Xdf.fillna(med).fillna(0.0)
    Xdf.columns = [str(c) for c in Xdf.columns]
    return Xdf, y


def _discover_csvs(root: Path, role: str) -> List[Path]:
    if not root.exists():
        return []
    files = sorted(root.rglob("*.csv"))
    # Exclude standalone label files so they aren't parsed as independent datasets
    files = [p for p in files if not p.name.lower().startswith("label")]
    role = role.lower()
    preferred = [
        p for p in files
        if role in p.name.lower() or role in str(p.parent).lower().split(os.sep)
    ]
    return preferred if preferred else files


def load_hai_collection(
    data_root: Path,
    train_dir: Optional[Path],
    test_dir: Optional[Path],
    stride: int = 1,
    max_rows_per_file: Optional[int] = None,
    train_glob: Optional[str] = None,
    test_glob: Optional[str] = None,
) -> HAICollection:
    if train_dir is not None:
        train_files = sorted(train_dir.rglob(train_glob or "*.csv"))
    else:
        train_files = _discover_csvs(data_root, "train")
    if test_dir is not None:
        test_files = sorted(test_dir.rglob(test_glob or "*.csv"))
    else:
        test_files = _discover_csvs(data_root, "test")

    # If recursive role discovery returned the same broad set, classify by names.
    overlap = set(train_files) & set(test_files)
    if overlap:
        all_files = sorted(set(train_files) | set(test_files))
        train_files = [p for p in all_files if "train" in p.name.lower() or "train" in str(p.parent).lower()]
        test_files = [p for p in all_files if "test" in p.name.lower() or "test" in str(p.parent).lower()]

    if not train_files:
        raise FileNotFoundError(f"No HAI training CSV files found under {train_dir or data_root}")
    if not test_files:
        raise FileNotFoundError(f"No HAI test CSV files found under {test_dir or data_root}")

    raw: Dict[Path, Tuple[pd.DataFrame, np.ndarray]] = {}
    for path in train_files + test_files:
        frame, y = _read_hai_frame(path)
        if stride > 1:
            frame = frame.iloc[::stride].reset_index(drop=True)
            y = y[::stride]
        if max_rows_per_file is not None:
            frame = frame.iloc[:max_rows_per_file].reset_index(drop=True)
            y = y[:max_rows_per_file]
        raw[path] = (frame, y)

    common = None
    for frame, _ in raw.values():
        cols = set(frame.columns)
        common = cols if common is None else common & cols
    common = [c for c in raw[train_files[0]][0].columns if c in (common or set())]
    if not common:
        raise ValueError("No common numeric feature columns across HAI train/test files.")

    # Drop constants using all nominal training observations only.
    nominal_frames = []
    for p in train_files:
        frame, y = raw[p]
        normal = frame.loc[y == 0, common]
        nominal_frames.append(normal if len(normal) else frame[common])
    nominal_all = pd.concat(nominal_frames, axis=0, ignore_index=True)
    variable = [c for c in common if float(nominal_all[c].std(ddof=0)) > 1e-10]
    if not variable:
        raise ValueError("All common HAI process columns are constant.")

    def make(path: Path, force_normal: bool) -> HAISegment:
        frame, y = raw[path]
        X = frame[variable].to_numpy(np.float32)
        if force_normal:
            keep = y == 0
            X = X[keep]
            y = np.zeros(len(X), dtype=int)
        return HAISegment(path=path, X=X, y=y.astype(int))

    train_segments = [make(p, force_normal=True) for p in train_files]
    train_segments = [s for s in train_segments if len(s.X) > 0]
    test_segments = [make(p, force_normal=False) for p in test_files]
    test_segments = [s for s in test_segments if len(s.X) > 0 and len(np.unique(s.y)) >= 2]
    if not test_segments:
        raise ValueError("No labeled HAI test files with both normal and attack observations were found.")

    print(f"[HAI] train files={len(train_segments)} test files={len(test_segments)} features={len(variable)}")
    return HAICollection(train_segments, test_segments, variable)


def split_segments_fit_calibration(
    segments: Sequence[np.ndarray], calibration_fraction: float
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    fit, cal = [], []
    for X in segments:
        if len(X) < 40:
            continue
        n_cal = max(20, int(round(calibration_fraction * len(X))))
        n_cal = min(n_cal, len(X) - 20)
        fit.append(X[:-n_cal])
        cal.append(X[-n_cal:])
    if not fit or not cal:
        raise ValueError("Insufficient HAI training rows for fit/calibration splitting.")
    return fit, cal


def make_windows_segments(
    segments: Sequence[np.ndarray],
    labels: Optional[Sequence[np.ndarray]],
    past_len: int,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], List[np.ndarray]]:
    xp, yf, yw, end_indices = [], [], [], []
    for i, X in enumerate(segments):
        y = None if labels is None else labels[i]
        a, b, c, idx = make_windows(X, y, past_len, horizon)
        xp.append(a); yf.append(b); end_indices.append(idx)
        if c is not None:
            yw.append(c)
    return (
        np.concatenate(xp, axis=0),
        np.concatenate(yf, axis=0),
        np.concatenate(yw, axis=0) if yw else None,
        end_indices,
    )


def contaminate_reference_segments(
    clean_segments: Sequence[np.ndarray],
    attack_pool: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
    mode: str,
    block_length: int,
) -> Tuple[List[np.ndarray], float]:
    contaminated, observed = [], []
    for X in clean_segments:
        Xc, lab = contaminate_phase1(X, attack_pool, fraction, rng, mode, block_length)
        contaminated.append(Xc)
        observed.append(lab)
    return contaminated, float(np.mean(np.concatenate(observed)))


def event_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, int)
    y_pred = np.asarray(y_pred, int)
    starts = np.where((y_true == 1) & (np.r_[0, y_true[:-1]] == 0))[0]
    ends = np.where((y_true == 1) & (np.r_[y_true[1:], 0] == 0))[0]
    detected = 0
    delays = []
    for s, e in zip(starts, ends):
        hits = np.where(y_pred[s:e+1] == 1)[0]
        if len(hits):
            detected += 1
            delays.append(int(hits[0]))
    return {
        "EventRecall": float(detected / max(1, len(starts))),
        "MeanDetectionDelay": float(np.mean(delays)) if delays else np.nan,
        "NEvents": int(len(starts)),
    }


# -----------------------------------------------------------------------------
# HAI evaluation
# -----------------------------------------------------------------------------
def evaluate_hai_test_file(
    collection: HAICollection,
    test_segment: HAISegment,
    seed: int,
    protocol: str,
    include: Sequence[str],
    past_len: int,
    horizon: int,
    alpha: float,
    calibration_fraction: float,
    phase1_contamination: float,
    contamination_mode: str,
    contamination_block_length: int,
    epochs_scale: float,
) -> Iterable[Dict[str, object]]:
    set_global_seed(seed)
    rng = np.random.default_rng(seed + 3919)
    clean_segments = [s.X.copy() for s in collection.train_segments]

    if protocol == "phase2_clean":
        ref_segments = clean_segments
        observed_contam = 0.0
    elif protocol == "phase1_contaminated":
        attack_rows = [s.X[s.y == 1] for s in collection.test_segments if np.any(s.y == 1)]
        attack_pool = np.concatenate(attack_rows, axis=0)
        ref_segments, observed_contam = contaminate_reference_segments(
            clean_segments, attack_pool, phase1_contamination, rng,
            contamination_mode, contamination_block_length,
        )
    else:
        raise ValueError(protocol)

    fit_raw, cal_raw = split_segments_fit_calibration(ref_segments, calibration_fraction)
    scaler = fit_common_scaler(np.concatenate(fit_raw, axis=0))
    fit = [scaler.transform(x).astype(np.float32) for x in fit_raw]
    cal = [scaler.transform(x).astype(np.float32) for x in cal_raw]
    X_eval = scaler.transform(test_segment.X).astype(np.float32)
    y_eval_obs = test_segment.y.astype(int)

    Xp_fit, Yf_fit, _, _ = make_windows_segments(fit, None, past_len, horizon)
    Xp_cal, Yf_cal, _, _ = make_windows_segments(cal, None, past_len, horizon)
    Xp_eval, Yf_eval, y_eval_w, eval_idx_list = make_windows_segments(
        [X_eval], [y_eval_obs], past_len, horizon
    )
    eval_end_idx = eval_idx_list[0]
    dim = X_eval.shape[1]

    print(
        f"HAI {test_segment.path.name} | seed={seed} | {protocol} | "
        f"fit_windows={len(Xp_fit)} cal_windows={len(Xp_cal)} "
        f"eval_windows={len(Xp_eval)} p={dim}",
        flush=True,
    )

    for model_name in include:
        if model_name in SPC_MODELS:
            if protocol != "phase2_clean" and not model_name.startswith("Robust"):
                continue
            clear_backend()
            try:
                with Timer() as timer:
                    chart = SPC_MODELS[model_name](alpha=alpha)
                    chart.fit(np.concatenate(fit, axis=0), np.concatenate(cal, axis=0))
                    scores_obs = chart.decision_function(X_eval)
                    pred_obs = chart.predict(X_eval)
                    scores = scores_obs[eval_end_idx]
                    pred = pred_obs[eval_end_idx]
                row = {
                    **compute_metrics(y_eval_w, pred, scores),
                    **event_metrics(y_eval_w, pred),
                    "Model": model_name,
                    "ModelFamily": "TraditionalSPC",
                    "Protocol": protocol,
                    "TestFile": test_segment.path.name,
                    "TestPath": str(test_segment.path),
                    "Seed": seed,
                    "Runtime": timer.elapsed,
                    "PastLen": past_len,
                    "Horizon": horizon,
                    "Alpha": alpha,
                    "Phase1Contamination": 0.0,
                    "ObservedPhase1Contamination": 0.0,
                    "NFeatures": dim,
                    "NFitRows": int(sum(map(len, fit_raw))),
                    "NCalibrationRows": int(sum(map(len, cal_raw))),
                    "NEvalWindows": len(y_eval_w),
                    "AttackRate": float(np.mean(y_eval_w)),
                }
                yield row
            except Exception as exc:
                print(f"[failed] {model_name} {test_segment.path.name}: {exc}")
            continue

        clear_backend()
        try:
            with Timer() as timer:
                pred, scores = run_competing_model(
                    model_name, past_len, horizon, dim,
                    Xp_fit, Yf_fit, Xp_cal, Yf_cal, Xp_eval, Yf_eval,
                    alpha, epochs_scale,
                )
            row = {
                **compute_metrics(y_eval_w, pred, scores),
                **event_metrics(y_eval_w, pred),
                "Model": model_name,
                "ModelFamily": "TemporalDetector",
                "Protocol": protocol,
                "TestFile": test_segment.path.name,
                "TestPath": str(test_segment.path),
                "Seed": seed,
                "Runtime": timer.elapsed,
                "PastLen": past_len,
                "Horizon": horizon,
                "Alpha": alpha,
                "Phase1Contamination": phase1_contamination if protocol == "phase1_contaminated" else 0.0,
                "ObservedPhase1Contamination": observed_contam,
                "NFeatures": dim,
                "NFitRows": int(sum(map(len, fit_raw))),
                "NCalibrationRows": int(sum(map(len, cal_raw))),
                "NEvalWindows": len(y_eval_w),
                "AttackRate": float(np.mean(y_eval_w)),
            }
            yield row
        except Exception as exc:
            print(f"[failed] {model_name} {test_segment.path.name}: {exc}")


# -----------------------------------------------------------------------------
# Checkpointed execution
# -----------------------------------------------------------------------------
def completed_keys(path: Path) -> set:
    if not path.exists():
        return set()
    try:
        df = pd.read_csv(path)
        return set(zip(df["Protocol"], df["TestFile"], df["Seed"], df["Model"]))
    except Exception:
        return set()


def append_row(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def summarize_results(results_path: Path, summary_path: Path) -> None:
    if not results_path.exists():
        return
    df = pd.read_csv(results_path)
    metrics = [
        "F1", "Precision", "Recall", "FPR", "AUROC", "EventRecall",
        "MeanDetectionDelay", "Runtime",
    ]
    summary = (
        df.groupby(["Protocol", "Model", "ModelFamily"], dropna=False)[metrics]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.columns = [
        "_".join(str(x) for x in col if str(x) != "").rstrip("_")
        if isinstance(col, tuple) else str(col)
        for col in summary.columns
    ]
    summary.to_csv(summary_path, index=False)


def run_benchmark(args: argparse.Namespace) -> None:
    root = Path(args.data_root)
    collection = load_hai_collection(
        data_root=root,
        train_dir=Path(args.train_dir) if args.train_dir else None,
        test_dir=Path(args.test_dir) if args.test_dir else None,
        stride=args.stride,
        max_rows_per_file=args.max_rows_per_file,
        train_glob=args.train_glob,
        test_glob=args.test_glob,
    )
    protocols = ["phase2_clean", "phase1_contaminated"] if args.protocol == "both" else [args.protocol]
    out = Path(args.out_dir)
    results_path = out / "hai_all_replicates_checkpoint.csv"
    summary_path = out / "hai_summary.csv"
    done = completed_keys(results_path)

    selected_tests = collection.test_segments
    if args.test_files:
        wanted = set(args.test_files)
        selected_tests = [s for s in selected_tests if s.path.name in wanted or str(s.path) in wanted]
        if not selected_tests:
            raise ValueError("--test-files did not match any discovered HAI test CSVs.")

    for protocol in protocols:
        for segment in selected_tests:
            for seed in range(args.reps):
                pending = [
                    m for m in args.include
                    if (protocol, segment.path.name, seed, m) not in done
                    and not (protocol == "phase1_contaminated" and m in SPC_MODELS and not m.startswith("Robust"))
                ]
                if not pending:
                    print(f"[skip] {protocol} {segment.path.name} seed={seed}")
                    continue
                for row in evaluate_hai_test_file(
                    collection, segment, seed, protocol, pending,
                    args.past_len, args.horizon, args.alpha,
                    args.calibration_fraction, args.phase1_contamination,
                    args.contamination_mode, args.contamination_block_length,
                    args.epochs_scale,
                ):
                    append_row(results_path, row)
                    done.add((row["Protocol"], row["TestFile"], row["Seed"], row["Model"]))
                    summarize_results(results_path, summary_path)
                    print(
                        f"[saved] {row['Protocol']} {row['TestFile']} seed={row['Seed']} "
                        f"{row['Model']} F1={row['F1']:.4f} AUROC={row['AUROC']:.4f}",
                        flush=True,
                    )
    summarize_results(results_path, summary_path)
    print(f"\nResults: {results_path}\nSummary: {summary_path}")


def parse_args() -> argparse.Namespace:
    defaults = [
        "CARESPM_rank", "CARESPM_threshold", "CARESPM_threshold_quantile",
        "ReGENTAD", "OLS", "RRR", "GARCH", "TranAD", "DAGMM",
        "TGAN-AD", "IForest", "DeepAnt", "AlioghliOkay", "LSTM_NDT",
        "HotellingT2", "PCA_SPE", "MEWMA", "MCUSUM",
        "RobustHotellingT2", "RobustPCA_SPE", "RobustMEWMA", "RobustMCUSUM",
    ]
    p = argparse.ArgumentParser(description="HAI industrial-control anomaly-detection benchmark")
    p.add_argument("--data-root", required=True, help="Root of the extracted HAI release.")
    p.add_argument("--train-dir", default=None)
    p.add_argument("--test-dir", default=None)
    p.add_argument("--train-glob", default=None, help="Optional glob relative to --train-dir.")
    p.add_argument("--test-glob", default=None, help="Optional glob relative to --test-dir.")
    p.add_argument("--test-files", nargs="+", default=None, help="Optional test CSV basenames/paths.")
    p.add_argument("--out-dir", default="hai_results")
    p.add_argument("--protocol", choices=["phase2_clean", "phase1_contaminated", "both"], default="both")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--past-len", type=int, default=30)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--calibration-fraction", type=float, default=0.20)
    p.add_argument("--phase1-contamination", type=float, default=0.10)
    p.add_argument("--contamination-mode", choices=["blocks", "random"], default="blocks")
    p.add_argument("--contamination-block-length", type=int, default=60)
    p.add_argument("--epochs-scale", type=float, default=1.0)
    p.add_argument("--stride", type=int, default=1, help="Keep every k-th row to reduce runtime.")
    p.add_argument("--max-rows-per-file", type=int, default=None)
    p.add_argument("--include", nargs="+", default=defaults)
    return p.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())


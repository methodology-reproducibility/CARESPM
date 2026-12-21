#!/usr/bin/env python3
"""
Mechanism ablation study for the corrected, single-pass ReGEN-TAD detector.

The primary detector is loaded from ``ReGENTAD_no_refinement.py`` (or from the
path supplied with ``--regentad``).  The script keeps the chronological
training/calibration/monitoring protocol and synthetic generators used by the
existing ReGEN-TAD experiments, while adding the conceptual ablations requested
by the review:

* full corrected model (no target-conditioned refinement);
* no purification;
* purification-only core detector;
* reconstruction-only;
* forecast-only;
* no latent-neighborhood score;
* no latent-dynamics score;
* no regime score;
* no residual-dispersion score;
* no EWMA smoothing;
* equal score weights;
* one-sided versus absolute robust standardization.

Purification diagnostics are recorded for every simulated run.  Because the
simulation injects contamination after window construction, the script knows
which Phase-I windows were contaminated and reports:

* fraction of Phase-I fitting windows removed;
* precision of removal (fraction of removed windows truly contaminated);
* recall of removal (fraction of contaminated windows removed).

The current full specification already omits the disputed refinement branch.
For a diagnostic comparison with the historical implementation, an optional
legacy module can be supplied through ``--legacy-refinement-module``.  That
legacy row is disabled by default and should not be treated as part of the
corrected primary method.

Examples
--------
Smoke test::

    python ReGENTAD_mechanism_ablation_no_refinement.py --fast

Publication run on both simulation families::

    python ReGENTAD_mechanism_ablation_no_refinement.py \
        --protocols structural stocks \
        --reps 3 \
        --contamination-rates 0.03 0.10 0.15 \
        --out-dir results/mechanism_ablation

The output directory contains a resumable checkpoint, an overall summary,
protocol- and anomaly-specific summaries, and purification diagnostics.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Type

import numpy as np
import pandas as pd

try:
    import tensorflow as tf
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise SystemExit(
        "TensorFlow is required to run this study. Install a TensorFlow build "
        "compatible with your Python environment before executing the script."
    ) from exc

from sklearn.metrics import precision_recall_fscore_support, roc_auc_score


HERE = Path(__file__).resolve().parent
DEFAULT_REGENTAD = HERE / "ReGENTAD_no_refinement.py"
DEFAULT_OUT_DIR = HERE / "results" / "mechanism_ablation_no_refinement"

PAST_LEN = 24
HORIZON = 6
N_FEATURES = 100
BASE_SEED = 1000
DEFAULT_RANK_TOP_FRAC = 0.052
DEFAULT_EVAL_BUFFER = 100
ALL_COMPONENTS: Tuple[str, ...] = (
    "err",
    "recon",
    "knn",
    "dyn",
    "regime",
    "vol",
)
DEFAULT_WEIGHTS: Dict[str, float] = {
    "err": 0.6,
    "recon": 1.2,
    "knn": 0.2,
    "dyn": 0.2,
    "regime": 0.7,
    "vol": 0.6,
}


@dataclass(frozen=True)
class ProtocolSpec:
    name: str
    anomalies: Tuple[str, ...]


PROTOCOLS: Dict[str, ProtocolSpec] = {
    "structural": ProtocolSpec(
        name="structural",
        anomalies=(
            "mean_shift",
            "variance",
            "trend",
            "spike",
            "collective",
            "contextual",
        ),
    ),
    "stocks": ProtocolSpec(
        name="stocks",
        anomalies=(
            "bear_market",
            "bull_market",
            "volatility_spike",
            "trend_reversal",
            "flash_crash",
            "sector_shock",
            "liquidity_dryup",
            "regime_switch",
            "correlation_breakdown",
            "contagion",
            "momentum_crash",
            "fat_tail_event",
            "microstructure_noise",
        ),
    ),
}


@dataclass(frozen=True)
class VariantSpec:
    key: str
    label: str
    purify: bool = True
    active_scores: Tuple[str, ...] = ALL_COMPONENTS
    weights: Optional[Mapping[str, float]] = None
    smooth_span: int = 5
    standardization: str = "absolute"  # absolute | one_sided
    forecast_loss_weight: float = 1.0
    reconstruction_loss_weight: float = 0.5
    notes: str = ""

    def resolved_weights(self) -> Dict[str, float]:
        if self.weights is None:
            return dict(DEFAULT_WEIGHTS)
        return {str(k): float(v) for k, v in self.weights.items()}


REQUIRED_VARIANTS: Tuple[VariantSpec, ...] = (
    VariantSpec(
        key="M00_full_no_refinement",
        label="Full (no refinement)",
        notes="Corrected primary ReGEN-TAD specification.",
    ),
    VariantSpec(
        key="M01_no_purification",
        label="No purification",
        purify=False,
        notes="All other training and scoring choices are unchanged.",
    ),
    VariantSpec(
        key="M02_purification_only",
        label="Purification-only core",
        active_scores=("err", "recon"),
        weights={"err": 1.0, "recon": 1.0},
        smooth_span=1,
        notes=(
            "Joint forecast/reconstruction backbone fitted after purification; "
            "the monitoring score uses only equally weighted forecast and "
            "reconstruction errors without latent diagnostics or EWMA."
        ),
    ),
    VariantSpec(
        key="M03_reconstruction_only",
        label="Reconstruction-only",
        active_scores=("recon",),
        weights={"recon": 1.0},
        forecast_loss_weight=0.0,
        reconstruction_loss_weight=1.0,
        notes="Backbone and score use reconstruction only.",
    ),
    VariantSpec(
        key="M04_forecast_only",
        label="Forecast-only",
        active_scores=("err",),
        weights={"err": 1.0},
        forecast_loss_weight=1.0,
        reconstruction_loss_weight=0.0,
        notes="Backbone and score use the genuine first-pass forecast only.",
    ),
    VariantSpec(
        key="M05_no_knn",
        label="No latent-neighborhood score",
        active_scores=("err", "recon", "dyn", "regime", "vol"),
    ),
    VariantSpec(
        key="M06_no_dyn",
        label="No latent-dynamics score",
        active_scores=("err", "recon", "knn", "regime", "vol"),
    ),
    VariantSpec(
        key="M07_no_regime",
        label="No regime score",
        active_scores=("err", "recon", "knn", "dyn", "vol"),
    ),
    VariantSpec(
        key="M08_no_vol",
        label="No residual-dispersion score",
        active_scores=("err", "recon", "knn", "dyn", "regime"),
    ),
    VariantSpec(
        key="M09_no_ewma",
        label="No EWMA",
        smooth_span=1,
    ),
    VariantSpec(
        key="M10_equal_weights",
        label="Equal score weights",
        weights={name: 1.0 for name in ALL_COMPONENTS},
    ),
    VariantSpec(
        key="M11_one_sided",
        label="One-sided standardization",
        standardization="one_sided",
        notes=(
            "Uses max((score - calibration median)/IQR, 0) instead of the "
            "absolute standardized departure."
        ),
    ),
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_regentad_class(source_path: Path, module_name: str) -> Type[Any]:
    source_path = Path(source_path).resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"ReGEN-TAD source file not found: {source_path}")
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import specification for {source_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "ReGENTAD"):
        raise AttributeError(f"{source_path} does not define class ReGENTAD")
    return module.ReGENTAD


def save_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def count_trainable_parameters(model: Any) -> int:
    if getattr(model, "network", None) is None:
        return 0
    return int(sum(np.prod(v.shape) for v in model.network.trainable_variables))


def evaluate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=int).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    negatives = max(1, int((y_true == 0).sum()))
    fpr = float(((y_pred == 1) & (y_true == 0)).sum() / negatives)
    auroc = (
        float(roc_auc_score(y_true, scores))
        if np.unique(y_true).size == 2
        else float("nan")
    )
    return {
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "FPR": fpr,
        "AUROC": auroc,
    }


def parse_sample_size(text: str) -> Tuple[int, int]:
    try:
        left, right = text.split(":", maxsplit=1)
        n_normal, n_shock = int(left), int(right)
    except Exception as exc:
        raise argparse.ArgumentTypeError(
            "sample sizes must be written as N_NORMAL:N_SHOCK, e.g. 500:100"
        ) from exc
    if n_normal <= 0 or n_shock <= 0:
        raise argparse.ArgumentTypeError("sample sizes must be positive")
    return n_normal, n_shock


# ---------------------------------------------------------------------------
# Synthetic generators (kept aligned with the existing sensitivity script)
# ---------------------------------------------------------------------------

def generate_synthetic_series(
    *,
    n_normal: int,
    n_shock: int,
    p: int,
    anomaly_type: str,
    seed: int,
    shock_sign: str = "random",
    frac_affected: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    mu0 = rng.uniform(-0.0005, 0.0005)
    sig0 = rng.uniform(0.007, 0.015)
    r0 = rng.normal(mu0, sig0, size=(n_normal, p))

    if shock_sign == "random":
        sign = int(rng.choice([-1, 1]))
    elif shock_sign == "positive":
        sign = 1
    else:
        sign = -1

    n_aff = max(1, int(np.ceil(frac_affected * p)))
    affected = rng.choice(p, n_aff, replace=False)
    r1 = np.zeros((n_shock, p))

    if anomaly_type in {"bear_market", "bull_market", "mean_shift"}:
        mu = sign * rng.uniform(0.01, 0.04)
        market = rng.normal(mu, sig0, size=(n_shock, 1))
        idio = rng.normal(0, sig0 * 0.5, size=(n_shock, n_aff))
        r1[:, affected] = market + idio
    elif anomaly_type in {"volatility_spike", "variance"}:
        sig = rng.uniform(0.03, 0.06)
        r1[:, affected] = rng.normal(mu0, sig, size=(n_shock, n_aff))
    elif anomaly_type in {"trend_reversal", "trend"}:
        mu_trend = -mu0 * rng.uniform(4, 6)
        market = rng.normal(mu_trend, sig0 * 1.5, size=(n_shock, 1))
        r1[:, affected] = market
    elif anomaly_type in {"flash_crash", "spike"}:
        r1[:] = rng.normal(mu0, sig0, size=(n_shock, p))
        crash_t = int(rng.integers(0, n_shock))
        r1[crash_t, affected] -= rng.uniform(0.15, 0.30)
    elif anomaly_type == "collective":
        level = sign * rng.uniform(0.01, 0.04)
        noise = rng.normal(0, sig0 * 0.15, size=(1, n_aff))
        r1[:, affected] = level + noise
    elif anomaly_type == "contextual":
        base = rng.normal(mu0, sig0, size=(n_shock, n_aff))
        boost = rng.uniform(0.02, 0.05)
        r1[:, affected] = base + boost * (base > 0)
    elif anomaly_type == "sector_shock":
        mu = sign * rng.uniform(0.02, 0.05)
        r1[:, affected] = rng.normal(mu, sig0 * 1.5, size=(n_shock, n_aff))
    elif anomaly_type == "liquidity_dryup":
        r1[:, affected] = rng.normal(mu0, sig0 * 4.0, size=(n_shock, n_aff))
    elif anomaly_type == "regime_switch":
        mu = sign * rng.uniform(0.01, 0.03)
        sig = rng.uniform(0.03, 0.06)
        market = rng.normal(mu, sig, size=(n_shock, 1))
        idio = rng.normal(0, sig, size=(n_shock, n_aff))
        r1[:, affected] = market + idio
    elif anomaly_type == "correlation_breakdown":
        sig_shock = sig0 * rng.uniform(2.0, 3.0)
        r1[:, affected] = rng.normal(0, sig_shock, size=(n_shock, n_aff))
        n_spikes = max(1, n_shock // 10)
        spike_times = rng.choice(n_shock, n_spikes, replace=False)
        spike_assets = rng.choice(n_aff, n_spikes, replace=True)
        for t, a in zip(spike_times, spike_assets):
            r1[t, affected[a]] += rng.choice([-1, 1]) * rng.uniform(0.05, 0.15)
    elif anomaly_type == "contagion":
        n_initial = max(1, n_aff // 5)
        spread_rate = (n_aff - n_initial) / max(1, n_shock - 1)
        mu_shock = sign * rng.uniform(0.02, 0.04)
        sig_shock = sig0 * 1.5
        for t in range(n_shock):
            n_affected_t = min(n_aff, int(n_initial + spread_rate * t))
            affected_t = affected[:n_affected_t]
            r1[t, affected_t] = rng.normal(mu_shock, sig_shock, size=n_affected_t)
            unaffected_t = affected[n_affected_t:]
            if len(unaffected_t) > 0:
                r1[t, unaffected_t] = rng.normal(mu0, sig0, size=len(unaffected_t))
    elif anomaly_type == "momentum_crash":
        n_winners = n_aff // 2
        winners = affected[:n_winners]
        losers = affected[n_winners:]
        mu_reversal = rng.uniform(0.03, 0.06)
        sig_shock = sig0 * 2.0
        r1[:, winners] = rng.normal(
            -mu_reversal, sig_shock, size=(n_shock, len(winners))
        )
        if len(losers) > 0:
            r1[:, losers] = rng.normal(
                mu_reversal, sig_shock, size=(n_shock, len(losers))
            )
    elif anomaly_type == "fat_tail_event":
        df_t = rng.uniform(2.5, 4.0)
        scale = sig0 * 1.5
        r1[:, affected] = rng.standard_t(df_t, size=(n_shock, n_aff)) * scale
        n_extreme = max(1, n_shock // 5)
        extreme_times = rng.choice(n_shock, n_extreme, replace=False)
        extreme_assets = rng.choice(n_aff, n_extreme, replace=True)
        for t, a in zip(extreme_times, extreme_assets):
            r1[t, affected[a]] += rng.choice([-1, 1]) * rng.uniform(0.10, 0.25)
    elif anomaly_type == "microstructure_noise":
        base_returns = rng.normal(mu0, sig0, size=(n_shock, n_aff))
        bounce_amplitude = rng.uniform(0.005, 0.015)
        bounce = np.zeros((n_shock, n_aff))
        for i in range(n_aff):
            phase = rng.uniform(0, 2 * np.pi)
            freq = rng.uniform(0.3, 0.7)
            bounce[:, i] = bounce_amplitude * np.sin(
                freq * np.arange(n_shock) + phase
            )
        noise_bursts = rng.choice(
            n_shock, size=max(1, n_shock // 10), replace=False
        )
        burst_noise = np.zeros((n_shock, n_aff))
        for t in noise_bursts:
            burst_noise[t, :] = rng.normal(0, sig0 * 3, size=n_aff)
        r1[:, affected] = base_returns + bounce + burst_noise
    else:
        raise ValueError(f"Unknown anomaly_type: {anomaly_type}")

    x = np.vstack([r0, r1])
    y = np.zeros(len(x), dtype=int)
    y[n_normal:] = 1
    return x, y


def make_windows(
    x: np.ndarray,
    y: np.ndarray,
    past_len: int,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xp: List[np.ndarray] = []
    yf: List[np.ndarray] = []
    labels: List[int] = []
    for t in range(past_len, len(x) - horizon):
        xp.append(x[t - past_len : t])
        yf.append(x[t : t + horizon])
        labels.append(int(y[t]))
    return np.asarray(xp), np.asarray(yf), np.asarray(labels, dtype=int)


def contaminate_training_data(
    xp_tr: np.ndarray,
    yf_tr: np.ndarray,
    contam_rate: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inject window-level Phase-I contamination and return its exact mask."""
    n_train = len(xp_tr)
    contaminated = np.zeros(n_train, dtype=bool)
    if contam_rate <= 0 or n_train == 0:
        return xp_tr.copy(), yf_tr.copy(), contaminated

    n_contam = min(n_train, int(np.ceil(contam_rate * n_train)))
    contam_idx = rng.choice(n_train, n_contam, replace=False)
    contaminated[contam_idx] = True

    xp_contam = xp_tr.copy()
    yf_contam = yf_tr.copy()
    for idx in contam_idx:
        contam_type = str(rng.choice(["shift", "scale", "spike", "noise"]))
        if contam_type == "shift":
            shift = rng.uniform(-0.05, 0.05)
            xp_contam[idx] += shift
            yf_contam[idx] += shift
        elif contam_type == "scale":
            scale = rng.uniform(1.5, 3.0)
            xp_contam[idx] *= scale
            yf_contam[idx] *= scale
        elif contam_type == "spike":
            n_spikes = int(rng.integers(1, 4))
            spike_t = rng.choice(xp_contam.shape[1], n_spikes, replace=False)
            spike_f = rng.choice(xp_contam.shape[2], n_spikes, replace=True)
            for t, f in zip(spike_t, spike_f):
                xp_contam[idx, t, f] += rng.choice([-1, 1]) * rng.uniform(0.1, 0.3)
        else:
            noise_scale = rng.uniform(2.0, 4.0)
            xp_contam[idx] += rng.normal(
                0, 0.01 * noise_scale, xp_contam[idx].shape
            )
            yf_contam[idx] += rng.normal(
                0, 0.01 * noise_scale, yf_contam[idx].shape
            )
    return xp_contam, yf_contam, contaminated


def get_evaluation_indices(
    scheme: str,
    y_windows: np.ndarray,
    shock_start: int,
    buffer: int,
) -> np.ndarray:
    scheme = str(scheme).lower()
    if scheme == "whole_set":
        idx = np.arange(len(y_windows))
    elif scheme == "anomalous_segment":
        idx = np.arange(shock_start, len(y_windows))
    elif scheme == "mixed_test_segment":
        idx = np.arange(max(0, shock_start - int(buffer)), len(y_windows))
    else:
        raise ValueError(
            "evaluation scheme must be whole_set, anomalous_segment, or "
            "mixed_test_segment"
        )
    if len(idx) == 0:
        raise ValueError("Selected evaluation segment is empty")
    return idx


# ---------------------------------------------------------------------------
# Ablation-aware subclass
# ---------------------------------------------------------------------------

def make_ablation_class(base_class: Type[Any]) -> Type[Any]:
    class AblationReGENTAD(base_class):
        """Thin subclass that changes only score composition and records purification."""

        def __init__(
            self,
            *args: Any,
            active_scores: Sequence[str] = ALL_COMPONENTS,
            standardization: str = "absolute",
            **kwargs: Any,
        ) -> None:
            self.active_scores = tuple(str(x) for x in active_scores)
            unknown = set(self.active_scores) - set(ALL_COMPONENTS)
            if unknown:
                raise ValueError(f"Unknown score components: {sorted(unknown)}")
            if len(self.active_scores) == 0:
                raise ValueError("At least one score component must remain active")
            self.standardization = str(standardization).lower()
            if self.standardization not in {"absolute", "one_sided"}:
                raise ValueError("standardization must be 'absolute' or 'one_sided'")

            self.purification_input_n_: int = 0
            self.purification_keep_local_: Optional[np.ndarray] = None
            self.purification_removed_local_: Optional[np.ndarray] = None
            self.fit_split_: Optional[int] = None
            self.calibration_scores_: Optional[np.ndarray] = None
            self.calibration_parts_: Optional[Dict[str, np.ndarray]] = None
            super().__init__(*args, **kwargs)

        def _purify_indices(self, *args: Any, **kwargs: Any) -> np.ndarray:
            xtr = np.asarray(args[0] if args else kwargs["Xtr"])
            keep = np.asarray(super()._purify_indices(*args, **kwargs), dtype=int)
            self.purification_input_n_ = int(len(xtr))
            self.purification_keep_local_ = keep.copy()
            mask = np.ones(len(xtr), dtype=bool)
            mask[keep] = False
            self.purification_removed_local_ = np.flatnonzero(mask)
            return keep

        def _normalize_component(
            self,
            values: np.ndarray,
            median: float,
            iqr: float,
        ) -> np.ndarray:
            z = (np.asarray(values, dtype=float) - float(median)) / max(
                float(iqr), 1e-6
            )
            if self.standardization == "absolute":
                return np.abs(z)
            return np.maximum(z, 0.0)

        def _raw_components(
            self,
            X: np.ndarray,
            Y: np.ndarray,
            batch_size: int = 256,
        ) -> Dict[str, np.ndarray]:
            y1, xr, z = self.network.predict(
                np.asarray(X, dtype=np.float32),
                batch_size=int(batch_size),
                verbose=0,
            )
            resid = np.asarray(Y, dtype=np.float32) - y1
            if self.nn is not None:
                knn = np.log1p(self.nn.kneighbors(z)[0].mean(axis=1))
            else:
                knn = np.zeros(len(z), dtype=float)
            return {
                "err": np.log1p(np.mean(resid**2, axis=(1, 2))),
                "recon": np.log1p(np.mean((X - xr) ** 2, axis=(1, 2))),
                "knn": knn,
                "dyn": np.log1p(self._latent_residual_dynamics(z)),
                "regime": np.log1p(self._regime_score(z)),
                "vol": np.log1p(np.std(resid, axis=(1, 2))),
            }

        def _compose_raw(
            self,
            raw: Mapping[str, np.ndarray],
            *,
            fit_stats: bool,
        ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
            parts: Dict[str, np.ndarray] = {}
            if fit_stats:
                self.stats = {}
            for key in self.active_scores:
                values = np.asarray(raw[key], dtype=float)
                if fit_stats:
                    med, iqr = self._iqr_fit(values)
                    self.stats[key] = {"med": med, "iqr": iqr}
                med = self.stats[key]["med"]
                iqr = self.stats[key]["iqr"]
                parts[key] = (
                    self._normalize_component(values, med, iqr)
                    * float(self.weights.get(key, 1.0))
                )
            # Mean over active components only.  This is the cleanest component
            # ablation because removing a component does not leave a zero-valued
            # placeholder in the denominator.
            score = np.mean(np.vstack([parts[k] for k in self.active_scores]), axis=0)
            score = self._ewma(score, self.smooth_span)
            return np.asarray(score, dtype=float), parts

        def fit(self, X: np.ndarray, Y: np.ndarray, **kwargs: Any) -> Any:
            X = np.asarray(X, dtype=np.float32)
            Y = np.asarray(Y, dtype=np.float32)
            validation_split = float(kwargs.get("validation_split", 0.2))
            self.fit_split_ = int(len(X) * (1.0 - validation_split))
            self.purification_input_n_ = 0
            self.purification_keep_local_ = None
            self.purification_removed_local_ = None

            # Use the corrected detector for all model estimation and latent
            # calibration, then recompute only the score calibration needed by
            # the requested ablation.
            super().fit(X, Y, **kwargs)
            Xcal = X[self.fit_split_ :]
            Ycal = Y[self.fit_split_ :]
            raw = self._raw_components(Xcal, Ycal)
            scores, parts = self._compose_raw(raw, fit_stats=True)
            self._calibrate_static_threshold(scores)
            self.calibration_scores_ = scores
            self.calibration_parts_ = parts
            return self

        def decision_function(
            self,
            X: np.ndarray,
            Y: np.ndarray,
            batch_size: int = 256,
            return_parts: bool = False,
        ) -> Any:
            if self.network is None:
                raise RuntimeError("Call fit() before decision_function().")
            X = np.asarray(X, dtype=np.float32)
            Y = np.asarray(Y, dtype=np.float32)
            raw = self._raw_components(X, Y, batch_size=batch_size)
            scores, parts = self._compose_raw(raw, fit_stats=False)
            return (scores, parts) if return_parts else scores

    AblationReGENTAD.__name__ = "AblationReGENTAD"
    return AblationReGENTAD


def make_tracked_legacy_class(base_class: Type[Any]) -> Type[Any]:
    class TrackedLegacy(base_class):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.purification_input_n_ = 0
            self.purification_keep_local_: Optional[np.ndarray] = None
            self.purification_removed_local_: Optional[np.ndarray] = None
            self.fit_split_: Optional[int] = None
            super().__init__(*args, **kwargs)

        def _purify_indices(self, *args: Any, **kwargs: Any) -> np.ndarray:
            xtr = np.asarray(args[0] if args else kwargs["Xtr"])
            keep = np.asarray(super()._purify_indices(*args, **kwargs), dtype=int)
            self.purification_input_n_ = len(xtr)
            self.purification_keep_local_ = keep.copy()
            mask = np.ones(len(xtr), dtype=bool)
            mask[keep] = False
            self.purification_removed_local_ = np.flatnonzero(mask)
            return keep

        def fit(self, X: np.ndarray, Y: np.ndarray, **kwargs: Any) -> Any:
            self.fit_split_ = int(
                len(X) * (1.0 - float(kwargs.get("validation_split", 0.2)))
            )
            return super().fit(X, Y, **kwargs)

    TrackedLegacy.__name__ = "TrackedLegacyReGENTAD"
    return TrackedLegacy


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def purification_metrics(
    model: Any,
    contamination_mask: np.ndarray,
    purify_enabled: bool,
) -> Dict[str, float]:
    split = int(getattr(model, "fit_split_", int(0.8 * len(contamination_mask))))
    truth = np.asarray(contamination_mask[:split], dtype=bool)
    n_truth = int(truth.sum())

    if not purify_enabled:
        return {
            "PurifyInputN": float(split),
            "PurifyRemovedN": 0.0,
            "PurifyRemovedFraction": 0.0,
            "PurifyTrueContamN": float(n_truth),
            "PurifyTruePositiveN": 0.0,
            "PurifyPrecision": float("nan"),
            "PurifyRecall": 0.0 if n_truth > 0 else float("nan"),
        }

    removed = getattr(model, "purification_removed_local_", None)
    if removed is None:
        return {
            "PurifyInputN": float(split),
            "PurifyRemovedN": float("nan"),
            "PurifyRemovedFraction": float("nan"),
            "PurifyTrueContamN": float(n_truth),
            "PurifyTruePositiveN": float("nan"),
            "PurifyPrecision": float("nan"),
            "PurifyRecall": float("nan"),
        }

    removed = np.asarray(removed, dtype=int)
    removed = removed[(removed >= 0) & (removed < split)]
    removed_mask = np.zeros(split, dtype=bool)
    removed_mask[removed] = True
    tp = int(np.logical_and(removed_mask, truth).sum())
    n_removed = int(removed_mask.sum())
    precision = float(tp / n_removed) if n_removed > 0 else float("nan")
    recall = float(tp / n_truth) if n_truth > 0 else float("nan")
    return {
        "PurifyInputN": float(split),
        "PurifyRemovedN": float(n_removed),
        "PurifyRemovedFraction": float(n_removed / max(1, split)),
        "PurifyTrueContamN": float(n_truth),
        "PurifyTruePositiveN": float(tp),
        "PurifyPrecision": precision,
        "PurifyRecall": recall,
    }


def scenario_iterator(
    protocols: Sequence[str],
    sample_sizes: Sequence[Tuple[int, int]],
    contamination_rates: Sequence[float],
    reps: int,
    fast: bool,
) -> Iterable[Dict[str, Any]]:
    for protocol_name in protocols:
        spec = PROTOCOLS[protocol_name]
        anomalies = spec.anomalies
        if fast:
            anomalies = anomalies[:2]
        for n_normal, n_shock in sample_sizes:
            for anomaly in anomalies:
                for contam_rate in contamination_rates:
                    for rep in range(reps):
                        yield {
                            "Protocol": protocol_name,
                            "Anomaly": anomaly,
                            "N_Normal": int(n_normal),
                            "N_Shock": int(n_shock),
                            "ContamRate": float(contam_rate),
                            "Rep": int(rep),
                            "Seed": int(BASE_SEED + rep),
                        }


def checkpoint_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    return (
        str(row["Variant"]),
        str(row["Protocol"]),
        str(row["Anomaly"]),
        int(row["N_Normal"]),
        int(row["N_Shock"]),
        round(float(row["ContamRate"]), 8),
        int(row["Seed"]),
        int(row["N_Features"]),
        str(row["EvaluationScheme"]),
    )


def run_one(
    *,
    detector_class: Type[Any],
    variant: VariantSpec,
    scenario: Mapping[str, Any],
    n_features: int,
    evaluation_scheme: str,
    eval_buffer: int,
    epochs: int,
    purify_epochs: int,
    batch_size: int,
    purify_q: float,
    purify_max_remove: float,
    rank_top_frac: float,
    legacy: bool = False,
) -> Optional[Dict[str, Any]]:
    seed = int(scenario["Seed"])
    set_all_seeds(seed)
    tf.keras.backend.clear_session()
    gc.collect()

    x, point_labels = generate_synthetic_series(
        n_normal=int(scenario["N_Normal"]),
        n_shock=int(scenario["N_Shock"]),
        p=int(n_features),
        anomaly_type=str(scenario["Anomaly"]),
        seed=seed,
    )
    xp, yf, y_windows = make_windows(x, point_labels, PAST_LEN, HORIZON)
    shock_pos = np.flatnonzero(y_windows == 1)
    if len(shock_pos) == 0:
        return None
    shock_start = int(shock_pos[0])

    x_train = xp[:shock_start]
    y_train = yf[:shock_start]
    if len(x_train) < 30:
        return None

    rng = np.random.default_rng(seed)
    x_train_c, y_train_c, contam_mask = contaminate_training_data(
        x_train,
        y_train,
        float(scenario["ContamRate"]),
        rng,
    )

    eval_idx = get_evaluation_indices(
        evaluation_scheme,
        y_windows,
        shock_start,
        buffer=eval_buffer,
    )
    y_true = y_windows[eval_idx]
    if np.unique(y_true).size < 2 and evaluation_scheme != "anomalous_segment":
        raise RuntimeError("The selected evaluation segment does not contain both classes")

    weights = variant.resolved_weights()
    common_kwargs = {
        "past_len": PAST_LEN,
        "horizon": HORIZON,
        "n_features": int(n_features),
        "loss_w_y1": float(variant.forecast_loss_weight),
        "loss_w_y2": 0.0 if not legacy else 0.8,
        "loss_w_recon": float(variant.reconstruction_loss_weight),
        "smooth_span": int(variant.smooth_span),
        "weights": weights,
        "rank_top_frac": float(rank_top_frac),
        "rank_min_duration": 1,
        "rank_dilate": 0,
        "decision_rule": "rank",
        "random_state": seed,
        "llm_enabled": False,
    }
    if legacy:
        # Preserve the historical loss split for the optional diagnostic row.
        common_kwargs["loss_w_y1"] = 0.2
        common_kwargs["loss_w_y2"] = 0.8
        model = detector_class(**common_kwargs)
    else:
        model = detector_class(
            **common_kwargs,
            active_scores=variant.active_scores,
            standardization=variant.standardization,
        )

    fit_kwargs = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "verbose": 0,
        "purify": bool(variant.purify),
        "purify_q": float(purify_q),
        "purify_max_remove": float(purify_max_remove),
        "purify_epochs": int(purify_epochs),
        "purify_iters": 1,
    }

    started = time.perf_counter()
    model.fit(x_train_c, y_train_c, **fit_kwargs)
    pred, scores, parts = model.predict(
        xp,
        yf,
        return_scores=True,
        return_parts=True,
    )
    runtime = time.perf_counter() - started

    metrics = evaluate_metrics(y_true, pred[eval_idx], scores[eval_idx])
    purify_info = purification_metrics(model, contam_mask, variant.purify)

    row: Dict[str, Any] = {
        **scenario,
        "Variant": variant.key,
        "VariantName": variant.label,
        "VariantNotes": variant.notes,
        "N_Features": int(n_features),
        "EvaluationScheme": str(evaluation_scheme),
        "EvalNormalWindows": int((y_true == 0).sum()),
        "EvalAnomalyWindows": int((y_true == 1).sum()),
        "Purify": bool(variant.purify),
        "PurifyQ": float(purify_q),
        "PurifyMaxRemove": float(purify_max_remove),
        "ActiveScores": ",".join(variant.active_scores),
        "Standardization": variant.standardization,
        "SmoothSpan": int(variant.smooth_span),
        "ForecastLossWeight": float(variant.forecast_loss_weight),
        "ReconstructionLossWeight": float(variant.reconstruction_loss_weight),
        "WeightsJSON": json.dumps(weights, sort_keys=True),
        "DecisionRule": "rank",
        "RankTopFrac": float(rank_top_frac),
        "Runtime": float(runtime),
        "TrainableParameters": count_trainable_parameters(model),
        "ScoreParts": ",".join(sorted(parts.keys())),
        **metrics,
        **purify_info,
    }
    return row


def aggregate_results(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    metric_cols = [
        "Precision",
        "Recall",
        "F1",
        "FPR",
        "AUROC",
        "Runtime",
        "PurifyRemovedFraction",
        "PurifyPrecision",
        "PurifyRecall",
    ]

    overall = (
        df.groupby(["Variant", "VariantName"], as_index=False)[metric_cols]
        .mean(numeric_only=True)
        .sort_values(["F1", "AUROC"], ascending=[False, False])
    )
    full = overall.loc[overall["Variant"] == "M00_full_no_refinement"]
    if not full.empty:
        full_row = full.iloc[0]
        overall["DeltaF1"] = overall["F1"] - float(full_row["F1"])
        overall["DeltaAUROC"] = overall["AUROC"] - float(full_row["AUROC"])
        overall["DeltaFPR"] = overall["FPR"] - float(full_row["FPR"])

    by_protocol = (
        df.groupby(["Protocol", "Variant", "VariantName"], as_index=False)[metric_cols]
        .mean(numeric_only=True)
        .sort_values(["Protocol", "F1"], ascending=[True, False])
    )
    by_anomaly = (
        df.groupby(
            ["Protocol", "Anomaly", "Variant", "VariantName"], as_index=False
        )[metric_cols]
        .mean(numeric_only=True)
        .sort_values(["Protocol", "Anomaly", "F1"], ascending=[True, True, False])
    )
    purification = (
        df[df["Purify"]]
        .groupby(
            ["Variant", "VariantName", "ContamRate"], as_index=False
        )[
            [
                "PurifyRemovedFraction",
                "PurifyPrecision",
                "PurifyRecall",
                "PurifyInputN",
                "PurifyRemovedN",
                "PurifyTrueContamN",
                "PurifyTruePositiveN",
            ]
        ]
        .mean(numeric_only=True)
        .sort_values(["Variant", "ContamRate"])
    )
    return {
        "overall": overall,
        "by_protocol": by_protocol,
        "by_anomaly": by_anomaly,
        "purification": purification,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mechanism ablations for corrected no-refinement ReGEN-TAD"
    )
    parser.add_argument(
        "--regentad",
        type=Path,
        default=DEFAULT_REGENTAD,
        help="Path to ReGENTAD_no_refinement.py.",
    )
    parser.add_argument(
        "--legacy-refinement-module",
        type=Path,
        default=None,
        help=(
            "Optional path to the historical target-conditioned refinement "
            "implementation. If supplied, a diagnostic legacy row is added."
        ),
    )
    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=tuple(PROTOCOLS),
        default=["structural", "stocks"],
    )
    parser.add_argument(
        "--sample-sizes",
        nargs="+",
        type=parse_sample_size,
        default=[(500, 100)],
        metavar="N_NORMAL:N_SHOCK",
    )
    parser.add_argument(
        "--contamination-rates",
        nargs="+",
        type=float,
        default=[0.03, 0.10, 0.15],
    )
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--n-features", type=int, default=N_FEATURES)
    parser.add_argument(
        "--evaluation",
        choices=("whole_set", "anomalous_segment", "mixed_test_segment"),
        default="mixed_test_segment",
    )
    parser.add_argument("--eval-buffer", type=int, default=DEFAULT_EVAL_BUFFER)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--purify-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--purify-q", type=float, default=0.97)
    parser.add_argument("--purify-max-remove", type=float, default=0.30)
    parser.add_argument("--rank-top-frac", type=float, default=DEFAULT_RANK_TOP_FRAC)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[spec.key for spec in REQUIRED_VARIANTS],
        help="Variant keys to run. Use --list-variants to inspect available keys.",
    )
    parser.add_argument("--list-variants", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    if args.list_variants:
        for spec in REQUIRED_VARIANTS:
            print(f"{spec.key:28s} {spec.label}")
        return

    if args.reps < 1:
        parser.error("--reps must be at least 1")
    if not all(0 <= x < 1 for x in args.contamination_rates):
        parser.error("contamination rates must be in [0, 1)")
    if not 0 < args.purify_q < 1:
        parser.error("--purify-q must be in (0, 1)")

    variants_by_key = {spec.key: spec for spec in REQUIRED_VARIANTS}
    unknown = sorted(set(args.variants) - set(variants_by_key))
    if unknown:
        parser.error(f"Unknown variant keys: {unknown}")
    selected_variants = [variants_by_key[key] for key in args.variants]

    if args.fast:
        args.protocols = [args.protocols[0]]
        args.sample_sizes = [(200, 20)]
        args.contamination_rates = [0.10]
        args.reps = 1
        args.n_features = min(args.n_features, 20)
        args.epochs = min(args.epochs, 3)
        args.purify_epochs = min(args.purify_epochs, 2)
        selected_variants = selected_variants[:4]

    base_class = load_regentad_class(args.regentad, "regentad_no_refinement_runtime")
    ablation_class = make_ablation_class(base_class)

    legacy_class: Optional[Type[Any]] = None
    legacy_spec: Optional[VariantSpec] = None
    if args.legacy_refinement_module is not None:
        raw_legacy = load_regentad_class(
            args.legacy_refinement_module,
            "regentad_legacy_refinement_runtime",
        )
        legacy_class = make_tracked_legacy_class(raw_legacy)
        legacy_spec = VariantSpec(
            key="M99_legacy_target_conditioned_refinement",
            label="Legacy target-conditioned refinement (diagnostic)",
            notes=(
                "Historical implementation retained only to quantify the effect "
                "of removing the disputed branch; not part of the corrected method."
            ),
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out_dir / "mechanism_ablation_checkpoint.csv"
    manifest_path = args.out_dir / "mechanism_ablation_manifest.json"

    manifest = {
        "regentad_source": str(Path(args.regentad).resolve()),
        "legacy_refinement_source": (
            str(Path(args.legacy_refinement_module).resolve())
            if args.legacy_refinement_module is not None
            else None
        ),
        "protocols": list(args.protocols),
        "sample_sizes": [list(x) for x in args.sample_sizes],
        "contamination_rates": list(args.contamination_rates),
        "reps": int(args.reps),
        "n_features": int(args.n_features),
        "evaluation": args.evaluation,
        "eval_buffer": int(args.eval_buffer),
        "epochs": int(args.epochs),
        "purify_epochs": int(args.purify_epochs),
        "purify_q": float(args.purify_q),
        "purify_max_remove": float(args.purify_max_remove),
        "rank_top_frac": float(args.rank_top_frac),
        "variants": [asdict(v) for v in selected_variants],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, default=list))

    rows: List[Dict[str, Any]] = []
    completed: set[Tuple[Any, ...]] = set()
    if checkpoint_path.exists():
        try:
            existing = pd.read_csv(checkpoint_path)
            rows = existing.to_dict("records")
            completed = {checkpoint_key(row) for row in rows}
            print(f"[resume] loaded {len(rows)} rows from {checkpoint_path}")
        except Exception as exc:
            print(f"[resume] unable to read checkpoint: {exc}")

    scenarios = list(
        scenario_iterator(
            args.protocols,
            args.sample_sizes,
            args.contamination_rates,
            args.reps,
            args.fast,
        )
    )
    total = len(scenarios) * (len(selected_variants) + (1 if legacy_spec else 0))
    counter = 0
    started_all = time.perf_counter()

    for scenario in scenarios:
        run_specs: List[Tuple[VariantSpec, Type[Any], bool]] = [
            (spec, ablation_class, False) for spec in selected_variants
        ]
        if legacy_spec is not None and legacy_class is not None:
            run_specs.append((legacy_spec, legacy_class, True))

        for spec, detector_class, is_legacy in run_specs:
            counter += 1
            fake_row = {
                **scenario,
                "Variant": spec.key,
                "N_Features": args.n_features,
                "EvaluationScheme": args.evaluation,
            }
            key = checkpoint_key(fake_row)
            if key in completed:
                continue

            elapsed = time.perf_counter() - started_all
            print(
                f"[run {counter}/{total}] {spec.key} | {scenario['Protocol']} | "
                f"{scenario['Anomaly']} | contamination={scenario['ContamRate']:.2f} | "
                f"seed={scenario['Seed']} | elapsed={elapsed:.1f}s"
            )
            try:
                row = run_one(
                    detector_class=detector_class,
                    variant=spec,
                    scenario=scenario,
                    n_features=args.n_features,
                    evaluation_scheme=args.evaluation,
                    eval_buffer=args.eval_buffer,
                    epochs=args.epochs,
                    purify_epochs=args.purify_epochs,
                    batch_size=args.batch_size,
                    purify_q=args.purify_q,
                    purify_max_remove=args.purify_max_remove,
                    rank_top_frac=args.rank_top_frac,
                    legacy=is_legacy,
                )
                if row is None:
                    continue
                rows.append(row)
                completed.add(checkpoint_key(row))
                save_csv_atomic(pd.DataFrame(rows), checkpoint_path)
            except Exception as exc:
                print(f"[error] {spec.key}: {type(exc).__name__}: {exc}")

    result_df = pd.DataFrame(rows)
    if result_df.empty:
        raise SystemExit("No ablation results were completed.")

    summaries = aggregate_results(result_df)
    save_csv_atomic(result_df, args.out_dir / "mechanism_ablation_raw.csv")
    save_csv_atomic(
        summaries["overall"], args.out_dir / "mechanism_ablation_summary.csv"
    )
    save_csv_atomic(
        summaries["by_protocol"],
        args.out_dir / "mechanism_ablation_by_protocol.csv",
    )
    save_csv_atomic(
        summaries["by_anomaly"],
        args.out_dir / "mechanism_ablation_by_anomaly.csv",
    )
    save_csv_atomic(
        summaries["purification"],
        args.out_dir / "purification_diagnostics.csv",
    )

    print("\n[done] Overall mechanism-ablation summary:")
    display_cols = [
        "VariantName",
        "Precision",
        "Recall",
        "F1",
        "FPR",
        "AUROC",
        "DeltaF1",
        "DeltaFPR",
        "PurifyRemovedFraction",
        "PurifyPrecision",
        "PurifyRecall",
    ]
    available = [c for c in display_cols if c in summaries["overall"].columns]
    print(summaries["overall"][available].round(4).to_string(index=False))
    print(f"\nOutputs written to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()

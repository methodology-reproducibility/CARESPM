#!/usr/bin/env python
# coding: utf-8
"""
HAI industrial-control benchmark: legacy protocol, memory-only revision.

Behavioral baseline: the supplied HAI_benchmark(2).py.
- 80 * epochs_scale epochs, batch_size=64 for CARESPM/ReGENTAD.
- Fit ONLY Xp_fit/Yf_fit; do not append external calibration windows.
- Leave the selected detector's constructor and fit defaults alone.
- Train once and score once per test-file/seed/protocol; reuse for decision rules.
- Preserve full-sequence scoring, threshold parameters, and legacy fallbacks.

The default implementation is CARESPM.CARESPM. For the exact implementation
selected by the old benchmark, pass --implementation ReGENTAD instead.
No architecture, losses, purification, score construction, optimizer, precision,
training sample count, or training batch size is changed by this script.

Memory changes:
- Preallocate window arrays once instead of per-window/per-file copies.
- Optionally store window arrays in temporary local-disk NumPy memmaps.
- By default, redirect large NumPy-to-TensorFlow eager constants to CPU memory,
  leaving Keras batching/shuffling and model computations unchanged. This narrow
  compatibility hook uses a TensorFlow PRIVATE API; it is reversible and can be
  disabled with --input-placement default. It is not a guarantee against OOM in
  custom detector code that explicitly transfers/computes a full dataset on GPU.
- Release the shared detector after its last selected decision rule.

Put this script beside the unchanged CARESPM.py / ReGENTAD.py and competitors/.
Use a new output directory: the run manifest deliberately prevents mixing
results with an older script, another implementation, or another configuration.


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
from contextlib import contextmanager
from functools import wraps
import hashlib
import inspect
import json
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

if "--cpu" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

try:
    import tensorflow as tf
    try:
        gpus = tf.config.list_physical_devices('GPU')
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception as exc:
        print(f'[warning] Could not configure TensorFlow memory growth: {exc}', flush=True)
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


MODEL_REGISTRY: Dict[str, object] = {}  # Loaded by run_benchmark, not at import.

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


def _release_detector(model) -> None:
    if model is None:
        return
    net = getattr(model, "network", None)
    if net is not None:
        for attr in ("history", "train_function", "test_function", "predict_function"):
            try:
                if hasattr(net, attr):
                    setattr(net, attr, None)
            except Exception:
                pass
    hist = getattr(model, "history_", None)
    if hist is not None and hasattr(hist, "model"):
        try:
            hist.set_model(None)
        except Exception:
            pass
    for attr in ("network", "nn", "history_"):
        try:
            if hasattr(model, attr):
                setattr(model, attr, None)
        except Exception:
            pass


def clear_backend() -> None:
    gc.collect()
    if tf is not None:
        tf.keras.backend.clear_session()
    gc.collect()



# -----------------------------------------------------------------------------
# Memory-only support. These utilities do not change detector mathematics.
# -----------------------------------------------------------------------------
@dataclass
class RunOptions:
    implementation: str = "CARESPM"
    input_placement: str = "cpu"
    cpu_input_min_mib: float = 64.0
    window_storage: str = "ram"
    scratch_dir: Optional[str] = None
    strict_decision_rules: bool = False
    fail_fast: bool = False
    out_dir: Optional[str] = None


OPTIONS = RunOptions()
_WINDOW_STORE = None


@contextmanager
def large_numpy_inputs_on_cpu(mode: str = "cpu", min_mib: float = 64.0):
    """Redirect only large rank>=2 NumPy eager constants, not model operations.

    Using a new Sequence/generator here would change Keras' input adapter and
    potentially the stochastic training order. This compatibility shim instead
    keeps the original fit/predict calls and array values intact.

    The private constant_op helper is used by TensorFlow's NumPy conversion
    path. TensorFlow source versions 2.10 and 2.20 have this helper; future or
    differently packaged versions must pass the explicit compatibility check.
    The hook is process-wide while this context is active: this benchmark is
    intentionally single-threaded at the Python experiment-orchestration level.
    It does not intercept existing Tensors, symbolic graph constants, or direct
    low-level C++ conversions, and cannot fix a full-dataset GPU computation.
    """
    if mode == "default" or tf is None:
        yield
        return
    if mode != "cpu" or not np.isfinite(min_mib) or min_mib < 0:
        raise ValueError("Invalid input-placement mode or CPU input size threshold.")
    try:
        from tensorflow.python.framework import constant_op
    except ImportError as exc:
        raise RuntimeError(
            "This TensorFlow build lacks the CPU-input compatibility hook. "
            "Use --input-placement default to disable it; do not assume VRAM "
            "input protection is active."
        ) from exc
    original = getattr(constant_op, "convert_to_eager_tensor", None)
    if original is None or not callable(original):
        raise RuntimeError("TensorFlow constant_op.convert_to_eager_tensor is unavailable.")
    try:
        inspect.signature(original).bind(None, None, dtype=None)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "Unrecognized TensorFlow conversion signature. "
            "Use --input-placement default or update this compatibility shim."
        ) from exc
    if getattr(original, "_hai_cpu_input_guard", False):
        raise RuntimeError("The CPU-input guard is already installed in this process.")

    threshold = int(min_mib * 2**20)
    stats = {"calls": 0, "max_bytes": 0}

    @wraps(original)
    def guarded(value, ctx, dtype=None):
        if isinstance(value, np.ndarray) and value.ndim >= 2 and value.nbytes >= threshold:
            stats["calls"] += 1
            stats["max_bytes"] = max(stats["max_bytes"], int(value.nbytes))
            if stats["calls"] <= 3:
                print(
                    f"[memory] CPU input constant: shape={value.shape}, "
                    f"dtype={value.dtype}, {value.nbytes / 2**30:.3f} GiB",
                    flush=True,
                )
            # The context exists ONLY during constant creation. It does not
            # surround model.fit(), train_step(), or neural-network operations.
            with tf.device("/CPU:0"):
                return original(value, ctx, dtype=dtype)
        return original(value, ctx, dtype=dtype)

    guarded._hai_cpu_input_guard = True
    constant_op.convert_to_eager_tensor = guarded
    print(
        f"[memory] Large NumPy eager constants >= {min_mib:g} MiB will be "
        "created on CPU. Training batch size and precision are unchanged.",
        flush=True,
    )
    try:
        yield
    finally:
        constant_op.convert_to_eager_tensor = original
        print(
            f"[memory] CPU-input guard restored: {stats['calls']} conversions, "
            f"largest {stats['max_bytes'] / 2**30:.3f} GiB. "
            "These are conversion counts, not measured VRAM savings.",
            flush=True,
        )


class WindowStore:
    """Allocate exact float32 windows in RAM, or in temporary local-disk files.

    Memmap limits Python-owned resident window buffers, but a downstream model
    can still copy them. It is not an end-to-end out-of-core training guarantee.
    """
    def __init__(self, mode="ram", scratch_dir=None):
        if mode not in ("ram", "memmap"):
            raise ValueError("window_storage must be 'ram' or 'memmap'.")
        self.mode = mode
        self.scratch_dir = scratch_dir
        self._tmp = None
        self._maps = []
        self._counter = 0
        self._previous = None

    def __enter__(self):
        global _WINDOW_STORE
        self._previous = _WINDOW_STORE
        if self.mode == "memmap":
            if self.scratch_dir:
                Path(self.scratch_dir).mkdir(parents=True, exist_ok=True)
            base_dir = Path(self.scratch_dir) if self.scratch_dir else Path(tempfile.gettempdir())
            for stale in base_dir.glob("hai_windows_*"):
                if stale.is_dir():
                    shutil.rmtree(stale, ignore_errors=True)
            self._tmp = tempfile.TemporaryDirectory(prefix="hai_windows_", dir=self.scratch_dir)
        _WINDOW_STORE = self
        return self

    def allocate(self, shape, dtype, label):
        dtype = np.dtype(dtype)
        size = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if self.mode == "ram":
            return np.empty(shape, dtype=dtype)
        root = Path(self._tmp.name)
        free = shutil.disk_usage(root).free
        if free < size + 256 * 2**20:
            raise OSError(
                f"Insufficient scratch disk for {label}: need {size / 2**30:.2f} GiB "
                f"plus reserve, have {free / 2**30:.2f} GiB."
            )
        self._counter += 1
        path = root / f"{self._counter:03d}_{label}.npy"
        result = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=tuple(shape))
        self._maps.append(result)
        return result

    def release(self, array):
        if array is None or self.mode != "memmap":
            return
        fname = getattr(array, "filename", None)
        try:
            if hasattr(array, "_mmap") and array._mmap is not None:
                array.flush()
                array._mmap.close()
        except Exception:
            pass
        try:
            self._maps = [m for m in self._maps if m is not array]
        except Exception:
            pass
        if fname:
            try:
                Path(fname).unlink(missing_ok=True)
            except Exception:
                pass

    def __exit__(self, exc_type, exc, tb):
        global _WINDOW_STORE
        _WINDOW_STORE = self._previous
        # evaluate_hai_test_file has completed before this context exits.
        # Close maps explicitly so Windows can remove the temporary directory.
        for array in list(self._maps):
            self.release(array)
        self._maps.clear()
        if self._tmp is not None:
            for attempt in range(5):
                try:
                    self._tmp.cleanup()
                    break
                except OSError:
                    time.sleep(0.5 * (attempt + 1))
            else:
                shutil.rmtree(self._tmp.name, ignore_errors=True)


def _window_array(shape, dtype, label):
    if _WINDOW_STORE is None:
        return np.empty(shape, dtype=dtype)
    return _WINDOW_STORE.allocate(shape, dtype, label)


def _release_window_array(array):
    if _WINDOW_STORE is not None:
        _WINDOW_STORE.release(array)


def _build_windows_exact(segments, labels, past_len, horizon):
    """Same windows/labels/order as the old loops; no per-window array list."""
    if past_len < 1 or horizon < 1:
        raise ValueError("past_len and horizon must both be positive.")
    arrays = [np.asarray(x, dtype=np.float32) for x in segments]
    if not arrays:
        raise ValueError("Cannot create windows from an empty segment collection.")
    if any(x.ndim != 2 for x in arrays):
        raise ValueError("Each segment must have shape (observations, features).")
    dim = arrays[0].shape[1]
    if any(x.shape[1] != dim for x in arrays):
        raise ValueError("All segments must have the same number of features.")
    counts = [len(x) - past_len - horizon + 1 for x in arrays]
    for x, count in zip(arrays, counts):
        if count <= 0:
            raise ValueError(
                f"Sequence length {len(x)} is too short for "
                f"past_len={past_len}, horizon={horizon}."
            )
    if labels is not None and len(labels) != len(arrays):
        raise ValueError("There must be one label array per segment.")
    total = sum(counts)
    xp = _window_array((total, past_len, dim), np.float32, "past")
    yf = _window_array((total, horizon, dim), np.float32, "future")
    yw = np.empty(total, dtype=int) if labels is not None else None
    end_indices = []
    offset = 0
    # This is only the number of windows copied per CPU write. It is NOT a
    # training batch size and does not subsample or reorder observations.
    write_chunk = 4096
    for segment_index, (x, n) in enumerate(zip(arrays, counts)):
        past_view = np.moveaxis(
            np.lib.stride_tricks.sliding_window_view(x, past_len, axis=0), -1, 1
        )[:n]
        future_view = np.moveaxis(
            np.lib.stride_tricks.sliding_window_view(x, horizon, axis=0), -1, 1
        )[past_len:past_len + n]
        label_view = None
        if labels is not None:
            y = np.asarray(labels[segment_index]).astype(int)
            if y.ndim != 1 or len(y) != len(x):
                raise ValueError("Label array must match the segment's observation count.")
            label_view = np.lib.stride_tricks.sliding_window_view(y, horizon)[past_len:past_len+n]
        for start in range(0, n, write_chunk):
            stop = min(n, start + write_chunk)
            dst = slice(offset + start, offset + stop)
            xp[dst] = past_view[start:stop]
            yf[dst] = future_view[start:stop]
            if label_view is not None:
                yw[dst] = np.max(label_view[start:stop], axis=1)
        end_indices.append(np.arange(past_len + horizon - 1, len(x), dtype=int))
        offset += n
    return xp, yf, yw, end_indices


_VARIANT_RULES = {
    "CARESPM (rank)": "rank",
    "CARESPM (threshold)": "threshold",
    "CARESPM (adaptive threshold)": "adaptive_threshold",
    "CARESPM (fixed threshold)": "fixed_threshold",
}

_ROBUST_SPC_MODELS = [
    "RobustHotellingT2",
    "RobustPCA_SPE",
    "RobustMEWMA",
    "RobustMCUSUM",
]


def normalize_include(include):
    """Normalize aliases before checkpoint lookup; retain legacy rule meanings."""
    aliases = {
        "CARESPM_rank": "CARESPM (rank)",
        "ReGENTAD (rank)": "CARESPM (rank)",
        "CARESPM_threshold": "CARESPM (threshold)",
        "CARESPM_threshold_quantile": "CARESPM (threshold)",
        "ReGENTAD (threshold)": "CARESPM (threshold)",
        "ReGENTAD (quantile threshold)": "CARESPM (threshold)",
        "CARESPM_adaptive_threshold": "CARESPM (adaptive threshold)",
        "ReGENTAD (adaptive threshold)": "CARESPM (adaptive threshold)",
        "CARESPM_fixed_threshold": "CARESPM (fixed threshold)",
        "CARESPM_fixed": "CARESPM (fixed threshold)",
        "ReGENTAD (fixed threshold)": "CARESPM (fixed threshold)",
        "fixed_threshold": "CARESPM (fixed threshold)",
    }
    result = []
    for name in include:
        if name in ("CARESPM", "ReGENTAD"):
            names = list(_VARIANT_RULES)
        elif name in ("RobustSPC", "Robust", "robust_spc"):
            names = list(_ROBUST_SPC_MODELS)
        else:
            names = [aliases.get(name, name)]
        for canonical in names:
            if canonical not in result:
                result.append(canonical)
    return result


def _has_complete_score_cache(
    cache_path: Optional[Path],
    cal_cache_path: Optional[Path],
    require_fixed_calibration: bool,
) -> bool:
    if cache_path is None or not cache_path.exists():
        return False
    if not require_fixed_calibration:
        return True
    if cal_cache_path is not None and cal_cache_path.exists():
        return True
    try:
        with np.load(cache_path) as data:
            return "fixed_calibration_scores" in data.files
    except Exception:
        return False


def _fit_shared_temporal_detector(past_len, horizon, dim, xp_fit, yf_fit,
                                  xp_eval, yf_eval, epochs_scale,
                                  cache_path: Optional[Path] = None,
                                  cal_cache_path: Optional[Path] = None,
                                  detector_cache_key: Optional[tuple] = None,
                                  require_fixed_calibration: bool = False,
                                  release_fit_after_train: bool = False):
    cls = _require_model(OPTIONS.implementation)
    # Deliberately the old three-argument constructor. Do not inject the newer
    # benchmark's alpha/random_state/decision_rule overrides. Defaults belong
    # to the selected unchanged detector implementation.
    model = cls(past_len, horizon, dim)
    cached_scores = None
    cached_fit_time = None
    if cache_path is not None and cache_path.exists():
        try:
            with np.load(cache_path) as data:
                scores_arr = np.asarray(data["scores"], dtype=float)
                fit_t = float(data["fit_time"])
                if "fixed_calibration_scores" in data.files and hasattr(model, "set_fixed_calibration_scores"):
                    model.set_fixed_calibration_scores(np.asarray(data["fixed_calibration_scores"], dtype=float))
            if len(scores_arr) == len(xp_eval) and np.isfinite(scores_arr).all():
                cached_scores = scores_arr
                cached_fit_time = fit_t
        except Exception as exc:
            print(f"[cache] Ignoring unreadable score cache {cache_path.name}: {exc}", flush=True)

    if (
        getattr(model, "_fixed_calibration_scores", None) is None
        and cal_cache_path is not None
        and cal_cache_path.exists()
        and hasattr(model, "set_fixed_calibration_scores")
    ):
        try:
            with np.load(cal_cache_path) as cal_data:
                if "fixed_calibration_scores" in cal_data.files:
                    model.set_fixed_calibration_scores(
                        np.asarray(cal_data["fixed_calibration_scores"], dtype=float)
                    )
        except Exception as exc:
            print(f"[cache] Ignoring unreadable calibration cache {cal_cache_path.name}: {exc}", flush=True)

    if cached_scores is not None and (
        not require_fixed_calibration or getattr(model, "_fixed_calibration_scores", None) is not None
    ):
        print(
            f"[cache] Loaded cached {OPTIONS.implementation} scores from {cache_path.name} "
            f"(fit_time={cached_fit_time:.1f}s)",
            flush=True,
        )
        return model, cached_scores, cached_fit_time

    if detector_cache_key is not None and detector_cache_key in _SHARED_DETECTOR_CACHE:
        model, base_fit_time = _SHARED_DETECTOR_CACHE[detector_cache_key]
        if release_fit_after_train and xp_fit is not None:
            _release_window_array(xp_fit)
            _release_window_array(yf_fit)
        if cached_scores is not None:
            scores = cached_scores
            eval_elapsed = 0.0
        else:
            print(f"[stage] Scoring {len(xp_eval)} evaluation windows (reusing fitted {OPTIONS.implementation})...", flush=True)
            with Timer() as eval_timer:
                scores = np.asarray(model.decision_function(xp_eval, yf_eval), dtype=float)
            eval_elapsed = eval_timer.elapsed
        total_fit_time = cached_fit_time if cached_fit_time is not None else (base_fit_time + eval_elapsed)
    else:
        if detector_cache_key is not None:
            _clear_shared_detector_cache()
        with Timer() as base_fit_timer:
            print(
                f"[stage] Fitting {OPTIONS.implementation} "
                f"(epochs={max(1, int(round(80 * epochs_scale)))}, batch_size=64)...",
                flush=True,
            )
            model.fit(xp_fit, yf_fit, epochs=max(1, int(round(80 * epochs_scale))),
                      batch_size=64, verbose=0)
        base_fit_time = base_fit_timer.elapsed
        if detector_cache_key is not None:
            _SHARED_DETECTOR_CACHE[detector_cache_key] = (model, base_fit_time)
        if release_fit_after_train:
            _release_window_array(xp_fit)
            _release_window_array(yf_fit)
        if cached_scores is not None:
            scores = cached_scores
            eval_elapsed = 0.0
        else:
            print(f"[stage] Scoring {len(xp_eval)} evaluation windows...", flush=True)
            # Do NOT independently chunk decision_function: lagged latent features,
            # smoothing, and other sequence state must see the original full order.
            with Timer() as eval_timer:
                scores = np.asarray(model.decision_function(xp_eval, yf_eval), dtype=float)
            eval_elapsed = eval_timer.elapsed
        total_fit_time = cached_fit_time if cached_fit_time is not None else (base_fit_time + eval_elapsed)
    fixed_cal = getattr(model, "_fixed_calibration_scores", None)

    if cal_cache_path is not None and fixed_cal is not None:
        try:
            cal_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_cal = cal_cache_path.with_name(cal_cache_path.stem + "_tmp.npz")
            np.savez(tmp_cal, fixed_calibration_scores=np.asarray(fixed_cal, dtype=float))
            _retry_io(os.replace, tmp_cal, cal_cache_path)
        except Exception as exc:
            print(f"[warning] Could not write calibration cache {cal_cache_path.name}: {exc}", flush=True)

    if cache_path is not None and scores.size > 0 and np.isfinite(scores).all():
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_name(cache_path.stem + "_tmp.npz")
            save_kwargs = {"scores": scores, "fit_time": np.float64(total_fit_time)}
            if fixed_cal is not None:
                save_kwargs["fixed_calibration_scores"] = np.asarray(fixed_cal, dtype=float)
            np.savez(tmp_path, **save_kwargs)
            _retry_io(os.replace, tmp_path, cache_path)
        except Exception as exc:
            print(f"[warning] Could not write score cache {cache_path.name}: {exc}", flush=True)

    return model, scores, total_fit_time


def _legacy_rule_prediction(model, scores, rule, xp_eval, yf_eval, xp_cal, yf_cal, alpha):
    """Exact legacy branches, but expose any fallback in the output metadata."""
    path = rule
    fallback_reason = ""
    if rule == "rank":
        model.decision_rule = "rank"
        try:
            pred = model._rank_predict(scores)
        except Exception as exc:
            if OPTIONS.strict_decision_rules:
                raise
            fallback_reason = f"{type(exc).__name__}: {exc}"
            print(f"[fallback] rank -> model.predict: {fallback_reason}", flush=True)
            pred = model.predict(xp_eval, yf_eval)
            path = "rank:model.predict"
    elif rule == "fixed_threshold":
        model.decision_rule = "fixed_threshold"
        try:
            pred, _ = model._predict_fixed_threshold_from_scores(
                scores, alpha=alpha
            )
            path = "fixed_threshold"
        except Exception as exc:
            if OPTIONS.strict_decision_rules:
                raise
            fallback_reason = f"{type(exc).__name__}: {exc}"
            print(f"[fallback] {model.decision_rule} -> calibration quantile: {fallback_reason}", flush=True)
            cal_scores = np.asarray(model.decision_function(xp_cal, yf_cal), dtype=float)
            pred = (scores > quantile_threshold(cal_scores, alpha)).astype(int)
            path = "external_calibration_quantile_fallback"
    elif rule in ("threshold", "adaptive_threshold"):
        is_adaptive = rule == "adaptive_threshold"
        model.decision_rule = "adaptive_threshold" if is_adaptive else "adaptive_quantile_threshold"
        try:
            if is_adaptive:
                pred, _ = model._predict_adaptive_threshold_from_scores(
                    scores, alpha=alpha, min_history=5
                )
                path = "adaptive_threshold"
            else:
                pred, _ = model._predict_adaptive_quantile_threshold_from_scores(
                    scores, alpha=alpha, min_history=25, quantile_buffer=0.015
                )
                path = "adaptive_quantile_threshold"
        except Exception as exc:
            if OPTIONS.strict_decision_rules:
                raise
            fallback_reason = f"{type(exc).__name__}: {exc}"
            print(f"[fallback] {model.decision_rule} -> calibration quantile: {fallback_reason}", flush=True)
            cal_scores = np.asarray(model.decision_function(xp_cal, yf_cal), dtype=float)
            pred = (scores > quantile_threshold(cal_scores, alpha)).astype(int)
            path = "external_calibration_quantile_fallback"
    else:
        raise ValueError(f"Unknown decision rule: {rule}")
    return np.asarray(pred, dtype=int), path, fallback_reason


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _class_record(cls):
    path = inspect.getsourcefile(cls)
    return {
        "class": f"{cls.__module__}.{cls.__name__}",
        "source_file": str(Path(path).resolve()) if path else None,
        "source_sha256": _file_sha256(path) if path and Path(path).is_file() else None,
        "constructor_signature": str(inspect.signature(cls)),
        "fit_signature": str(inspect.signature(cls.fit)) if hasattr(cls, "fit") else None,
    }


def write_run_manifest(args, out, collection):
    """Reject resuming a CSV from a different method/configuration/script."""
    import sklearn
    parameters = vars(args).copy()
    # These select which jobs to run, not their fitted method or data.
    for key in ("out_dir", "include", "test_files", "reps", "protocol", "fail_fast"):
        parameters.pop(key, None)
    signature = {
        "script_sha256": _file_sha256(__file__),
        "parameters": parameters,
        "implementation": _class_record(MODEL_REGISTRY[OPTIONS.implementation])
            if OPTIONS.implementation in MODEL_REGISTRY else {"unavailable": OPTIONS.implementation},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": sklearn.__version__,
                     "tensorflow": tf.__version__ if tf is not None else None},
        "features": collection.feature_names,
        "dataset_files": [
            {"path": str(seg.path.resolve()), "size": seg.path.stat().st_size,
             "mtime_ns": seg.path.stat().st_mtime_ns, "rows": len(seg.X)}
            for seg in collection.train_segments + collection.test_segments
        ],
        "protocol_settings": {"epochs_before_scaling": 80, "batch_size": 64,
                              "fit_data": "Xp_fit/Yf_fit only",
                              "explicit_validation_split": None,
                              "quantile_buffer": 0.015, "quantile_min_history": 25,
                              "adaptive_min_history": 5},
    }
    path = out / "run_manifest.json"
    csv_path = out / "hai_all_replicates_checkpoint.csv"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved_sig = saved.get("signature", {})
        if isinstance(saved_sig, dict):
            saved_sig = {**saved_sig, "script_sha256": signature["script_sha256"]}
            saved_impl = saved_sig.get("implementation", {})
            if (
                isinstance(saved_impl, dict)
                and isinstance(signature.get("implementation"), dict)
            ):
                saved_sig["implementation"] = {
                    **saved_impl,
                    "source_sha256": signature["implementation"].get("source_sha256"),
                }
        if saved_sig != signature:
            raise ValueError(
                "Output directory belongs to a different script/configuration/environment. "
                "Use a NEW --out-dir to avoid mixing incomparable results."
            )
    elif csv_path.exists() and csv_path.stat().st_size:
        raise ValueError(
            "Existing checkpoint has no matching run manifest. Use a NEW --out-dir; "
            "old model labels do not establish comparable settings."
        )
    else:
        payload = {"signature": signature, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   "initial_arguments": vars(args),
                   "notes": ["Dataset signatures use path/size/mtime, not a full content hash.",
                             "No end-to-end GPU equivalence is implied by this manifest."]}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)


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


def make_windows(X, y, past_len, horizon):
    xp, yf, yw, indices = _build_windows_exact(
        [X], None if y is None else [y], past_len, horizon
    )
    return xp, yf, yw, indices[0]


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


def _fit_robust_moments(X_fit: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        mcd = MinCovDet(random_state=0).fit(X_fit)
        return mcd.location_, mcd.covariance_, mcd.precision_
    except ValueError:
        mean = np.mean(X_fit, axis=0)
        cov = LedoitWolf().fit(X_fit).covariance_
        return mean, cov, np.linalg.pinv(cov)


class RobustHotellingT2Chart:
    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.mean_: Optional[np.ndarray] = None
        self.precision_: Optional[np.ndarray] = None
        self.threshold_: Optional[float] = None

    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray,
            robust_moments: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None) -> "RobustHotellingT2Chart":
        if robust_moments is not None:
            self.mean_, _, self.precision_ = robust_moments
        else:
            self.mean_, _, self.precision_ = _fit_robust_moments(X_fit)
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

    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray,
            robust_moments: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None) -> "RobustPCASPEChart":
        if robust_moments is not None:
            self.mean_, cov, _ = robust_moments
        else:
            self.mean_, cov, _ = _fit_robust_moments(X_fit)
            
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
    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray,
            robust_moments: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None) -> "RobustMEWMAChart":
        if robust_moments is not None:
            self.mean_, cov_x, _ = robust_moments
        else:
            self.mean_, cov_x, _ = _fit_robust_moments(X_fit)
            
        cov_z = (self.lam / (2.0 - self.lam)) * cov_x
        self.precision_z_ = np.linalg.pinv(cov_z)
        self.threshold_ = quantile_threshold(self._scores(X_cal), self.alpha)
        return self


class RobustMCUSUMChart(MCUSUMChart):
    def fit(self, X_fit: np.ndarray, X_cal: np.ndarray,
            robust_moments: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None) -> "RobustMCUSUMChart":
        if robust_moments is not None:
            self.mean_, cov, _ = robust_moments
        else:
            self.mean_, cov, _ = _fit_robust_moments(X_fit)
            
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

_ROBUST_MOMENTS_CACHE: Dict[tuple, Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], float]] = {}
_FITTED_SPC_CACHE: Dict[tuple, Tuple[object, float]] = {}
_SHARED_DETECTOR_CACHE: Dict[tuple, Tuple[object, float]] = {}


def _clear_shared_detector_cache(keep_key: Optional[tuple] = None) -> None:
    for k in list(_SHARED_DETECTOR_CACHE.keys()):
        if keep_key is not None and k == keep_key:
            continue
        old_model, _ = _SHARED_DETECTOR_CACHE.pop(k)
        _release_detector(old_model)
    clear_backend()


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

    canonical = normalize_include([model_name])
    if len(canonical) == 1 and canonical[0] in _VARIANT_RULES:
        model, scores, _ = _fit_shared_temporal_detector(
            past_len, horizon, dim, Xp_fit, Yf_fit, Xp_eval, Yf_eval, epochs_scale
        )
        pred, _, _ = _legacy_rule_prediction(
            model, scores, _VARIANT_RULES[canonical[0]],
            Xp_eval, Yf_eval, Xp_cal, Yf_cal, alpha
        )
        return pred, scores
    if len(canonical) > 1 and model_name in ("CARESPM", "ReGENTAD"):
        raise ValueError("Use evaluate_hai_test_file for the shared multi-rule CARESPM run.")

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
            f"File '{path}' is a Git LFS pointer file. Please ensure actual CSV data files are present."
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


def make_windows_segments(segments, labels, past_len, horizon):
    return _build_windows_exact(segments, labels, past_len, horizon)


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
    n_fit_rows = int(sum(map(len, fit_raw)))
    n_cal_rows = int(sum(map(len, cal_raw)))
    scaler = fit_common_scaler(np.concatenate(fit_raw, axis=0))
    fit = [scaler.transform(x).astype(np.float32) for x in fit_raw]
    cal = [scaler.transform(x).astype(np.float32) for x in cal_raw]
    X_eval = scaler.transform(test_segment.X).astype(np.float32)
    y_eval_obs = test_segment.y.astype(int)

    include = normalize_include(include)
    only_carespm_variants = all(m in _VARIANT_RULES for m in include)
    only_spc_models = all(m in SPC_MODELS for m in include)
    require_fixed_cal = "CARESPM (fixed threshold)" in include
    safe_test_name = "".join(
        c if (c.isalnum() or c in ("-", "_", ".")) else "_"
        for c in test_segment.path.name
    )
    score_cache_path = (
        Path(OPTIONS.out_dir) / "_score_cache" / f"{protocol}__{safe_test_name}__seed{seed}__{OPTIONS.implementation}.npz"
        if OPTIONS.out_dir
        else None
    )
    cal_cache_path = (
        Path(OPTIONS.out_dir) / "_score_cache" / f"{protocol}__seed{seed}__{OPTIONS.implementation}__fixed_cal.npz"
        if OPTIONS.out_dir
        else None
    )
    spc_ref_key = (
        id(collection),
        protocol,
        seed,
        float(calibration_fraction),
        float(phase1_contamination) if protocol == "phase1_contaminated" else 0.0,
        contamination_mode,
        int(contamination_block_length),
    )
    detector_cache_key = (
        *spc_ref_key,
        int(past_len),
        int(horizon),
        float(epochs_scale),
        OPTIONS.implementation,
    )
    has_cached_detector = detector_cache_key in _SHARED_DETECTOR_CACHE
    has_cached_scores = _has_complete_score_cache(score_cache_path, cal_cache_path, require_fixed_cal)

    n_fit_windows = sum(len(x) - past_len - horizon + 1 for x in fit)
    n_cal_windows = sum(len(x) - past_len - horizon + 1 for x in cal)

    if only_spc_models or (only_carespm_variants and (has_cached_scores or has_cached_detector)):
        Xp_fit = Yf_fit = None
    else:
        Xp_fit, Yf_fit, _, _ = make_windows_segments(fit, None, past_len, horizon)

    if only_spc_models or only_carespm_variants:
        Xp_cal = Yf_cal = None
    else:
        Xp_cal, Yf_cal, _, _ = make_windows_segments(cal, None, past_len, horizon)

    if only_spc_models:
        Xp_eval = Yf_eval = None
        n_eval_w = len(X_eval) - past_len - horizon + 1
        label_view = np.lib.stride_tricks.sliding_window_view(y_eval_obs, horizon)[past_len:past_len + n_eval_w]
        y_eval_w = np.max(label_view, axis=1).astype(int)
        eval_end_idx = np.arange(past_len + horizon - 1, len(X_eval), dtype=int)
    else:
        Xp_eval, Yf_eval, y_eval_w, eval_idx_list = make_windows_segments(
            [X_eval], [y_eval_obs], past_len, horizon
        )
        eval_end_idx = eval_idx_list[0]
    dim = X_eval.shape[1]

    print(
        f"HAI {test_segment.path.name} | seed={seed} | {protocol} | "
        f"fit_windows={n_fit_windows} cal_windows={n_cal_windows} "
        f"eval_windows={len(y_eval_w)} p={dim}",
        flush=True,
    )

    if not any(m in SPC_MODELS for m in include):
        del clean_segments, ref_segments, fit_raw, cal_raw, X_eval
        if Xp_fit is not None or has_cached_scores or has_cached_detector:
            del fit
        if not only_carespm_variants:
            del cal
        gc.collect()
    carespm_cached = None
    X_fit_concat = None
    X_cal_concat = None
    model = None
    remaining_variants = sum(name in _VARIANT_RULES for name in include)
    try:
        for model_name in include:
            if model_name in SPC_MODELS:
                if protocol != "phase2_clean" and not model_name.startswith("Robust"):
                    continue
                gc.collect()
                try:
                    chart_key = (*spc_ref_key, model_name, float(alpha))
                    if chart_key in _FITTED_SPC_CACHE:
                        chart, fit_elapsed = _FITTED_SPC_CACHE[chart_key]
                    else:
                        if X_fit_concat is None:
                            X_fit_concat = np.concatenate(fit, axis=0)
                            X_cal_concat = np.concatenate(cal, axis=0)
                        is_robust_spc = model_name.startswith("Robust")
                        mcd_elapsed = 0.0
                        robust_moments = None
                        if is_robust_spc:
                            if spc_ref_key not in _ROBUST_MOMENTS_CACHE:
                                print(
                                    f"[stage] Fitting MinCovDet on {len(X_fit_concat)}x{dim} reference matrix...",
                                    flush=True,
                                )
                                with Timer() as mcd_timer:
                                    robust_moments = _fit_robust_moments(X_fit_concat)
                                _ROBUST_MOMENTS_CACHE[spc_ref_key] = (robust_moments, mcd_timer.elapsed)
                            robust_moments, mcd_elapsed = _ROBUST_MOMENTS_CACHE[spc_ref_key]
                        print(f"[stage] Fitting {model_name}...", flush=True)
                        with Timer() as fit_timer:
                            chart = SPC_MODELS[model_name](alpha=alpha)
                            if is_robust_spc:
                                chart.fit(X_fit_concat, X_cal_concat, robust_moments=robust_moments)
                            else:
                                chart.fit(X_fit_concat, X_cal_concat)
                        fit_elapsed = mcd_elapsed + fit_timer.elapsed
                        _FITTED_SPC_CACHE[chart_key] = (chart, fit_elapsed)

                    with Timer() as eval_timer:
                        scores_obs = chart.decision_function(X_eval)
                        pred_obs = (scores_obs > chart.threshold_).astype(int)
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
                        "Runtime": fit_elapsed + eval_timer.elapsed,
                        "PastLen": past_len,
                        "Horizon": horizon,
                        "Alpha": alpha,
                        "Phase1Contamination": phase1_contamination if protocol == "phase1_contaminated" else 0.0,
                        "ObservedPhase1Contamination": observed_contam,
                        "NFeatures": dim,
                        "NFitRows": n_fit_rows,
                        "NCalibrationRows": n_cal_rows,
                        "NEvalWindows": len(y_eval_w),
                        "AttackRate": float(np.mean(y_eval_w)),
                        "Implementation": type(chart).__name__,
                        "DecisionPath": "chart.predict",
                        "FallbackReason": "",
                        "ModelAlpha": alpha,
                        "RequestedEpochs": np.nan,
                        "TrainingBatchSize": np.nan,
                    }
                    yield row
                except Exception as exc:
                    print(f"[failed] {model_name} {test_segment.path.name}: {exc}", flush=True)
                    if OPTIONS.fail_fast:
                        raise
                continue


            if model_name in _VARIANT_RULES:
                try:
                    if carespm_cached is None:
                        if (
                            Xp_fit is None
                            and detector_cache_key not in _SHARED_DETECTOR_CACHE
                            and not _has_complete_score_cache(score_cache_path, cal_cache_path, require_fixed_cal)
                        ):
                            Xp_fit, Yf_fit, _, _ = make_windows_segments(fit, None, past_len, horizon)
                        carespm_cached = _fit_shared_temporal_detector(
                            past_len, horizon, dim, Xp_fit, Yf_fit,
                            Xp_eval, Yf_eval, epochs_scale,
                            cache_path=score_cache_path,
                            cal_cache_path=cal_cache_path,
                            detector_cache_key=detector_cache_key,
                            require_fixed_calibration=require_fixed_cal,
                            release_fit_after_train=only_carespm_variants,
                        )
                        if only_carespm_variants:
                            Xp_fit = Yf_fit = None
                            _release_window_array(Xp_eval)
                            _release_window_array(Yf_eval)
                            Xp_eval = Yf_eval = None
                    model, scores, fit_time = carespm_cached
                    with Timer() as pred_timer:
                        pred, decision_path, fallback_reason = _legacy_rule_prediction(
                            model, scores, _VARIANT_RULES[model_name],
                            Xp_eval, Yf_eval, Xp_cal, Yf_cal, alpha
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
                        # Matches the old per-variant accounting; shared fit time
                        # is included in each row, not incremental wall-clock time.
                        "Runtime": fit_time + pred_timer.elapsed,
                        "PastLen": past_len,
                        "Horizon": horizon,
                        "Alpha": alpha,
                        "Phase1Contamination": phase1_contamination if protocol == "phase1_contaminated" else 0.0,
                        "ObservedPhase1Contamination": observed_contam,
                        "NFeatures": dim,
                        "NFitRows": n_fit_rows,
                        "NCalibrationRows": n_cal_rows,
                        "NEvalWindows": len(y_eval_w),
                        "AttackRate": float(np.mean(y_eval_w)),
                        "Implementation": f"{type(model).__module__}.{type(model).__name__}",
                        "DecisionPath": decision_path,
                        "FallbackReason": fallback_reason,
                        "ModelAlpha": getattr(model, "alpha", np.nan),
                        "RequestedEpochs": max(1, int(round(80 * epochs_scale))),
                        "TrainingBatchSize": 64,
                    }
                    yield row
                except Exception as exc:
                    print(f"[failed] {model_name} {test_segment.path.name}: {exc}", flush=True)
                    if OPTIONS.fail_fast:
                        raise
                finally:
                    remaining_variants -= 1
                    if remaining_variants == 0:
                        carespm_cached = None
                        model = None
                        scores = None
                        gc.collect()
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
                    "NFitRows": n_fit_rows,
                    "NCalibrationRows": n_cal_rows,
                    "NEvalWindows": len(y_eval_w),
                    "AttackRate": float(np.mean(y_eval_w)),
                    "Implementation": model_name,
                    "DecisionPath": "competitor_runner",
                    "FallbackReason": "",
                    "ModelAlpha": np.nan,
                    "RequestedEpochs": np.nan,
                    "TrainingBatchSize": np.nan,
                }
                yield row
            except Exception as exc:
                print(f"[failed] {model_name} {test_segment.path.name}: {exc}", flush=True)
                if OPTIONS.fail_fast:
                    raise

    finally:
        if model is not None and detector_cache_key not in _SHARED_DETECTOR_CACHE:
            _release_detector(model)
        carespm_cached = None
        model = None
        gc.collect()


# -----------------------------------------------------------------------------
# Checkpointed execution
# -----------------------------------------------------------------------------
def _retry_io(func, *args, retries: int = 20, base_delay: float = 0.5, **kwargs):
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            return func(*args, **kwargs)
        except (PermissionError, OSError, pd.errors.EmptyDataError) as exc:
            last_exc = exc
            wait = min(5.0, base_delay * attempt)
            print(
                f"[io-retry {attempt}/{retries}] Waiting {wait:.1f}s for file lock: {exc}",
                flush=True,
            )
            time.sleep(wait)
    raise last_exc


def completed_keys(path: Path) -> set:
    if not path.exists():
        return set()
    try:
        df = _retry_io(pd.read_csv, path)
        return set(zip(df["Protocol"], df["TestFile"], df["Seed"], df["Model"]))
    except Exception:
        return set()


def append_row(path: Path, row: Dict[str, object]) -> None:
    def _write_once() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame([row])
        has_header = path.exists() and path.stat().st_size > 0
        if has_header:
            header = list(pd.read_csv(path, nrows=0).columns)
            if set(header) != set(frame.columns):
                raise ValueError("Result schema mismatch; use a fresh output directory.")
            frame = frame.reindex(columns=header)
        frame.to_csv(path, mode="a", header=not has_header, index=False)

    _retry_io(_write_once)


def summarize_results(results_path: Path, summary_path: Path) -> None:
    if not results_path.exists():
        return

    def _summarize_once() -> None:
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

    try:
        _retry_io(_summarize_once)
    except Exception as exc:
        print(f"[warning] Could not update summary CSV right now: {exc}", flush=True)


def run_benchmark(args: argparse.Namespace) -> None:
    global OPTIONS
    OPTIONS = RunOptions(
        implementation=args.implementation,
        input_placement=args.input_placement,
        cpu_input_min_mib=args.cpu_input_min_mib,
        window_storage=args.window_storage,
        scratch_dir=args.scratch_dir,
        strict_decision_rules=args.strict_decision_rules,
        fail_fast=args.fail_fast,
        out_dir=args.out_dir,
    )
    if not np.isfinite(args.epochs_scale) or args.epochs_scale <= 0:
        raise ValueError("--epochs-scale must be positive and finite.")
    if not np.isfinite(args.cpu_input_min_mib) or args.cpu_input_min_mib < 0:
        raise ValueError("--cpu-input-min-mib must be nonnegative and finite.")
    if args.reps < 1 or args.past_len < 1 or args.horizon < 1 or args.stride < 1:
        raise ValueError("reps, past-len, horizon, and stride must be positive.")
    effective_include = normalize_include(args.include)
    MODEL_REGISTRY.update(optional_imports())
    if any(m in _VARIANT_RULES for m in effective_include):
        cls = _require_model(args.implementation)
        print(f"[implementation] {_class_record(cls)}", flush=True)
        print(
            f"[protocol] epochs={max(1, int(round(80 * args.epochs_scale)))}, "
            "batch_size=64; fit windows only; detector defaults preserved. "
            "'threshold' = adaptive_quantile_threshold (buffer=0.015).",
            flush=True,
        )
    print(f"[memory] window_storage={args.window_storage}, input_placement={args.input_placement}", flush=True)
    if tf is not None:
        print(f"[tensorflow] version={tf.__version__}; GPUs={tf.config.list_physical_devices('GPU')}", flush=True)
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
    out.mkdir(parents=True, exist_ok=True)
    write_run_manifest(args, out, collection)
    results_path = out / "hai_all_replicates_checkpoint.csv"
    summary_path = out / "hai_summary.csv"
    done = completed_keys(results_path)
    selected_tests = collection.test_segments
    if args.test_files:
        wanted = set(args.test_files)
        selected_tests = [s for s in selected_tests if s.path.name in wanted or str(s.path) in wanted]
        if not selected_tests:
            raise ValueError("--test-files did not match any discovered HAI test CSVs.")

    with large_numpy_inputs_on_cpu(args.input_placement, args.cpu_input_min_mib):
        for protocol in protocols:
            for segment in selected_tests:
                for seed in range(args.reps):
                    pending = [
                        m for m in effective_include
                        if (protocol, segment.path.name, seed, m) not in done
                        and not (protocol == "phase1_contaminated" and m in SPC_MODELS and not m.startswith("Robust"))
                    ]
                    if not pending:
                        print(f"[skip] {protocol} {segment.path.name} seed={seed}", flush=True)
                        continue
                    # Maps are closed only after the generator has completed.
                    with WindowStore(args.window_storage, args.scratch_dir):
                        generator = evaluate_hai_test_file(
                            collection, segment, seed, protocol, pending,
                            args.past_len, args.horizon, args.alpha,
                            args.calibration_fraction, args.phase1_contamination,
                            args.contamination_mode, args.contamination_block_length,
                            args.epochs_scale,
                        )
                        try:
                            for row in generator:
                                append_row(results_path, row)
                                done.add((row["Protocol"], row["TestFile"], row["Seed"], row["Model"]))
                                summarize_results(results_path, summary_path)
                                print(
                                    f"[saved] {row['Protocol']} {row['TestFile']} seed={row['Seed']} "
                                    f"{row['Model']} F1={row['F1']:.4f} AUROC={row['AUROC']:.4f}",
                                    flush=True,
                                )
                        finally:
                            generator.close()
                            del generator
                            gc.collect()
            _clear_shared_detector_cache()
    summarize_results(results_path, summary_path)
    print(f"\nResults: {results_path}\nSummary: {summary_path}", flush=True)


def parse_args() -> argparse.Namespace:
    defaults = [
        "CARESPM (rank)", "CARESPM (threshold)",
        "CARESPM (adaptive threshold)", "CARESPM (fixed threshold)",
        "OLS", "RRR", "GARCH", "TranAD", "DAGMM",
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
    p.add_argument("--out-dir", default="hai_results_memory_only")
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
    p.add_argument("--cpu", action="store_true", help="Force CPU execution to avoid GPU out-of-memory.")
    p.add_argument("--implementation", choices=["CARESPM", "ReGENTAD"], default="CARESPM",
                   help="Select actual detector class. ReGENTAD reproduces the old benchmark's import.")
    p.add_argument("--input-placement", choices=["cpu", "default"], default="cpu",
                   help="Place large NumPy eager constants on CPU; 'default' disables the private compatibility hook.")
    p.add_argument("--cpu-input-min-mib", type=float, default=64.0,
                   help="Minimum NumPy array size for CPU constant placement; not a batch size.")
    p.add_argument("--window-storage", choices=["ram", "memmap"], default="ram",
                   help="Preallocated window storage. memmap uses temporary local disk, not reduced precision.")
    p.add_argument("--scratch-dir", default=None,
                   help="Local scratch folder for --window-storage memmap (not a network/Drive mount).")
    p.add_argument("--strict-decision-rules", action="store_true",
                   help="Fail rather than using a legacy decision-rule fallback. Default preserves old fallbacks.")
    p.add_argument("--fail-fast", action="store_true",
                   help="Raise the original exception on a failed experiment instead of continuing.")
    p.add_argument("--include", nargs="+", default=defaults)
    return p.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())


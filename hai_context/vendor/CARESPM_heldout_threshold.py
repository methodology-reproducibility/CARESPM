"""
Self-contained CARESPM implementation with Phase-I reference refinement and
optional post-alert context-augmented interpretation.

The target-conditioned refinement branch has been removed. Forecast-based
monitoring now uses only the genuine first-pass forecast produced from the past
input window. The public ``loss_w_y1``/``loss_w_y2`` arguments are retained for
backward compatibility; their sum is used as the single forecast-loss weight.
"""

import json
import math
import numpy as np
import pandas as pd
import tensorflow as tf
try:
    _gpus = tf.config.list_physical_devices('GPU')
    for _gpu in _gpus:
        tf.config.experimental.set_memory_growth(_gpu, True)
except Exception:
    pass
from tensorflow.keras import layers, Model, optimizers
from sklearn.neighbors import NearestNeighbors
from sklearn.covariance import LedoitWolf
import os
import time
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Tuple
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

try:
    from openai import OpenAI as _OpenAIClient
except ImportError:
    _OpenAIClient = None

try:
    from groq import Groq as _GroqClient
except ImportError:
    _GroqClient = None

# ============================================================
# Confirmatory CARESPM configuration
# ============================================================
# ``arch_005`` was the strongest completed architecture in the sensitivity
# study. The remaining detector, loss, purification, smoothing, and score
# settings retain the prespecified values because their one-factor-at-a-time
# alternatives produced only negligible or inconsistent changes. Combining
# marginally favorable levels was not tested and is therefore not done here.
CARESPM_CONFIRMATORY_CONFIG = {
    "architecture": {
        "d_model": 64,
        "num_heads": 4,
        "ff_dim": 128,
        "lstm_units": 16,
        "dropout": 0.1,
        "lr": 1e-3,
    },
    "loss_weights": {
        "forecast": 1.0,
        "reconstruction": 0.5,
        "latent_l2": 0.0,
    },
    "detector": {
        "alpha": 0.05,
        "n_neighbors": 20,
        "dyn_lag": 5,
        "smooth_span": 5,
        "purify_q": 0.97,
        "purify_max_remove": 0.30,
        "purify_iters": 1,
        "rank_top_frac": 0.052,
    },
    "score_weights": {
        "err": 0.6,
        "recon": 1.2,
        "knn": 0.2,
        "dyn": 0.2,
        "regime": 0.7,
        "vol": 0.6,
    },
}

# ============================================================
# CARESPM: Context-Augmented, Reference-Refined Statistical Process Monitoring
# ============================================================

# -----------------------------
# Positional encoding + transformer encoder
# -----------------------------
class PositionalEncoding(layers.Layer):
    def __init__(self, max_len, d_model):
        super().__init__()
        pos = np.arange(max_len)[:, None]
        i = np.arange(d_model)[None, :]
        angle_rates = 1 / np.power(10000, (2 * (i // 2)) / d_model)
        angle = pos * angle_rates
        pe = np.zeros((max_len, d_model))
        pe[:, 0::2] = np.sin(angle[:, 0::2])
        pe[:, 1::2] = np.cos(angle[:, 1::2])
        self.pe = tf.constant(pe, dtype=tf.float32)

    def call(self, x):
        return x + self.pe[: tf.shape(x)[1]]


class TransformerEncoder(layers.Layer):
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.ff = tf.keras.Sequential(
            [layers.Dense(ff_dim, activation="relu"), layers.Dense(d_model)]
        )
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)
        self.do1 = layers.Dropout(dropout)
        self.do2 = layers.Dropout(dropout)

    def call(self, x, training=False):
        att = self.attn(x, x)
        att = self.do1(att, training=training)
        out1 = self.ln1(x + att)
        ff = self.ff(out1)
        ff = self.do2(ff, training=training)
        return self.ln2(out1 + ff)

class _CARESPM_Sequence(tf.keras.utils.Sequence):
    def __init__(self, X, Y, batch_size, row_indices=None):
        super().__init__()
        self.X = X
        self.Y = Y
        self.batch_size = batch_size
        self.row_indices = None if row_indices is None else np.asarray(row_indices, dtype=int)
        n = len(X) if self.row_indices is None else len(self.row_indices)
        self.indices = np.arange(n)
        np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, idx):
        b = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        if self.row_indices is not None:
            b = self.row_indices[b]
        bx = np.array(self.X[b], dtype=np.float32, copy=True)
        by = np.array(self.Y[b], dtype=np.float32, copy=True)
        return bx, {"target": by, "recon": bx}

    def on_epoch_end(self):
        np.random.shuffle(self.indices)


# -----------------------------
# Backbone network (Transformer + BiLSTM)
# Single-pass forecast + reconstruction
# -----------------------------
class CARESPM_Backbone(Model):
    def __init__(
        self,
        past_len,
        horizon,
        n_features,
        d_model=64,
        num_heads=4,
        ff_dim=128,
        lstm_units=16,
        dropout=0.1,
        loss_w_y1=0.2,
        loss_w_y2=0.8,
        loss_w_recon=0.5,
        latent_l2=0.0,
    ):
        super().__init__()
        self.past_len = int(past_len)
        self.horizon = int(horizon)
        self.n_features = int(n_features)

        # ``loss_w_y1`` and ``loss_w_y2`` are legacy public arguments kept
        # so existing experiment scripts continue to run unchanged. With the
        # refinement branch removed, their sum is the single forecast weight.
        self.loss_w_y1 = float(loss_w_y1)
        self.loss_w_y2 = float(loss_w_y2)
        self.loss_w_forecast = self.loss_w_y1 + self.loss_w_y2
        self.loss_w_recon = float(loss_w_recon)
        self.latent_l2 = float(latent_l2)

        self.ln_in = layers.LayerNormalization(epsilon=1e-6)
        self.conv1 = layers.Conv1D(64, 3, padding="same", activation="relu")
        self.conv2 = layers.Conv1D(64, 3, padding="same", activation="relu")
        self.to_d = layers.Dense(d_model)

        self.pe = PositionalEncoding(self.past_len, d_model)
        self.trans = TransformerEncoder(d_model, num_heads, ff_dim, dropout=dropout)
        self.pool_t = layers.GlobalAveragePooling1D()

        self.lstm = layers.Bidirectional(
            layers.LSTM(lstm_units, return_sequences=True, dropout=dropout)
        )
        self.pool_l = layers.GlobalAveragePooling1D()

        self.concat = layers.Concatenate()
        self.dense_z = layers.Dense(ff_dim, activation="relu")
        self.z_drop = layers.Dropout(dropout)

        self.head_y1 = layers.Dense(self.horizon * self.n_features)
        self.head_recon = layers.Dense(self.past_len * self.n_features)

        self.reshape_y = layers.Reshape((self.horizon, self.n_features))
        self.reshape_x = layers.Reshape((self.past_len, self.n_features))

        self.loss_tracker = tf.keras.metrics.Mean(name="loss")

    @property
    def metrics(self):
        return [self.loss_tracker]

    def set_loss_weights(self, w_y1, w_y2, w_recon, latent_l2=None):
        """Set loss weights while preserving the legacy public signature.

        The refinement branch no longer exists. ``w_y1`` and ``w_y2`` are
        therefore combined into one forecast-loss weight so that existing
        configurations such as ``0.2 + 0.8`` retain a total forecast weight of
        ``1.0``.
        """
        self.loss_w_y1 = float(w_y1)
        self.loss_w_y2 = float(w_y2)
        self.loss_w_forecast = self.loss_w_y1 + self.loss_w_y2
        self.loss_w_recon = float(w_recon)
        if latent_l2 is not None:
            self.latent_l2 = float(latent_l2)

    def encode(self, x, training=False):
        x = self.ln_in(x)
        x = self.conv1(x)
        x = self.conv2(x)
        xd = self.to_d(x)

        xt = self.pe(xd)
        xt = self.trans(xt, training=training)
        ht = self.pool_t(xt)

        xl = self.lstm(xd, training=training)
        hl = self.pool_l(xl)

        z = self.concat([ht, hl])
        z = self.dense_z(z)
        z = self.z_drop(z, training=training)

        if self.latent_l2 > 0:
            self.add_loss(self.latent_l2 * tf.reduce_mean(tf.square(z)))

        return z

    def call(self, x, training=False):
        z = self.encode(x, training=training)
        y1 = self.reshape_y(self.head_y1(z))
        rec = self.reshape_x(self.head_recon(z))
        return y1, rec, z

    def train_step(self, data):
        x, targets = data
        y_true = targets["target"]
        x_true = targets["recon"]

        with tf.GradientTape() as tape:
            y1, rec, z = self(x, training=True)

            forecast_loss = tf.reduce_mean(tf.square(y_true - y1))
            recon_loss = tf.reduce_mean(tf.square(x_true - rec))

            loss = (
                self.loss_w_forecast * forecast_loss
                + self.loss_w_recon * recon_loss
            )
            if self.losses:
                loss += tf.add_n(self.losses)

        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}


# ============================================================
# Main Detector Class
# ============================================================
class CARESPM:
    """
    Context-Augmented, Reference-Refined Statistical Process Monitoring for
    high-dimensional time series, with an optional retrospective rank-based
    decision rule.

    This file preserves the original public detector interface as closely as
    possible while removing the target-conditioned refinement branch. Optional
    semantic interpretation remains a post-alert operation and does not alter
    detector scores or decisions.
    """

    def __init__(
        self,
        past_len,
        horizon,
        n_features,

        # backbone architecture
        d_model=64,
        num_heads=4,
        ff_dim=128,
        lstm_units=16,
        dropout=0.1,

        # optimizer
        lr=1e-3,

        # loss weights (legacy y1/y2 names retained for compatibility;
        # their sum is used as the single forecast-loss weight)
        loss_w_y1=0.2,
        loss_w_y2=0.8,
        loss_w_recon=0.5,
        latent_l2=0.0,

        # ensemble parts + smoothing
        alpha=0.05,
        n_neighbors=20,
        dyn_lag=5,
        smooth_span=5,

        # scoring weights 
        weights=None,
        ndt_mode="static",         # "static" | "adaptive" | "hybrid"
        window_size=200,
        lag=10,
        sensitivity=1.25,

        # persistence filter (for threshold modes)
        min_duration=2,

        # Retrospective rank/top-fraction prediction
        #   - If decision_rule="rank", predict flags the top `rank_top_frac` of windows as anomalies.
        #   - If rank_top_frac="auto": uses alpha (i.e., alpha=0.05 -> top 5%).
        #   - If rank_use_smoothed=True: uses smoothed scores for ranking (default).
        rank_top_frac=0.052,
        rank_min_duration=1,
        rank_dilate=0,

        # regime latch 
        flag_persistent_regime=False,
        regime_quantile=0.995,
        regime_confirm_len=5,
        regime_persist_max=50,

        random_state=42,
        decision_rule="rank",
        groq_api_key=None,
        api_key=None,
        llm_client=None,
        llm_provider="groq",
        llm_enabled=True,
        llm_model="llama-3.3-70b-versatile",
        default_context_text="",
        llm_only_flagged_default=True,
        llm_max_output_tokens=500,
        llm_temperature=0.2,
        llm_base_url=None,
    ):
        self.past_len = int(past_len)
        self.horizon = int(horizon)
        self.n_features = int(n_features)

        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.ff_dim = int(ff_dim)
        self.lstm_units = int(lstm_units)
        self.dropout = float(dropout)

        self.lr = float(lr)

        self.loss_w_y1 = float(loss_w_y1)
        self.loss_w_y2 = float(loss_w_y2)
        self.loss_w_forecast = self.loss_w_y1 + self.loss_w_y2
        self.loss_w_recon = float(loss_w_recon)
        self.latent_l2 = float(latent_l2)

        self.alpha = float(alpha)
        self.n_neighbors = int(n_neighbors)
        self.dyn_lag = int(dyn_lag)
        self.smooth_span = int(smooth_span)

        self.ndt_mode = str(ndt_mode)
        self.window_size = int(window_size)
        self.lag = int(lag)
        self.sensitivity = float(sensitivity)
        self.min_duration = int(min_duration)

        self.rank_top_frac = rank_top_frac  # "auto" or float in (0,1)
        self.rank_min_duration = int(rank_min_duration)
        self.rank_dilate = int(rank_dilate)

        self.flag_persistent_regime = flag_persistent_regime
        self.regime_quantile = float(regime_quantile)
        self.regime_confirm_len = int(regime_confirm_len)
        self.regime_persist_max = None if regime_persist_max is None else int(regime_persist_max)

        self.random_state = int(random_state)
        self.decision_rule = str(decision_rule).lower()

        if self.decision_rule not in {"rank", "adaptive_threshold", "adaptive_quantile_threshold", "fixed_threshold", "heldout_fixed_threshold"}:
            raise ValueError(
                "decision_rule must be one of: 'rank', 'adaptive_threshold', "
                "'adaptive_quantile_threshold', 'fixed_threshold', 'heldout_fixed_threshold'."
            )

        if weights is None:
            weights = {
                "err": 0.6,
                "recon": 1.2,
                "knn": 0.2,
                "dyn": 0.2,
                "regime": 0.7,
                "vol": 0.6,
            }
        self.weights = dict(weights)

        # learned
        self.network = None
        self.nn = None
        self.stats = {}
        self.thresh_static = None
        self.z_threshold = None
        # Separate reference for the opt-in fixed empirical-quantile rule.
        # The existing conservative thresh_static calculation is unchanged.
        self._fixed_calibration_scores = None
        self._heldout_calibration_scores = None
        self._heldout_calibration_metadata = {}
        self._z_mu = None
        self._z_inv_cov = None

        # Optional LLM interpretation settings. Numeric fit/predict behavior is
        # unchanged unless the LLM-specific methods are called.
        self.groq_api_key = groq_api_key
        self.api_key = api_key
        self.llm_client = llm_client
        self.llm_provider = str(llm_provider).lower()
        self.llm_enabled = bool(llm_enabled)
        self.llm_model = str(llm_model)
        self.default_context_text = str(default_context_text or "")
        self.llm_only_flagged_default = bool(llm_only_flagged_default)
        self.llm_max_output_tokens = int(llm_max_output_tokens)
        self.llm_temperature = float(llm_temperature)
        self.llm_base_url = llm_base_url
        self._llm_client = None
        self._llm_client_kind = None
        self._llm_api_key = None
        self._init_llm_client()

    def get_configuration(self) -> Dict[str, Any]:
        """Return the active CARESPM architecture and detector settings."""
        return {
            "method": "CARESPM",
            "full_name": (
                "Context-Augmented, Reference-Refined Statistical Process "
                "Monitoring for High-Dimensional Time Series"
            ),
            "architecture": {
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "ff_dim": self.ff_dim,
                "lstm_units": self.lstm_units,
                "dropout": self.dropout,
                "lr": self.lr,
            },
            "loss_weights": {
                "forecast": self.loss_w_forecast,
                "reconstruction": self.loss_w_recon,
                "latent_l2": self.latent_l2,
            },
            "detector": {
                "alpha": self.alpha,
                "n_neighbors": self.n_neighbors,
                "dyn_lag": self.dyn_lag,
                "smooth_span": self.smooth_span,
                "decision_rule": self.decision_rule,
                "rank_top_frac": self.rank_top_frac,
            },
            "score_weights": dict(self.weights),
        }

    # -----------------------------
    # Build / reset model
    # -----------------------------
    def _build_network(self):
        net = CARESPM_Backbone(
            past_len=self.past_len,
            horizon=self.horizon,
            n_features=self.n_features,
            d_model=self.d_model,
            num_heads=self.num_heads,
            ff_dim=self.ff_dim,
            lstm_units=self.lstm_units,
            dropout=self.dropout,
            loss_w_y1=self.loss_w_y1,
            loss_w_y2=self.loss_w_y2,
            loss_w_recon=self.loss_w_recon,
            latent_l2=self.latent_l2,
        )
        net.compile(optimizer=optimizers.Adam(self.lr))
        return net

    @staticmethod
    def _ewma(scores, span):
        if span is None or span <= 1:
            return np.asarray(scores)
        return pd.Series(scores).ewm(span=int(span), adjust=False).mean().values

    @staticmethod
    def _run_length_filter(mask, min_len):
        mask = np.asarray(mask).astype(bool)
        if min_len <= 1:
            return mask.astype(int)
        out = np.zeros_like(mask, dtype=int)
        i = 0
        while i < len(mask):
            if mask[i]:
                j = i
                while j < len(mask) and mask[j]:
                    j += 1
                if (j - i) >= min_len:
                    out[i:j] = 1
                i = j
            else:
                i += 1
        return out

    @staticmethod
    def _dilate_mask(mask, k):
        mask = np.asarray(mask).astype(bool)
        if k <= 0 or mask.size == 0:
            return mask
        out = mask.copy()
        idx = np.where(mask)[0]
        for i in idx:
            lo = max(0, i - k)
            hi = min(len(mask), i + k + 1)
            out[lo:hi] = True
        return out

    def _latent_residual_dynamics(self, Z):
        out = np.zeros(len(Z), dtype=float)
        L = int(self.dyn_lag)
        if len(Z) <= L:
            return out
        for t in range(L, len(Z)):
            out[t] = np.sum((Z[t] - Z[t - L : t].mean(axis=0)) ** 2)
        out[:L] = out[L]
        return out

    def _regime_score(self, Z):
        if self._z_mu is None:
            return np.zeros(len(Z), dtype=float)
        delta = Z - self._z_mu
        return np.sqrt(np.einsum("nj,jk,nk->n", delta, self._z_inv_cov, delta))

    @staticmethod
    def _iqr_fit(v):
        q25, q50, q75 = np.quantile(v, [0.25, 0.5, 0.75])
        iqr = max(float(q75 - q25), 1e-6)
        return float(q50), float(iqr)

    @staticmethod
    def _iqr_norm(v, med, iqr):
        iqr = max(float(iqr), 1e-6)
        return np.abs((v - med) / iqr)

    def make_windows(self, series, point_labels=None):
        series = np.asarray(series, dtype=np.float32)
        if series.ndim == 1:
            series = series[:, None]
        if series.ndim != 2:
            raise ValueError("series must have shape (T, n_features) or (T,).")
        if series.shape[1] != self.n_features:
            raise ValueError(
                f"series has n_features={series.shape[1]}, expected {self.n_features}."
            )
        if len(series) < (self.past_len + self.horizon):
            raise ValueError(
                "series is too short for the configured past_len and horizon."
            )

        if point_labels is not None:
            point_labels = np.asarray(point_labels)
            if point_labels.ndim != 1:
                raise ValueError("point_labels must be 1D.")
            if len(point_labels) != len(series):
                raise ValueError("point_labels must have the same length as series.")

        X, Y = [], []
        window_labels = []
        end_indices = []

        for t in range(self.past_len, len(series) - self.horizon + 1):
            X.append(series[t - self.past_len : t])
            Y.append(series[t : t + self.horizon])
            if point_labels is not None:
                window_labels.append(int(np.max(point_labels[t : t + self.horizon]) > 0))
                end_indices.append(t + self.horizon - 1)

        X = np.asarray(X, dtype=np.float32)
        Y = np.asarray(Y, dtype=np.float32)

        if point_labels is None:
            return X, Y

        return (
            X,
            Y,
            np.asarray(window_labels, dtype=int),
            np.asarray(end_indices, dtype=int),
        )

    def _coerce_window_data(self, data, point_labels=None):
        if isinstance(data, (tuple, list)):
            if len(data) != 2:
                raise ValueError("Windowed data must be provided as (X, Y).")
            X = np.asarray(data[0], dtype=np.float32)
            Y = np.asarray(data[1], dtype=np.float32)
            if X.ndim != 3 or Y.ndim != 3:
                raise ValueError("Windowed X and Y must both be 3D.")
            if X.shape[0] != Y.shape[0]:
                raise ValueError("Windowed X and Y must have the same number of samples.")
            return X, Y, None, None

        windows = self.make_windows(data, point_labels=point_labels)
        if point_labels is None:
            X, Y = windows
            return X, Y, None, None
        return windows

    # -----------------------------
    # Helpers for memory-efficient operation
    # -----------------------------
    @staticmethod
    def _make_infer_fn(model):
        spec = tf.TensorSpec(shape=(None, model.past_len, model.n_features), dtype=tf.float32)

        @tf.function(input_signature=[spec])
        def _infer(x):
            return model(x, training=False)

        return _infer

    @staticmethod
    def _release_tf_model(net):
        if net is None:
            return
        for attr in ("history", "train_function", "test_function", "predict_function"):
            try:
                if hasattr(net, attr):
                    setattr(net, attr, None)
            except Exception:
                pass

    @staticmethod
    def _knn_mean_dist_in_chunks(nn, Z, chunk_size=4096):
        n = len(Z)
        out = np.empty(n, dtype=np.float64)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            out[start:end] = nn.kneighbors(Z[start:end])[0].mean(axis=1)
        return out

    @staticmethod
    def _predict_in_chunks(model, X, batch_size=256, chunk_size=4096):
        n = len(X)
        bs = max(1, int(batch_size))
        infer_fn = CARESPM._make_infer_fn(model)
        y1_out, xr_out, z_out = None, None, None
        for start in range(0, n, bs):
            end = min(start + bs, n)
            x_b = np.array(X[start:end], dtype=np.float32, copy=True)
            y1_t, xr_t, z_t = infer_fn(x_b)
            y1_sub, xr_sub, z_sub = y1_t.numpy(), xr_t.numpy(), z_t.numpy()
            if y1_out is None:
                y1_out = np.empty((n,) + y1_sub.shape[1:], dtype=y1_sub.dtype)
                xr_out = np.empty((n,) + xr_sub.shape[1:], dtype=xr_sub.dtype)
                z_out = np.empty((n,) + z_sub.shape[1:], dtype=z_sub.dtype)
            y1_out[start:end] = y1_sub
            xr_out[start:end] = xr_sub
            z_out[start:end] = z_sub
        del infer_fn
        return y1_out, xr_out, z_out

    @staticmethod
    def _predict_stats_and_z_in_chunks(model, X, Y, batch_size=256, chunk_size=4096):
        n = len(X)
        bs = max(1, int(batch_size))
        infer_fn = CARESPM._make_infer_fn(model)
        err_mse = np.empty(n, dtype=np.float32)
        recon_err = np.empty(n, dtype=np.float32)
        vol_std = np.empty(n, dtype=np.float32)
        z_out = None
        for start in range(0, n, bs):
            end = min(start + bs, n)
            x_b = np.array(X[start:end], dtype=np.float32, copy=True)
            y_b = np.array(Y[start:end], dtype=np.float32, copy=True)
            y1_t, xr_t, z_t = infer_fn(x_b)
            y1_sub, xr_sub, z_sub = y1_t.numpy(), xr_t.numpy(), z_t.numpy()
            if z_out is None:
                z_out = np.empty((n,) + z_sub.shape[1:], dtype=z_sub.dtype)
            z_out[start:end] = z_sub
            resid_sub = y_b - y1_sub
            err_mse[start:end] = np.mean(resid_sub ** 2, axis=(1, 2))
            recon_err[start:end] = np.mean((x_b - xr_sub) ** 2, axis=(1, 2))
            vol_std[start:end] = np.std(resid_sub, axis=(1, 2))
        del infer_fn
        return err_mse, recon_err, vol_std, z_out

    @staticmethod
    def _compute_mse(A, B, chunk_size=30000):
        n = len(A)
        out = np.empty(n, dtype=np.float32)
        for i in range(0, n, chunk_size):
            end = min(i + chunk_size, n)
            out[i:end] = np.mean((A[i:end] - B[i:end]) ** 2, axis=(1, 2))
        return out

    @staticmethod
    def _compute_baseline_mu_std(X, keep=None, chunk_size=4096):
        n = len(X) if keep is None else len(keep)
        total_count = float(n * X.shape[1])
        sum_x = np.zeros(X.shape[2], dtype=np.float64)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            sub = np.array(X[start:end] if keep is None else X[keep[start:end]], dtype=np.float32, copy=True)
            sum_x += sub.sum(axis=(0, 1), dtype=np.float64)
        mu = (sum_x / total_count).astype(np.float32)
        sum_sq = np.zeros(X.shape[2], dtype=np.float64)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            sub = np.array(X[start:end] if keep is None else X[keep[start:end]], dtype=np.float32, copy=True)
            diff = sub - mu
            sum_sq += np.square(diff, dtype=np.float64).sum(axis=(0, 1))
        std = np.sqrt(sum_sq / total_count).astype(np.float32) + 1e-8
        return mu, std

    # -----------------------------
    # Phase I Purification
    # -----------------------------
    def _purify_indices(self, Xtr, Ytr, q=0.97, max_remove=0.30, epochs=20, batch_size=64, verbose=0):
        import gc
        gc.collect()
        tf.keras.backend.clear_session()
        net = self._build_network()

        # Stage A: recon-only
        net.set_loss_weights(w_y1=0.0, w_y2=0.0, w_recon=1.0, latent_l2=self.latent_l2)

        # Subsample for memory-efficient purification if dataset is huge
        if len(Xtr) > 100000:
            sub_idx = np.linspace(0, len(Xtr) - 1, 100000, dtype=int)
            seq = _CARESPM_Sequence(Xtr, Ytr, batch_size=256, row_indices=sub_idx)
        else:
            seq = _CARESPM_Sequence(Xtr, Ytr, batch_size=256)

        hist = net.fit(
            seq,
            epochs=min(int(epochs), 10),
            verbose=verbose,
        )
        if hasattr(hist, "model"):
            hist.set_model(None)
        del seq, hist

        n_tr = len(Xtr)
        recon_err = np.empty(n_tr, dtype=np.float32)
        infer_fn = self._make_infer_fn(net)
        bs = 256
        for start in range(0, n_tr, bs):
            end = min(start + bs, n_tr)
            x_b = np.array(Xtr[start:end], dtype=np.float32, copy=True)
            _, xr_t, _ = infer_fn(x_b)
            xr_sub = xr_t.numpy()
            recon_err[start:end] = np.mean((x_b - xr_sub) ** 2, axis=(1, 2))
        del infer_fn
        self._release_tf_model(net)
        del net
        gc.collect()

        thr = float(np.quantile(recon_err, q))
        cand = recon_err >= thr

        if max_remove is not None:
            max_k = int(np.floor(max_remove * len(Xtr)))
            if max_k < cand.sum():
                idx = np.argsort(recon_err)[::-1][:max_k]
                cand = np.zeros_like(cand, dtype=bool)
                cand[idx] = True

        keep_idx = np.where(~cand)[0]
        return keep_idx

    # -----------------------------
    # fit
    # -----------------------------
    def fit(
        self,
        X,
        Y,
        validation_split=0.2,
        epochs=50,
        batch_size=32,
        verbose=0,
        purify=True,
        purify_q=0.97,
        purify_max_remove=0.30,
        purify_epochs=20,
        purify_iters=1,
    ):
        import gc
        if not (isinstance(X, np.ndarray) and X.dtype == np.float32):
            X = np.asarray(X, dtype=np.float32)
        if not (isinstance(Y, np.ndarray) and Y.dtype == np.float32):
            Y = np.asarray(Y, dtype=np.float32)

        n = len(X)
        split = int(n * (1 - float(validation_split)))
        Xtr, Xcal = X[:split], X[split:]
        Ytr, Ycal = Y[:split], Y[split:]

        # ---- Stage I: purification on TRAIN ONLY ----
        keep = None
        if purify:
            keep = np.arange(len(Xtr))
            for it in range(int(purify_iters)):
                if len(keep) < max(50, self.n_neighbors + 5):
                    break
                x_in = Xtr if it == 0 else Xtr[keep]
                y_in = Ytr if it == 0 else Ytr[keep]
                keep2 = self._purify_indices(
                    x_in,
                    y_in,
                    q=float(purify_q),
                    max_remove=float(purify_max_remove) if purify_max_remove is not None else None,
                    epochs=int(purify_epochs),
                    batch_size=max(32, int(batch_size)),
                    verbose=verbose,
                )
                del x_in, y_in
                keep = keep[keep2]
            n_train_clean = len(keep)
        else:
            n_train_clean = len(Xtr)

        # ---- Stage II: refit forecasting-reconstruction model on cleaned training set ----
        gc.collect()
        tf.keras.backend.clear_session()
        gc.collect()
        self.network = self._build_network()

        self.network.set_loss_weights(
            w_y1=self.loss_w_y1,
            w_y2=self.loss_w_y2,
            w_recon=self.loss_w_recon,
            latent_l2=self.latent_l2,
        )

        fit_batch_size = max(int(batch_size), 256) if n_train_clean > 100000 else int(batch_size)
        seq = _CARESPM_Sequence(Xtr, Ytr, batch_size=fit_batch_size, row_indices=keep)
        self.history_ = self.network.fit(
            seq,
            epochs=int(epochs),
            verbose=verbose,
        )
        if hasattr(self.history_, "model"):
            self.history_.set_model(None)
        if hasattr(self.network, "history"):
            self.network.history = None
        del seq
        gc.collect()

        err_c, recon_err_c, vol_c, Zcal = self._predict_stats_and_z_in_chunks(
            self.network, Xcal, Ycal, batch_size=256
        )

        self._z_mu = Zcal.mean(axis=0)

        try:
            # Original behavior (unchanged)
            cov = np.cov(Zcal.T) + 1e-5 * np.eye(Zcal.shape[1])
            self._z_inv_cov = np.linalg.pinv(cov)

        except Exception:
            try:
                # Fallback 1: LedoitÃ¢â‚¬â€œWolf shrinkage
                from sklearn.covariance import LedoitWolf
                lw = LedoitWolf().fit(Zcal)
                self._z_inv_cov = np.linalg.inv(lw.covariance_)

            except Exception:
                # Fallback 2: diagonal covariance
                var = Zcal.var(axis=0) + 1e-6
                self._z_inv_cov = np.diag(1.0 / var)

        finite_mask = np.isfinite(Zcal).all(axis=1)

        if finite_mask.sum() < max(5, self.n_neighbors):
            self.nn = None
        else:
            Z_knn = Zcal[finite_mask] if not finite_mask.all() else Zcal.copy()
            self.nn = NearestNeighbors(
                n_neighbors=min(self.n_neighbors, len(Z_knn))
            ).fit(Z_knn)

        if self.nn is not None:
            knn_score = np.log1p(self._knn_mean_dist_in_chunks(self.nn, Zcal))
        else:
            knn_score = np.zeros(len(Zcal))

        raw = {
            "err": np.log1p(err_c),
            "recon": np.log1p(recon_err_c),
            "knn": knn_score,
            "dyn": np.log1p(self._latent_residual_dynamics(Zcal)),
            "regime": np.log1p(self._regime_score(Zcal)),
            "vol": np.log1p(vol_c),
        }
        del Zcal
        gc.collect()

        self.stats = {}
        parts = {}
        for k, v in raw.items():
            med, iqr = self._iqr_fit(v)
            self.stats[k] = {"med": med, "iqr": iqr}
            parts[k] = self._iqr_norm(v, med, iqr) * self.weights.get(k, 1.0)

        scores = np.mean(list(parts.values()), axis=0)
        scores = self._ewma(scores, self.smooth_span)

        self._calibrate_static_threshold(scores)
        self._baseline_mu, self._baseline_std = self._compute_baseline_mu_std(Xtr, keep=keep)
        return self

    # -----------------------------
    # decision function
    # -----------------------------
    def decision_function(self, X, Y, batch_size=256, return_parts=False):
        if self.network is None:
            raise RuntimeError("Call fit() before decision_function().")

        if not (isinstance(X, np.ndarray) and X.dtype == np.float32):
            X = np.asarray(X, dtype=np.float32)
        if not (isinstance(Y, np.ndarray) and Y.dtype == np.float32):
            Y = np.asarray(Y, dtype=np.float32)

        err_e, recon_err, vol_e, Z = self._predict_stats_and_z_in_chunks(
            self.network, X, Y, batch_size=int(batch_size)
        )

        if self.nn is not None:
            knn_score = np.log1p(
                self._knn_mean_dist_in_chunks(self.nn, Z)
            )
        else:
            knn_score = np.zeros(len(Z))

        raw = {
            "err": np.log1p(err_e),
            "recon": np.log1p(recon_err),
            "knn": knn_score,
            "dyn": np.log1p(self._latent_residual_dynamics(Z)),
            "regime": np.log1p(self._regime_score(Z)),
            "vol": np.log1p(vol_e),
        }
        del Z
        import gc; gc.collect()

        parts = {}
        for k, v in raw.items():
            med = self.stats[k]["med"]
            iqr = self.stats[k]["iqr"]
            parts[k] = self._iqr_norm(v, med, iqr) * self.weights.get(k, 1.0)

        scores = np.mean(list(parts.values()), axis=0)
        scores = self._ewma(scores, self.smooth_span)

        return (scores, parts) if return_parts else scores


    def _calibrate_static_threshold(self, scores):
        """
        Conservative static threshold from clean calibration scores.

        Keeps alpha unchanged, but makes the empirical threshold stricter by:
        1) using a finite-sample 'higher' quantile
        2) comparing it against a robust MAD-based floor
        3) taking the maximum of the two
        """
        scores = np.asarray(scores, dtype=float)
        n = len(scores)

        if n == 0:
            raise ValueError("Cannot calibrate threshold from empty score array.")

        # Finite-sample conservative quantile at level 1 - alpha
        # Equivalent to a slightly more conservative empirical quantile choice
        q = np.ceil((n + 1) * (1.0 - self.alpha)) / n
        q = min(max(q, 0.0), 1.0)

        try:
            q_thr = float(np.quantile(scores, q, method="higher"))
        except TypeError:
            # older NumPy fallback
            q_thr = float(np.quantile(scores, q, interpolation="higher"))

        # Robust floor
        med = float(np.median(scores))
        mad = float(np.median(np.abs(scores - med)) + 1e-8)
        mad_thr = float(med + 3.5 * mad)

        # Final conservative threshold
        self.thresh_static = max(q_thr, mad_thr)

        # Keep z-threshold for adaptive logic, but derive it from the final static threshold
        mu = float(np.mean(scores))
        sd = float(np.std(scores) + 1e-8)
        self.z_threshold = (self.thresh_static - mu) / sd

        # Save ONLY the already-computed Phase-I calibration score vector.
        # Copying it does not alter the legacy threshold or the score pipeline.
        # No monitoring scores are subsequently appended to this reference.
        self._fixed_calibration_scores = np.array(scores, dtype=float, copy=True)
        self._fixed_calibration_scores.setflags(write=False)
        # A new fit invalidates any separately calibrated limit. This does not
        # modify the original score-reference fit or static-limit calculation.
        self._heldout_calibration_scores = None
        self._heldout_calibration_metadata = {}



    # -----------------------------
    # threshold series builder
    # -----------------------------
    def _threshold_series(self, scores, adaptive=True, sensitivity=None):
        """
        Conservative thresholding:
        - uses the calibrated threshold directly (no division by sensitivity)
        - uses only past information
        - uses the stricter of:
            median + 1.4826 * z * MAD
            mean   + z * std
        - never lets rolling threshold fall below static threshold
        - avoids bfill/future borrowing
        """
        scores = np.asarray(scores, dtype=float)

        # Static calibrated threshold: use directly
        thr_static = np.full_like(scores, self.thresh_static, dtype=float)

        if (not adaptive) or (self.ndt_mode == "static"):
            return thr_static

        # Use only past information
        lag = max(int(self.lag), 1)
        s = pd.Series(scores).shift(lag)

        # Require more history before trusting adaptive threshold
        min_hist = max(30, self.window_size)

        # Robust rolling threshold
        roll_med = s.rolling(self.window_size, min_periods=min_hist).median()
        roll_mad = s.rolling(self.window_size, min_periods=min_hist).apply(
            lambda x: np.median(np.abs(x - np.median(x))),
            raw=True,
        )

        # Classical rolling threshold
        roll_mean = s.rolling(self.window_size, min_periods=min_hist).mean()
        roll_std = s.rolling(self.window_size, min_periods=min_hist).std()

        zref = max(float(self.z_threshold), 1.0)

        thr_mad = (roll_med + 1.4826 * zref * roll_mad).to_numpy()
        thr_std = (roll_mean + zref * roll_std).to_numpy()

        # Use the stricter rolling threshold
        thr_roll = np.maximum(thr_mad, thr_std)

        # No future leakage via bfill; use static threshold until enough history exists
        thr_roll = np.where(np.isfinite(thr_roll), thr_roll, self.thresh_static)

        # Final conservative guard
        thr_roll = np.maximum(thr_roll, thr_static)

        if self.ndt_mode == "adaptive":
            return thr_roll
        if self.ndt_mode == "hybrid":
            return np.maximum(thr_static, thr_roll)

        raise ValueError("ndt_mode must be one of: 'static' | 'adaptive' | 'hybrid'")
    
    # -----------------------------
    # Option A: rank/top-frac prediction
    # -----------------------------
    def _rank_predict(self, scores):
        """
        Select top-k windows by score.
        k = ceil(top_frac * N), where top_frac comes from:
          - rank_top_frac="auto" -> alpha
          - else -> float(rank_top_frac)
        """
        N = len(scores)
        if N == 0:
            return np.zeros(0, dtype=int)

        if isinstance(self.rank_top_frac, str) and self.rank_top_frac.lower() == "auto":
            top_frac = float(self.alpha)
        else:
            top_frac = float(self.rank_top_frac)

        top_frac = float(np.clip(top_frac, 1e-6, 0.999999))
        k = int(np.ceil(top_frac * N))
        k = max(1, min(N, k))

        idx = np.argsort(scores)[-k:]  # top-k
        mask = np.zeros(N, dtype=bool)
        mask[idx] = True

        # Optional: expand candidates slightly to catch short bursts
        mask = self._dilate_mask(mask, self.rank_dilate)

        # Optional: require persistence (rank_min_duration)
        pred = self._run_length_filter(mask, self.rank_min_duration)
        return pred

    @staticmethod
    def _validate_scores(scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float).reshape(-1)
        if scores.size == 0:
            raise ValueError("scores must be non-empty.")
        if not np.isfinite(scores).all():
            raise ValueError("scores must contain only finite values.")
        return scores

    @staticmethod
    def _tail_z_value(alpha: float) -> float:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError("alpha must be in (0, 1).")
        return float(NormalDist().inv_cdf(1.0 - float(alpha)))

    @staticmethod
    def _postprocess_mask(mask: np.ndarray, min_duration: int, dilate: int) -> np.ndarray:
        pred = CARESPM._run_length_filter(mask, min_len=min_duration)
        pred = CARESPM._dilate_mask(pred, k=dilate)
        return np.asarray(pred, dtype=int)

    def _predict_rank_from_scores(
        self,
        scores: np.ndarray,
        *,
        alpha: Optional[float] = None,
        top_frac: Any = None,
        min_duration: Optional[int] = None,
        dilate: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        scores = self._validate_scores(scores)
        alpha = float(self.alpha if alpha is None else alpha)
        top_frac = self.rank_top_frac if top_frac is None else top_frac
        min_duration = self.rank_min_duration if min_duration is None else int(min_duration)
        dilate = self.rank_dilate if dilate is None else int(dilate)

        if isinstance(top_frac, str):
            if top_frac.lower() != "auto":
                raise ValueError("top_frac must be 'auto' or a float in (0, 1).")
            top_frac_used = alpha
        else:
            top_frac_used = float(top_frac)

        top_frac_used = float(np.clip(top_frac_used, 1e-6, 0.999999))
        n = scores.size
        k = max(1, min(n, int(math.ceil(top_frac_used * n))))

        idx = np.argsort(scores)[-k:]
        mask = np.zeros(n, dtype=bool)
        mask[idx] = True
        pred = self._postprocess_mask(mask, min_duration=min_duration, dilate=dilate)

        meta = {
            "threshold_used": float(np.min(scores[idx])) if idx.size else float("nan"),
            "top_frac_used": float(top_frac_used),
            "k_selected": float(k),
        }
        return pred, meta

    def _predict_adaptive_threshold_from_scores(
        self,
        scores: np.ndarray,
        *,
        alpha: Optional[float] = None,
        min_duration: Optional[int] = None,
        dilate: int = 0,
        window: Optional[int] = None,
        robust: bool = True,
        min_history: int = 5,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        scores = self._validate_scores(scores)
        alpha = float(self.alpha if alpha is None else alpha)
        min_duration = self.min_duration if min_duration is None else int(min_duration)
        dilate = int(dilate)
        window = int(self.window_size if window is None else window)
        if window < 2:
            raise ValueError("window must be >= 2.")
        if min_history < 1:
            raise ValueError("min_history must be >= 1.")

        z_value = self._tail_z_value(alpha)
        thresholds = np.full(scores.shape[0], np.inf, dtype=float)

        for t in range(scores.shape[0]):
            hist = scores[max(0, t - window) : t]
            if hist.size < min_history:
                continue

            if robust:
                q25, q50, q75 = np.quantile(hist, [0.25, 0.5, 0.75])
                sigma = max((q75 - q25) / 1.349, 1e-8)
                thresholds[t] = float(q50 + z_value * sigma)
            else:
                mu = float(np.mean(hist))
                sigma = max(float(np.std(hist, ddof=0)), 1e-8)
                thresholds[t] = float(mu + z_value * sigma)

        mask = scores >= thresholds
        pred = self._postprocess_mask(mask, min_duration=min_duration, dilate=dilate)

        finite_thresholds = thresholds[np.isfinite(thresholds)]
        meta = {
            "threshold_used": float(np.median(finite_thresholds)) if finite_thresholds.size else float("nan"),
            "top_frac_used": float("nan"),
            "threshold_series": thresholds,
            "z_value": z_value,
        }
        return pred, meta

    def _predict_adaptive_quantile_threshold_from_scores(
        self,
        scores: np.ndarray,
        *,
        alpha: Optional[float] = None,
        min_duration: Optional[int] = None,
        dilate: int = 0,
        window: Optional[int] = None,
        min_history: int = 25,
        quantile_buffer: float = 0.01,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        scores = self._validate_scores(scores)
        alpha = float(self.alpha if alpha is None else alpha)
        min_duration = self.min_duration if min_duration is None else int(min_duration)
        dilate = int(dilate)
        window = int(self.window_size if window is None else window)

        if window < 2:
            raise ValueError("window must be >= 2.")
        if min_history < 1:
            raise ValueError("min_history must be >= 1.")

        thresholds = np.full(scores.shape[0], np.inf, dtype=float)

        q = min(0.999, 1.0 - alpha + quantile_buffer)

        for t in range(scores.shape[0]):
            hist = scores[max(0, t - window):t]
            if hist.size < min_history:
                continue

            thresholds[t] = float(np.quantile(hist, q))

        mask = scores >= thresholds
        pred = self._postprocess_mask(mask, min_duration=min_duration, dilate=dilate)

        finite_thresholds = thresholds[np.isfinite(thresholds)]
        meta = {
            "threshold_used": float(np.median(finite_thresholds)) if finite_thresholds.size else float("nan"),
            "top_frac_used": float("nan"),
            "threshold_series": thresholds,
            "quantile_used": q,
        }
        return pred, meta

    def set_fixed_calibration_scores(self, calibration_scores: np.ndarray):
        """Set the reference for ``decision_rule="fixed_threshold"`` explicitly.

        ``fit`` already saves its final smoothed calibration scores, so this
        method is normally unnecessary. It supports an existing fitted model
        or saved scores whose Phase-I calibration reference was not persisted.

        Supply the final monitoring statistic S computed on designated Phase-I
        calibration windows using the SAME fitted model, normalization, score
        weights and smoothing as the monitoring scores. Do not supply labels,
        raw component diagnostics, or monitoring/test scores. Calling this
        method does not fit a model, change self.alpha, alter thresh_static,
        or update any of the existing decision rules. Returns self.

        The caller is responsible for the historical provenance of this vector;
        it cannot be inferred from numerical scores alone. Replacing the vector
        is an explicit recalibration and should define a new monitoring episode.
        """
        reference = np.asarray(calibration_scores, dtype=float)
        if reference.ndim != 1:
            raise ValueError("calibration_scores must be a one-dimensional score vector.")
        reference = self._validate_scores(reference)
        if reference.size < 2:
            raise ValueError("At least two calibration scores are required for the fixed rule.")
        self._fixed_calibration_scores = reference.copy()
        self._fixed_calibration_scores.setflags(write=False)
        return self

    def _predict_fixed_threshold_from_scores(
        self,
        scores: np.ndarray,
        *,
        alpha: Optional[float] = None,
        min_duration: Optional[int] = None,
        dilate: int = 0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Use a Phase-I empirical quantile that never adapts to test scores.

        h = numpy.quantile(calibration_scores, 1 - alpha), with NumPy's
        default linear interpolation. Raw signals use scores > h (strict
        exceedance, so ties at h alone are not alarms). There is no quantile
        buffer, MAD floor, rolling-history warmup, or reference update.

        This is separate from the legacy conservative ``thresh_static``.
        Existing persistence/dilation postprocessing is reused unchanged.
        That postprocessing may backdate flags: use min_duration=1, dilate=0
        for pointwise decisions from already available scores. The unchanged
        batch scorer still has its original latent-startup/smoothing behavior;
        this addition is NOT a new stateful online scoring implementation.
        """
        scores = self._validate_scores(scores)
        alpha_used = float(self.alpha if alpha is None else alpha)
        if not np.isfinite(alpha_used) or not (0.0 < alpha_used < 1.0):
            raise ValueError("alpha must be finite and in (0, 1).")
        duration = self.min_duration if min_duration is None else int(min_duration)
        dilation = int(dilate)
        if duration < 1:
            raise ValueError("min_duration must be >= 1 for the fixed rule.")
        if dilation < 0:
            raise ValueError("dilate must be >= 0 for the fixed rule.")

        reference = getattr(self, "_fixed_calibration_scores", None)
        if reference is None:
            raise RuntimeError(
                "No Phase-I calibration score reference is stored. Fit using "
                "this version, or call set_fixed_calibration_scores with the "
                "saved Phase-I scores from the SAME fitted model. Monitoring "
                "scores alone cannot calibrate a fixed reference threshold."
            )
        reference = self._validate_scores(reference)
        if reference.size < 2:
            raise ValueError("At least two calibration scores are required for the fixed rule.")

        quantile_used = 1.0 - alpha_used
        threshold = float(np.quantile(reference, quantile_used))
        if not np.isfinite(threshold):
            raise ValueError("The fixed calibration threshold is not finite.")
        mask = scores > threshold
        pred = self._postprocess_mask(mask, min_duration=duration, dilate=dilation)
        meta = {
            "decision_rule": "fixed_threshold",
            "threshold_used": threshold,
            "top_frac_used": float("nan"),
            "threshold_series": np.full(scores.size, threshold, dtype=float),
            "quantile_used": quantile_used,
            "quantile_method": "linear",
            "quantile_buffer_used": 0.0,
            "alpha_used": alpha_used,
            "calibration_n": int(reference.size),
            "reference_updated": False,
            "comparison": ">",
            "min_duration": int(duration),
            "dilate": dilation,
        }
        return pred, meta

    def set_heldout_calibration_scores(
        self,
        calibration_scores: np.ndarray,
        *,
        reference_name: str,
        segment_lengths=None,
        warmup_per_segment: int = 0,
    ):
        """Store ONLY scores from a separate historical limit-calibration set.

        The supplied scores must come from this fitted detector, with frozen
        network parameters, latent references, normalization, weights, and
        smoothing. These observations must NOT have been used for network
        fitting or score-reference estimation. They must precede monitoring.
        This provenance cannot be inferred from numbers: callers must enforce
        disjoint chronological raw-data blocks and preserve file boundaries.

        No labels are accepted and no reference scores are trimmed, reweighted,
        or winsorized. Contaminated or unrepresentative reference data can still
        give poor limits. This method also permits score-only cache restoration;
        it does not restore a fitted neural network.
        """
        reference = np.asarray(calibration_scores, dtype=float)
        if reference.ndim != 1:
            raise ValueError("Held-out calibration scores must be one-dimensional.")
        reference = self._validate_scores(reference)
        if reference.size < 2:
            raise ValueError("At least two held-out calibration scores are required.")
        if not isinstance(reference_name, str) or not reference_name.strip():
            raise ValueError("Provide a nonempty historical reference_name for the audit.")
        if int(warmup_per_segment) != warmup_per_segment or warmup_per_segment < 0:
            raise ValueError("warmup_per_segment must be a nonnegative integer.")
        lengths = [reference.size] if segment_lengths is None else list(segment_lengths)
        if (not lengths or any(int(n) != n or n < 1 for n in lengths)
                or sum(lengths) != reference.size):
            raise ValueError("segment_lengths must be positive and sum to calibration_n.")
        self._heldout_calibration_scores = reference.copy()
        self._heldout_calibration_scores.setflags(write=False)
        quantiles = np.quantile(reference, [0.0, 0.5, 0.9, 0.95, 0.99, 1.0])
        self._heldout_calibration_metadata = {
            "reference_name": reference_name.strip(),
            "reference_role": "separate_historical_limit_calibration",
            "calibration_n": int(reference.size),
            "segment_lengths": [int(n) for n in lengths],
            "warmup_per_segment": int(warmup_per_segment),
            "reference_quantiles": {
                name: float(v) for name, v in zip(
                    ("min", "median", "p90", "p95", "p99", "max"), quantiles
                )
            },
            "labels_used": False,
            "reference_updated_from_monitoring": False,
        }
        return self

    def calibrate_heldout_threshold(
        self,
        calibration_segments,
        *,
        reference_name: str,
        batch_size: int = 256,
        warmup: int = 0,
    ):
        """Score disjoint historical (X, Y) segments using the frozen detector.

        Each item is one contiguous file/block, with shapes (n,L,p) and
        (n,H,p). The original full-sequence decision_function is used for each
        segment; batching inference does NOT split lagged diagnostics or EWMA.
        `warmup` drops only a prespecified prefix from limit estimation. It
        must be documented and handled consistently in evaluation. The batch
        scorer itself, including its original initialization, is unchanged.

        No new training, purification, or component normalization is performed.
        After calibration, select decision_rule='heldout_fixed_threshold'.
        """
        if self.network is None:
            raise RuntimeError("Fit the detector before scoring held-out calibration data.")
        if int(batch_size) != batch_size or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if int(warmup) != warmup or warmup < 0:
            raise ValueError("warmup must be a nonnegative integer.")
        pieces, lengths = [], []
        for item in calibration_segments:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("Each calibration segment must be a pair (X, Y).")
            X, Y = item
            if (getattr(X, "ndim", None) != 3 or getattr(Y, "ndim", None) != 3
                    or len(X) != len(Y)
                    or X.shape[1:] != (self.past_len, self.n_features)
                    or Y.shape[1:] != (self.horizon, self.n_features)):
                raise ValueError("Calibration X/Y shapes do not match the fitted detector.")
            if len(X) <= warmup:
                raise ValueError("A calibration segment is too short for the requested warmup.")
            scores = self._validate_scores(
                self.decision_function(X, Y, batch_size=int(batch_size))
            )
            if len(scores) != len(X):
                raise ValueError("Scorer returned an unexpected calibration length.")
            scores = scores[int(warmup):]
            pieces.append(scores)
            lengths.append(len(scores))
        if not pieces:
            raise ValueError("No held-out calibration segments were supplied.")
        return self.set_heldout_calibration_scores(
            np.concatenate(pieces), reference_name=reference_name,
            segment_lengths=lengths, warmup_per_segment=int(warmup),
        )

    def _predict_heldout_fixed_threshold_from_scores(
        self,
        scores: np.ndarray,
        *,
        alpha: Optional[float] = None,
        min_duration: Optional[int] = None,
        dilate: int = 0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Apply a separate-reference quantile without updating from test data.

        Exactly the same ordinary empirical quantile and postprocessing as the
        earlier fixed option are used. The difference is the mandatory, separate
        calibration source, NOT a new multiplier or an assumed FPR guarantee.
        There is no automatic fallback to the internal score-reference sample.
        """
        scores = self._validate_scores(scores)
        alpha_used = float(self.alpha if alpha is None else alpha)
        if not np.isfinite(alpha_used) or not (0 < alpha_used < 1):
            raise ValueError("alpha must be finite and in (0,1).")
        duration = self.min_duration if min_duration is None else min_duration
        if int(duration) != duration or duration < 1:
            raise ValueError("min_duration must be a positive integer.")
        if int(dilate) != dilate or dilate < 0:
            raise ValueError("dilate must be a nonnegative integer.")
        reference = getattr(self, "_heldout_calibration_scores", None)
        if reference is None:
            raise RuntimeError(
                "No separate held-out limit-calibration reference is stored. "
                "Call calibrate_heldout_threshold() on disjoint historical data "
                "or restore the SAME fitted detector's held-out scores with "
                "set_heldout_calibration_scores(). Do not use test scores."
            )
        reference = self._validate_scores(reference)
        if len(reference) < 2:
            raise ValueError("At least two held-out calibration scores are required.")
        threshold = float(np.quantile(reference, 1.0 - alpha_used))
        raw = scores > threshold
        pred = self._postprocess_mask(
            raw, min_duration=int(duration), dilate=int(dilate)
        )
        meta = dict(getattr(self, "_heldout_calibration_metadata", {}))
        meta.update({
            "decision_rule": "heldout_fixed_threshold",
            "threshold_used": threshold,
            "threshold_series": np.full(len(scores), threshold, dtype=float),
            "top_frac_used": float("nan"),
            "alpha_used": alpha_used,
            "quantile_used": 1.0 - alpha_used,
            "quantile_method": "linear",
            "calibration_n": int(len(reference)),
            "reference_updated": False,
            "comparison": ">",
            "min_duration": int(duration),
            "dilate": int(dilate),
        })
        return pred, meta

    def _predict_from_scores(
        self,
        scores: np.ndarray,
        *,
        decision_rule: str = "adaptive_threshold",
        alpha: Optional[float] = None,
        min_duration: Optional[int] = None,
        dilate: Optional[int] = None,
        window: Optional[int] = None,
        robust: bool = True,
        min_history: int = 5,
        quantile_buffer: float = 0.005,
        return_metadata: bool = False,
    ):
        decision_rule = str(decision_rule).lower()

        if decision_rule == "heldout_fixed_threshold":
            pred, meta = self._predict_heldout_fixed_threshold_from_scores(
                scores, alpha=alpha, min_duration=min_duration,
                dilate=0 if dilate is None else dilate,
            )
        elif decision_rule == "fixed_threshold":
            # Rolling-rule arguments (window, robust, min_history and
            # quantile_buffer) are deliberately not used by the fixed rule.
            pred, meta = self._predict_fixed_threshold_from_scores(
                scores,
                alpha=alpha,
                min_duration=min_duration,
                dilate=0 if dilate is None else dilate,
            )
        elif decision_rule == "adaptive_threshold":
            pred, meta = self._predict_adaptive_threshold_from_scores(
                scores,
                alpha=alpha,
                min_duration=min_duration,
                dilate=0 if dilate is None else dilate,
                window=window,
                robust=robust,
                min_history=min_history,
            )
        elif decision_rule == "adaptive_quantile_threshold":
            pred, meta = self._predict_adaptive_quantile_threshold_from_scores(
                scores,
                alpha=alpha,
                min_duration=min_duration,
                dilate=0 if dilate is None else dilate,
                window=window,
                min_history=min_history,
                quantile_buffer=quantile_buffer,
            )
        else:
            raise ValueError(
                "decision_rule must be one of: 'adaptive_threshold', "
                "'adaptive_quantile_threshold', 'fixed_threshold', 'heldout_fixed_threshold'."
            )

        return (pred, meta) if return_metadata else pred

    # -----------------------------
    # predict
    # -----------------------------
    def predict(
        self,
        X,
        Y,
        alpha: Optional[float] = None,
        min_duration: Optional[int] = None,
        dilate: Optional[int] = None,
        window: Optional[int] = None,
        robust: bool = True,
        min_history: int = 5,
        quantile_buffer: float = 0.005,
        return_scores=False,
        return_parts=False,
        return_metadata: bool = False,
    ):
        scores, parts = self.decision_function(X, Y, return_parts=True)

        active_rule = self.decision_rule

        if active_rule == "rank":
            pred = self._rank_predict(scores)

        else:
            pred, meta = self._predict_from_scores(
                scores,
                decision_rule=active_rule,
                alpha=alpha,
                min_duration=min_duration,
                dilate=dilate,
                window=window,
                robust=robust,
                min_history=min_history,
                quantile_buffer=quantile_buffer,
                return_metadata=True,
            )

            outputs = [pred]
            if return_scores:
                outputs.append(scores)
            if return_parts:
                outputs.append(parts)
            if return_metadata:
                outputs.append(meta)
            return outputs[0] if len(outputs) == 1 else tuple(outputs)

        if self.flag_persistent_regime:
            r = parts["regime"]
            rthr = float(np.quantile(r, self.regime_quantile))
            rmask = r > rthr

            start = None
            cnt = 0
            for i in range(len(rmask)):
                if rmask[i]:
                    cnt += 1
                    if cnt >= self.regime_confirm_len:
                        start = i - self.regime_confirm_len + 1
                        break
                else:
                    cnt = 0

            if start is not None:
                end = len(pred) if self.regime_persist_max is None else min(len(pred), start + self.regime_persist_max)
                pred[start:end] = 1

        outputs = [pred]
        if return_scores:
            outputs.append(scores)
        if return_parts:
            outputs.append(parts)
        if return_metadata:
            _, meta = self._predict_rank_from_scores(scores)
            outputs.append(meta)
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def fit_predict(
        self,
        train_data,
        test_data=None,
        *,
        train_point_labels=None,
        test_point_labels=None,
        fit_kwargs=None,
        predict_kwargs=None,
        return_window_data: bool = False,
    ):
        fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
        predict_kwargs = {} if predict_kwargs is None else dict(predict_kwargs)

        X_train, Y_train, train_window_labels, train_end_indices = self._coerce_window_data(
            train_data,
            point_labels=train_point_labels,
        )

        if test_data is None:
            X_test, Y_test = X_train, Y_train
            test_window_labels = train_window_labels
            test_end_indices = train_end_indices
        else:
            X_test, Y_test, test_window_labels, test_end_indices = self._coerce_window_data(
                test_data,
                point_labels=test_point_labels,
            )

        self.fit(X_train, Y_train, **fit_kwargs)
        pred_outputs = self.predict(X_test, Y_test, **predict_kwargs)

        if not return_window_data:
            return pred_outputs

        info = {
            "X_train": X_train,
            "Y_train": Y_train,
            "X_test": X_test,
            "Y_test": Y_test,
            "train_window_labels": train_window_labels,
            "train_end_indices": train_end_indices,
            "test_window_labels": test_window_labels,
            "test_end_indices": test_end_indices,
        }
        return pred_outputs, info

    def _init_llm_client(self):
        """
        Safely initialize an optional LLM client.

        Priority for API keys:
        1. groq_api_key passed to the class
        2. api_key passed to the class
        3. GROQ_API_KEY environment variable
        """
        if self.llm_client is not None:
            self._llm_client = self.llm_client
            self._llm_client_kind = "external"
            self._llm_api_key = self.groq_api_key or self.api_key or os.environ.get("GROQ_API_KEY")
            return self._llm_client

        self._llm_client = None
        self._llm_client_kind = None
        self._llm_api_key = self.groq_api_key or self.api_key or os.environ.get("GROQ_API_KEY")

        if not self._llm_api_key:
            return None

        provider = (self.llm_provider or "groq").lower()
        try:
            if provider == "groq":
                base_url = self.llm_base_url or "https://api.groq.com/openai/v1"
                if _OpenAIClient is not None:
                    self._llm_client = _OpenAIClient(
                        api_key=self._llm_api_key,
                        base_url=base_url,
                    )
                    self._llm_client_kind = "openai_compatible"
                    return self._llm_client
                if _GroqClient is not None:
                    self._llm_client = _GroqClient(api_key=self._llm_api_key)
                    self._llm_client_kind = "groq_sdk"
                    return self._llm_client
            else:
                if _OpenAIClient is not None:
                    client_kwargs = {"api_key": self._llm_api_key}
                    if self.llm_base_url:
                        client_kwargs["base_url"] = self.llm_base_url
                    self._llm_client = _OpenAIClient(**client_kwargs)
                    self._llm_client_kind = "openai_compatible"
                    return self._llm_client
                if provider == "groq" and _GroqClient is not None:
                    self._llm_client = _GroqClient(api_key=self._llm_api_key)
                    self._llm_client_kind = "groq_sdk"
                    return self._llm_client
        except Exception:
            self._llm_client = None
            self._llm_client_kind = None
            return None

        return None

    def _llm_available(self) -> bool:
        return bool(self.llm_enabled and self._llm_client is not None)

    def set_api_key(self, api_key: str):
        self.api_key = api_key
        self.llm_client = None
        self._init_llm_client()

    def set_groq_api_key(self, groq_api_key: str):
        self.groq_api_key = groq_api_key
        self.llm_client = None
        self._init_llm_client()

    def _make_json_safe(self, obj):
        if obj is None:
            return None
        if isinstance(obj, bool):
            return obj
        if isinstance(obj, int):
            return obj
        if isinstance(obj, float):
            return obj if np.isfinite(obj) else None
        if isinstance(obj, str):
            return obj
        if isinstance(obj, np.generic):
            value = obj.item()
            if isinstance(value, float) and not np.isfinite(value):
                return None
            return value
        if isinstance(obj, np.ndarray):
            return [self._make_json_safe(v) for v in obj.tolist()]
        if isinstance(obj, dict):
            return {str(k): self._make_json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple, set)):
            return [self._make_json_safe(v) for v in obj]
        if hasattr(obj, "model_dump"):
            return self._make_json_safe(obj.model_dump())
        if hasattr(obj, "numpy"):
            try:
                return self._make_json_safe(obj.numpy())
            except Exception:
                pass
        if hasattr(obj, "tolist"):
            try:
                return self._make_json_safe(obj.tolist())
            except Exception:
                pass
        if hasattr(obj, "item"):
            try:
                return self._make_json_safe(obj.item())
            except Exception:
                pass
        return str(obj)

    @staticmethod
    def _parse_llm_json(raw_output: Any) -> Dict[str, Any]:
        if isinstance(raw_output, dict):
            return raw_output
        if hasattr(raw_output, "model_dump"):
            dumped = raw_output.model_dump()
            if isinstance(dumped, dict):
                return dumped
        if raw_output is None:
            raise ValueError("LLM output is empty.")

        text = raw_output
        if isinstance(text, list):
            parts = []
            for item in text:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                elif hasattr(item, "text"):
                    parts.append(str(item.text))
                else:
                    parts.append(str(item))
            text = "\n".join(parts)

        if not isinstance(text, str):
            text = str(text)

        text = text.strip()
        if not text:
            raise ValueError("LLM output is blank.")

        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed

        raise ValueError("Could not parse LLM output as a JSON object.")

    def _build_llm_evidence(
        self,
        X,
        Y,
        scores,
        parts,
        pred,
        context_text="",
        feature_names=None,
        top_k=5,
        thresholds=None,
        metadata=None,
    ):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        scores = np.asarray(scores, dtype=float).reshape(-1)
        pred = np.asarray(pred, dtype=int).reshape(-1)

        if X.ndim != 3 or Y.ndim != 3:
            raise ValueError("X and Y must be 3D arrays with windowed data.")

        n_windows, _, n_features = X.shape
        if len(Y) != n_windows or len(scores) != n_windows or len(pred) != n_windows:
            raise ValueError("X, Y, scores, and pred must have the same number of windows.")

        if feature_names is None or len(feature_names) != n_features:
            feature_names = [f"feature_{j}" for j in range(n_features)]
        else:
            feature_names = list(feature_names)

        top_k = max(1, min(int(top_k), n_features))
        context_value = str(context_text or self.default_context_text or "")

        parts_dict = dict(parts) if hasattr(parts, "items") else {}
        thresholds_array = None
        threshold_scalar = None
        if thresholds is not None:
            if np.isscalar(thresholds):
                threshold_scalar = float(thresholds)
            else:
                thresholds_array = np.asarray(thresholds)

        metadata_summary = None
        if metadata is not None:
            if isinstance(metadata, dict):
                metadata_summary = {
                    k: v for k, v in metadata.items() if k != "threshold_series"
                }
            else:
                metadata_summary = metadata

        records = []
        for i in range(n_windows):
            # Context augmentation is post-alert. For flagged windows, use the
            # same gradient-weighted attribution implemented by
            # ``factor_contribution``; unflagged windows do not require an
            # attribution ranking.
            top_variables = []
            if int(pred[i]) == 1:
                contrib, deviation, sensitivity = self._factor_contribution_details(X[i])
                ranked = np.argsort(contrib)[::-1][:top_k]
                for j in ranked:
                    top_variables.append(
                        {
                            "name": str(feature_names[j]),
                            "attribution": float(contrib[j]),
                            "standardized_deviation": float(deviation[j]),
                            "gradient_sensitivity": float(sensitivity[j]),
                        }
                    )

            component_scores = {}
            for name, values in parts_dict.items():
                arr = np.asarray(values)
                if arr.ndim == 0:
                    component_scores[str(name)] = float(arr.item())
                elif i < arr.shape[0]:
                    component_scores[str(name)] = float(arr[i])

            record = {
                "window_index": int(i),
                "predicted_label": int(pred[i]),
                "overall_score": float(scores[i]),
                "context_text": context_value,
                "component_scores": component_scores,
                "top_variables": top_variables,
            }

            if threshold_scalar is not None:
                record["threshold"] = threshold_scalar
            elif thresholds_array is not None and thresholds_array.ndim > 0 and i < thresholds_array.shape[0]:
                record["threshold"] = self._make_json_safe(thresholds_array[i])

            if metadata_summary is not None:
                record["metadata"] = self._make_json_safe(metadata_summary)

            records.append(self._make_json_safe(record))

        return records

    def _build_llm_prompt(self, evidence_record: dict) -> str:
        evidence_json = json.dumps(
            self._make_json_safe(evidence_record),
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
        return (
            "You are interpreting detector evidence from a time-series anomaly detector.\n"
            "Use the provided evidence and context to produce a grounded semantic interpretation.\n"
            "Base your answer on the detector evidence, component scores, top variables, and context.\n"
            "If the evidence is insufficient to support a strong conclusion, state that clearly.\n"
            "Do not invent specific external events unless they are explicitly provided in the context.\n"
            "Return a compact JSON object with these keys:\n"
            "- anomaly_type\n"
            "- severity\n"
            "- breadth\n"
            "- expectedness\n"
            "- explanation\n"
            "- likely_drivers\n"
            "Severity should be a short qualitative label.\n"
            "Breadth should describe whether the anomaly appears concentrated, broad-based, mixed, or unclear.\n"
            "Expectedness should indicate whether the event appears expected, unusual, or unclear given the context.\n"
            "likely_drivers must be a short list of the main contributing variables, factors, or mechanisms.\n\n"
            "Evidence:\n"
            f"{evidence_json}"
        )

    def _interpret_record_with_llm(self, evidence_record: dict) -> Optional[Dict[str, Any]]:
        if not self._llm_available():
            return None

        prompt = self._build_llm_prompt(evidence_record)
        client = self._llm_client
        raw_output = None

        response_kwargs = {
            "model": self.llm_model,
            "temperature": self.llm_temperature,
        }

        if self.llm_max_output_tokens is not None:
            response_kwargs["max_tokens"] = int(self.llm_max_output_tokens)

        if hasattr(client, "responses"):
            try:
                response = client.responses.create(
                    model=self.llm_model,
                    input=prompt,
                    text={"format": {"type": "json_object"}},
                )
                raw_output = getattr(response, "output_text", None)
                if raw_output is None and hasattr(response, "output"):
                    raw_output = response.output
                return self._make_json_safe(self._parse_llm_json(raw_output))
            except Exception:
                raw_output = None

        try:
            response = client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You interpret time-series anomaly evidence. "
                            "Use only the provided evidence and context. "
                            "Do not invent missing external events. "
                            "Return only a JSON object."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                **response_kwargs,
            )
            raw_output = response.choices[0].message.content
            return self._make_json_safe(self._parse_llm_json(raw_output))
        except Exception as exc:
            try:
                response = client.chat.completions.create(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You interpret time-series anomaly evidence. "
                                "Use only the provided evidence and context. "
                                "Do not invent missing external events. "
                                "Return only a JSON object."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    **response_kwargs,
                )
                raw_output = response.choices[0].message.content
                return self._make_json_safe(self._parse_llm_json(raw_output))
            except Exception as inner_exc:
                error_message = f"{exc}; fallback_error={inner_exc}"
                return {
                    "error": str(error_message),
                    "raw_output": self._make_json_safe(raw_output),
                }

    def interpret_with_llm(self, evidence_record: dict):
        return self._interpret_record_with_llm(evidence_record)

    def predict_with_context(
        self,
        X,
        Y,
        context_text="",
        feature_names=None,
        top_k=5,
        llm_only_flagged=None,
        alpha=None,
        min_duration=None,
        dilate=None,
        window=None,
        robust=True,
        min_history=5,
        quantile_buffer=0.025,
        return_scores=False,
        return_parts=False,
        return_metadata=False,
        return_llm_records=True,
        return_llm_outputs=True,
    ):
        X = np.asarray(X, dtype=np.float32)
        Y = np.asarray(Y, dtype=np.float32)

        if len(X) != len(Y):
            raise ValueError("X and Y must have the same number of windows.")

        predict_outputs = self.predict(
            X,
            Y,
            alpha=alpha,
            min_duration=min_duration,
            dilate=dilate,
            window=window,
            robust=robust,
            min_history=min_history,
            quantile_buffer=quantile_buffer,
            return_scores=True,
            return_parts=True,
            return_metadata=return_metadata,
        )

        if return_metadata:
            pred, scores, parts, metadata = predict_outputs
        else:
            pred, scores, parts = predict_outputs
            metadata = None

        thresholds = None
        if isinstance(metadata, dict):
            thresholds = metadata.get("threshold_series")

        evidence_records = self._build_llm_evidence(
            X,
            Y,
            scores,
            parts,
            pred,
            context_text=context_text,
            feature_names=feature_names,
            top_k=top_k,
            thresholds=thresholds,
            metadata=metadata,
        )

        only_flagged = (
            self.llm_only_flagged_default
            if llm_only_flagged is None
            else bool(llm_only_flagged)
        )

        llm_outputs = [None] * len(evidence_records)
        if self._llm_available():
            for i, record in enumerate(evidence_records):
                if only_flagged and int(record["predicted_label"]) != 1:
                    continue
                llm_outputs[i] = self._interpret_record_with_llm(record)

        result = {"pred": pred}
        if return_scores:
            result["scores"] = scores
        if return_parts:
            result["parts"] = parts
        if return_metadata:
            result["metadata"] = metadata
        if return_llm_records:
            result["evidence_records"] = evidence_records
        if return_llm_outputs:
            result["llm_outputs"] = llm_outputs
        return result

    def fit_predict_with_context(
        self,
        train_data,
        test_data=None,
        *,
        train_point_labels=None,
        test_point_labels=None,
        fit_kwargs=None,
        predict_kwargs=None,
        return_window_data: bool = False,
    ):
        fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
        predict_kwargs = {} if predict_kwargs is None else dict(predict_kwargs)

        X_train, Y_train, train_window_labels, train_end_indices = self._coerce_window_data(
            train_data,
            point_labels=train_point_labels,
        )

        if test_data is None:
            X_test, Y_test = X_train, Y_train
            test_window_labels = train_window_labels
            test_end_indices = train_end_indices
        else:
            X_test, Y_test, test_window_labels, test_end_indices = self._coerce_window_data(
                test_data,
                point_labels=test_point_labels,
            )

        self.fit(X_train, Y_train, **fit_kwargs)
        pred_outputs = self.predict_with_context(X_test, Y_test, **predict_kwargs)

        if not return_window_data:
            return pred_outputs

        info = {
            "X_train": X_train,
            "Y_train": Y_train,
            "X_test": X_test,
            "Y_test": Y_test,
            "train_window_labels": train_window_labels,
            "train_end_indices": train_end_indices,
            "test_window_labels": test_window_labels,
            "test_end_indices": test_end_indices,
        }
        return pred_outputs, info

    def _factor_contribution_details(
        self,
        x_window,
        ref_windows=None,
        normalize=True,
    ):
        """Return normalized contribution, deviation, and gradient sensitivity."""
        x_window = np.asarray(x_window)
        if x_window.ndim != 2:
            raise ValueError("x_window must have shape (past_len, n_features).")

        n_features = x_window.shape[1]
        if ref_windows is not None:
            ref_windows = np.asarray(ref_windows)
            mu_ref = ref_windows.mean(axis=(0, 1))
            std_ref = ref_windows.std(axis=(0, 1))
        elif hasattr(self, "_baseline_mu") and hasattr(self, "_baseline_std"):
            mu_ref = np.asarray(self._baseline_mu)
            std_ref = np.asarray(self._baseline_std)
        else:
            raise RuntimeError("No baseline available for factor attribution.")

        std_ref = np.maximum(std_ref, 1e-8)
        x_mean = x_window.mean(axis=0)
        deviation = np.abs(x_mean - mu_ref) / std_ref

        x_tensor = tf.convert_to_tensor(x_window[None, ...], dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(x_tensor)
            _, x_recon, _ = self.network(x_tensor, training=False)
            recon_loss = tf.reduce_mean(tf.square(x_tensor - x_recon))

        grads = tape.gradient(recon_loss, x_tensor)
        if grads is None:
            sensitivity = np.ones(n_features)
        else:
            sensitivity = tf.reduce_mean(tf.abs(grads[0]), axis=0).numpy()

        contribution = deviation * sensitivity
        contribution = np.where(np.isfinite(contribution), contribution, 0.0)
        if normalize:
            total = contribution.sum()
            if total > 0:
                contribution = contribution / (total + 1e-8)

        return contribution, deviation, sensitivity

    def factor_contribution(
        self,
        x_window,
        ref_windows=None,
        scores=None,
        t_idx=None,
        top_k=None,
        normalize=True,
        plot=False,
        figsize=(12, 6),
        feature_names=None,
        indices=None,          # <<< NEW (optional)
    ):
        """
        Factor-level attribution for detected anomalies.
        """

        import numpy as np
        import tensorflow as tf
        import matplotlib.pyplot as plt

        # -----------------------------
        # Input checks
        # -----------------------------
        x_window = np.asarray(x_window)
        if x_window.ndim != 2:
            raise ValueError("x_window must have shape (past_len, n_features).")

        n_features = x_window.shape[1]

        if feature_names is not None:
            if len(feature_names) != n_features:
                raise ValueError("feature_names must have length equal to n_features.")
            labels = list(feature_names)
        else:
            labels = list(range(n_features))

        # --------------------------------------------------
        # Gradient-weighted attribution
        # --------------------------------------------------
        contrib, _delta, _sensitivity = self._factor_contribution_details(
            x_window,
            ref_windows=ref_windows,
            normalize=normalize,
        )

        idx_sorted = np.argsort(contrib)[::-1]
        if top_k is not None:
            top_k = max(1, min(int(top_k), len(idx_sorted)))
            idx_sorted = idx_sorted[:top_k]

        # --------------------------------------------------
        # 5. Plot
        # --------------------------------------------------
        if plot:
            fig, axes = plt.subplots(
                2, 1,
                figsize=figsize,
                gridspec_kw={"height_ratios": [2, 1]}
            )

            # ----- Top: anomaly score -----
            if scores is not None:
                scores = np.asarray(scores, dtype=float)

                if indices is not None:
                    if len(indices) != len(scores):
                        raise ValueError("indices must have same length as scores.")
                    t = indices
                else:
                    t = np.arange(len(scores))

                finite = np.isfinite(scores)

                if finite.sum() > 0:
                    s_min, s_max = scores[finite].min(), scores[finite].max()
                    scores_plot = scores.copy()
                    if s_max > s_min:
                        scores_plot[finite] = (
                            scores_plot[finite] - s_min
                        ) / (s_max - s_min)

                    axes[0].plot(
                        t[finite],
                        scores_plot[finite],
                        color="black",
                        lw=1.5,
                        label="CARESPM score (scaled)"
                    )

                    if self.decision_rule == "rank":
                        preds = self._rank_predict(scores)
                        idx_anom = np.where(preds == 1)[0]
                        idx_anom = idx_anom[np.isfinite(scores[idx_anom])]
                        axes[0].scatter(
                            np.asarray(t)[idx_anom],
                            scores_plot[idx_anom],
                            color="red",
                            s=18,
                            alpha=0.85,
                            label="Predicted anomaly"
                        )

                    if t_idx is not None:
                        axes[0].axvline(
                            t[t_idx] if indices is not None else int(t_idx),
                            color="red",
                            linestyle="--",
                            lw=1.5,
                            label="Explained window"
                        )

                    axes[0].legend()
                    axes[0].grid(True, linestyle=":", alpha=0.6)

            # ----- Bottom: attribution -----
            contrib_plot = contrib[idx_sorted]
            label_plot = [labels[i] for i in idx_sorted]

            axes[1].bar(
                range(len(idx_sorted)),
                contrib_plot,
                color="tab:orange",
                alpha=0.85
            )
            axes[1].set_xticks(range(len(idx_sorted)))
            axes[1].set_xticklabels(label_plot, rotation=45, ha="right")
            axes[1].set_ylabel("Contribution")
            axes[1].set_xlabel("Factor")
            axes[1].set_title(f"Top-{len(idx_sorted)} factor contributions")
            axes[1].grid(True, axis="y", linestyle=":", alpha=0.6)

            ymax = contrib_plot.max() if contrib_plot.size else 1.0
            axes[1].set_ylim(0, max(1e-6, ymax * 1.2))

            plt.tight_layout()
            plt.show()

        return contrib


# Preferred public names. Runtime aliases preserve compatibility with existing
# experiment scripts that import ``ReGENTAD`` from the detector module.
CARESPM_C = CARESPM
ReGENTAD = CARESPM
ReGENTAD_C = CARESPM


if __name__ == "__main__":
    # The Groq API key can be supplied directly during model instantiation.
    # Alternatively, omit groq_api_key and use GROQ_API_KEY as an environment fallback.
    model = CARESPM(
        past_len=20,
        horizon=5,
        n_features=3,
        llm_model="llama-3.3-70b-versatile",
    )

    print("CARESPM loaded with the arch_005 confirmatory architecture and single-pass forecasting.")
    print(json.dumps(model.get_configuration(), indent=2))
    print("You can also omit groq_api_key=... and set the GROQ_API_KEY environment variable instead.")
    print("After fitting the model, call:")
    print(
        "results = model.predict_with_context("
        "X_test, Y_test, context_text='Plain-text operating context goes here.')"
    )

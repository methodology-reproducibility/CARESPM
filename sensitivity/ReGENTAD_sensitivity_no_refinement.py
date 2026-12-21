#!/usr/bin/env python3
"""
Hyperparameter and detector-setting sensitivity analysis for corrected ReGEN-TAD.

This script is the no-refinement successor to ``hyperparam_sensitivity_revised.py``.
It imports ``ReGENTAD_no_refinement.py`` as the source of truth and never uses the
historical target-conditioned refinement branch.

Three complementary sensitivity stages are available:

1. ``architecture``: full factorial variation of embedding dimension, attention
   heads, feed-forward width, BiLSTM width, and learning rate;
2. ``detector``: one-factor-at-a-time variation of purification quantile,
   purification cap, number of latent neighbors, latent-dynamics lag, EWMA span,
   and forecast/reconstruction loss weights;
3. ``weights``: one-factor-at-a-time variation of each ensemble-score weight.

The decision burden, chronological split, and synthetic data generators are held
fixed.  Purification removal fraction, precision, and recall are also recorded so
that q=0.97 can be interpreted directly rather than treated as an opaque tuning
constant.

The script expects ``ReGENTAD_mechanism_ablation_no_refinement.py`` in the same
folder; that companion file supplies the shared simulation and evaluation helpers.

Examples
--------
Smoke test::

    python ReGENTAD_sensitivity_no_refinement.py --fast

Representative publication sensitivity::

    python ReGENTAD_sensitivity_no_refinement.py \
        --stages architecture detector weights \
        --profile representative \
        --reps 3 \
        --out-dir results/sensitivity_no_refinement

Run only purification/detector sensitivity::

    python ReGENTAD_sensitivity_no_refinement.py \
        --stages detector \
        --profile representative
"""

from __future__ import annotations

import argparse
import ast
import gc
import itertools
import json
import os
import sys
import time
from dataclasses import dataclass, replace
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    from ReGENTAD_mechanism_ablation_no_refinement import (
        ALL_COMPONENTS,
        BASE_SEED,
        DEFAULT_EVAL_BUFFER,
        DEFAULT_RANK_TOP_FRAC,
        HORIZON,
        PAST_LEN,
        PROTOCOLS,
        contaminate_training_data,
        evaluate_metrics,
        generate_synthetic_series,
        get_evaluation_indices,
        load_regentad_class,
        make_windows,
        parse_sample_size,
        purification_metrics,
        save_csv_atomic,
        set_all_seeds,
    )
except ImportError as exc:
    raise SystemExit(
        "Place ReGENTAD_mechanism_ablation_no_refinement.py in the same folder "
        "as this sensitivity script."
    ) from exc


DEFAULT_REGENTAD = HERE / "ReGENTAD_no_refinement.py"
DEFAULT_OUT_DIR = HERE / "results" / "sensitivity_no_refinement"
N_FEATURES = 100

ARCH_GRID: Dict[str, Tuple[Any, ...]] = {
    "d_model": (64, 128),
    "num_heads": (4, 6),
    "ff_dim": (64, 128),
    "lstm_units": (16, 32),
    "lr": (5e-4, 1e-3),
}

# One-at-a-time grids.  The baseline level is read from the detector source and
# added automatically if it is not already present.
DETECTOR_GRID: Dict[str, Tuple[Any, ...]] = {
    "purify_q": (0.85, 0.90, 0.95, 0.97, 0.99),
    "purify_max_remove": (0.01, 0.03, 0.10, 0.30),
    "n_neighbors": (10, 20, 40),
    "dyn_lag": (1, 5, 10),
    "smooth_span": (1, 3, 5, 10),
    "forecast_loss_weight": (0.5, 1.0, 1.5),
    "reconstruction_loss_weight": (0.25, 0.5, 1.0),
}

WEIGHT_GRID: Dict[str, Tuple[float, ...]] = {
    "err": (0.3, 0.6, 0.9),
    "recon": (0.6, 1.2, 1.8),
    "knn": (0.1, 0.2, 0.4),
    "dyn": (0.1, 0.2, 0.4),
    "regime": (0.35, 0.70, 1.05),
    "vol": (0.3, 0.6, 0.9),
}

REPRESENTATIVE_ANOMALIES: Dict[str, Tuple[str, ...]] = {
    "structural": ("variance", "spike", "contextual"),
    "stocks": (
        "volatility_spike",
        "flash_crash",
        "regime_switch",
        "correlation_breakdown",
        "microstructure_noise",
    ),
}

METRICS = (
    "Precision",
    "Recall",
    "F1",
    "FPR",
    "AUROC",
    "Runtime",
    "PurifyRemovedFraction",
    "PurifyPrecision",
    "PurifyRecall",
)


@dataclass(frozen=True)
class SensitivityConfig:
    config_id: str
    stage: str
    vary_param: str
    level: Any
    d_model: int
    num_heads: int
    ff_dim: int
    lstm_units: int
    lr: float
    purify_q: float
    purify_max_remove: float
    n_neighbors: int
    dyn_lag: int
    smooth_span: int
    forecast_loss_weight: float
    reconstruction_loss_weight: float
    weights: Mapping[str, float]

    def to_flat_dict(self) -> Dict[str, Any]:
        out = {
            "ConfigID": self.config_id,
            "Stage": self.stage,
            "VaryParam": self.vary_param,
            "Level": self.level,
            "d_model": int(self.d_model),
            "num_heads": int(self.num_heads),
            "ff_dim": int(self.ff_dim),
            "lstm_units": int(self.lstm_units),
            "lr": float(self.lr),
            "purify_q": float(self.purify_q),
            "purify_max_remove": float(self.purify_max_remove),
            "n_neighbors": int(self.n_neighbors),
            "dyn_lag": int(self.dyn_lag),
            "smooth_span": int(self.smooth_span),
            "forecast_loss_weight": float(self.forecast_loss_weight),
            "reconstruction_loss_weight": float(self.reconstruction_loss_weight),
            "WeightsJSON": json.dumps(dict(self.weights), sort_keys=True),
        }
        for key in ALL_COMPONENTS:
            out[key] = float(self.weights[key])
        return out


# ---------------------------------------------------------------------------
# Source-default extraction
# ---------------------------------------------------------------------------

def _literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def _function_defaults(fn: ast.FunctionDef) -> Dict[str, Any]:
    args = list(fn.args.args)[1:]  # skip self
    defaults = list(fn.args.defaults)
    offset = len(args) - len(defaults)
    out: Dict[str, Any] = {}
    for i, node in enumerate(defaults):
        out[args[offset + i].arg] = _literal(node)
    return out


def _extract_default_weights(init_fn: ast.FunctionDef) -> Dict[str, float]:
    for node in ast.walk(init_fn):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "weights"
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Is)
            and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value is None
        ):
            continue
        for child in node.body:
            if not isinstance(child, ast.Assign):
                continue
            if any(
                isinstance(target, ast.Name) and target.id == "weights"
                for target in child.targets
            ):
                value = _literal(child.value)
                if isinstance(value, dict):
                    return {str(k): float(v) for k, v in value.items()}
    raise ValueError("Could not extract default score weights from ReGENTAD source")


def extract_defaults(source_path: Path) -> Dict[str, Dict[str, Any]]:
    source_path = Path(source_path)
    tree = ast.parse(source_path.read_text(), filename=str(source_path))
    class_node = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "ReGENTAD"
        ),
        None,
    )
    if class_node is None:
        raise ValueError("Class ReGENTAD was not found in the supplied source")
    functions = {
        node.name: node
        for node in class_node.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"__init__", "fit", "predict"}
    }
    if set(functions) != {"__init__", "fit", "predict"}:
        raise ValueError("Could not locate ReGENTAD __init__, fit, and predict methods")
    return {
        "init": _function_defaults(functions["__init__"]),
        "fit": _function_defaults(functions["fit"]),
        "predict": _function_defaults(functions["predict"]),
        "weights": _extract_default_weights(functions["__init__"]),
    }


def baseline_config(defaults: Mapping[str, Mapping[str, Any]]) -> SensitivityConfig:
    init = defaults["init"]
    fit = defaults["fit"]
    weights = {key: float(defaults["weights"][key]) for key in ALL_COMPONENTS}
    forecast_weight = float(init.get("loss_w_y1", 0.2)) + float(
        init.get("loss_w_y2", 0.8)
    )
    return SensitivityConfig(
        config_id="baseline",
        stage="baseline",
        vary_param="baseline",
        level="baseline",
        d_model=int(init.get("d_model", 128)),
        num_heads=int(init.get("num_heads", 6)),
        ff_dim=int(init.get("ff_dim", 128)),
        lstm_units=int(init.get("lstm_units", 32)),
        lr=float(init.get("lr", 1e-3)),
        purify_q=float(fit.get("purify_q", 0.97)),
        purify_max_remove=float(fit.get("purify_max_remove", 0.30)),
        n_neighbors=int(init.get("n_neighbors", 20)),
        dyn_lag=int(init.get("dyn_lag", 5)),
        smooth_span=int(init.get("smooth_span", 5)),
        forecast_loss_weight=forecast_weight,
        reconstruction_loss_weight=float(init.get("loss_w_recon", 0.5)),
        weights=weights,
    )


# ---------------------------------------------------------------------------
# Config construction
# ---------------------------------------------------------------------------

def build_architecture_configs(base: SensitivityConfig) -> List[SensitivityConfig]:
    keys = list(ARCH_GRID)
    configs: List[SensitivityConfig] = []
    for idx, values in enumerate(itertools.product(*(ARCH_GRID[k] for k in keys))):
        changes = dict(zip(keys, values))
        configs.append(
            replace(
                base,
                config_id=f"arch_{idx:03d}",
                stage="architecture",
                vary_param="full_factorial",
                level="full_factorial",
                **changes,
            )
        )
    return configs


def _ordered_unique(values: Iterable[Any]) -> List[Any]:
    out: List[Any] = []
    for value in values:
        if not any(
            (isinstance(value, float) and isinstance(x, float) and abs(value - x) < 1e-12)
            or value == x
            for x in out
        ):
            out.append(value)
    return out


def build_detector_configs(base: SensitivityConfig) -> List[SensitivityConfig]:
    configs: List[SensitivityConfig] = [
        replace(
            base,
            config_id="detector_baseline",
            stage="detector",
            vary_param="baseline",
            level="baseline",
        )
    ]
    for param, candidate_levels in DETECTOR_GRID.items():
        baseline_level = getattr(base, param)
        levels = _ordered_unique([baseline_level, *candidate_levels])
        for level in levels:
            if level == baseline_level:
                # The single detector_baseline row supplies the default result.
                continue
            configs.append(
                replace(
                    base,
                    config_id=f"detector_{param}_{str(level).replace('.', 'p')}",
                    stage="detector",
                    vary_param=param,
                    level=level,
                    **{param: level},
                )
            )
    return configs


def build_weight_configs(base: SensitivityConfig) -> List[SensitivityConfig]:
    configs: List[SensitivityConfig] = [
        replace(
            base,
            config_id="weights_baseline",
            stage="weights",
            vary_param="baseline",
            level="baseline",
        )
    ]
    for param, candidate_levels in WEIGHT_GRID.items():
        baseline_level = float(base.weights[param])
        levels = _ordered_unique([baseline_level, *candidate_levels])
        for level in levels:
            if abs(float(level) - baseline_level) < 1e-12:
                continue
            new_weights = dict(base.weights)
            new_weights[param] = float(level)
            configs.append(
                replace(
                    base,
                    config_id=f"weight_{param}_{str(level).replace('.', 'p')}",
                    stage="weights",
                    vary_param=param,
                    level=float(level),
                    weights=new_weights,
                )
            )
    return configs


def choose_downstream_architecture(
    architecture_results: pd.DataFrame,
    base: SensitivityConfig,
    source: str,
) -> SensitivityConfig:
    if source == "baseline" or architecture_results.empty:
        return base
    grouped = (
        architecture_results.groupby(
            ["d_model", "num_heads", "ff_dim", "lstm_units", "lr"],
            as_index=False,
        )
        .agg(
            AUROC=("AUROC", "mean"),
            F1=("F1", "mean"),
            Precision=("Precision", "mean"),
            Recall=("Recall", "mean"),
            FPR=("FPR", "mean"),
            Runtime=("Runtime", "mean"),
        )
        .sort_values(
            ["AUROC", "F1", "Precision", "Recall", "FPR", "Runtime"],
            ascending=[False, False, False, False, True, True],
        )
    )
    best = grouped.iloc[0]
    return replace(
        base,
        d_model=int(best["d_model"]),
        num_heads=int(best["num_heads"]),
        ff_dim=int(best["ff_dim"]),
        lstm_units=int(best["lstm_units"]),
        lr=float(best["lr"]),
    )


# ---------------------------------------------------------------------------
# Tracked detector subclass
# ---------------------------------------------------------------------------

def make_tracked_class(base_class: Type[Any]) -> Type[Any]:
    class TrackedReGENTAD(base_class):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.fit_split_: Optional[int] = None
            self.purification_input_n_ = 0
            self.purification_keep_local_: Optional[np.ndarray] = None
            self.purification_removed_local_: Optional[np.ndarray] = None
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

    TrackedReGENTAD.__name__ = "TrackedReGENTAD"
    return TrackedReGENTAD


# ---------------------------------------------------------------------------
# Scenario and execution helpers
# ---------------------------------------------------------------------------

def anomalies_for_profile(protocol: str, profile: str) -> Tuple[str, ...]:
    if profile == "full":
        return PROTOCOLS[protocol].anomalies
    if profile == "representative":
        return REPRESENTATIVE_ANOMALIES[protocol]
    if profile == "minimal":
        return REPRESENTATIVE_ANOMALIES[protocol][:1]
    raise ValueError(f"Unknown profile: {profile}")


def scenario_iterator(
    *,
    protocols: Sequence[str],
    profile: str,
    sample_sizes: Sequence[Tuple[int, int]],
    contamination_rates: Sequence[float],
    reps: int,
) -> Iterable[Dict[str, Any]]:
    for protocol in protocols:
        for anomaly in anomalies_for_profile(protocol, profile):
            for n_normal, n_shock in sample_sizes:
                for contamination in contamination_rates:
                    for rep in range(reps):
                        yield {
                            "Protocol": protocol,
                            "Anomaly": anomaly,
                            "N_Normal": int(n_normal),
                            "N_Shock": int(n_shock),
                            "ContamRate": float(contamination),
                            "Rep": int(rep),
                            "Seed": int(BASE_SEED + rep),
                        }


def checkpoint_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    return (
        str(row["ConfigID"]),
        str(row["Protocol"]),
        str(row["Anomaly"]),
        int(row["N_Normal"]),
        int(row["N_Shock"]),
        round(float(row["ContamRate"]), 8),
        int(row["Seed"]),
        int(row["N_Features"]),
        str(row["EvaluationScheme"]),
    )


def run_one_configuration(
    *,
    detector_class: Type[Any],
    config: SensitivityConfig,
    scenario: Mapping[str, Any],
    n_features: int,
    evaluation_scheme: str,
    eval_buffer: int,
    epochs: int,
    purify_epochs: int,
    batch_size: int,
    rank_top_frac: float,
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

    model = detector_class(
        past_len=PAST_LEN,
        horizon=HORIZON,
        n_features=int(n_features),
        d_model=int(config.d_model),
        num_heads=int(config.num_heads),
        ff_dim=int(config.ff_dim),
        lstm_units=int(config.lstm_units),
        lr=float(config.lr),
        loss_w_y1=float(config.forecast_loss_weight),
        loss_w_y2=0.0,
        loss_w_recon=float(config.reconstruction_loss_weight),
        n_neighbors=int(config.n_neighbors),
        dyn_lag=int(config.dyn_lag),
        smooth_span=int(config.smooth_span),
        weights=dict(config.weights),
        rank_top_frac=float(rank_top_frac),
        rank_min_duration=1,
        rank_dilate=0,
        decision_rule="rank",
        random_state=seed,
        llm_enabled=False,
    )

    started = time.perf_counter()
    model.fit(
        x_train_c,
        y_train_c,
        epochs=int(epochs),
        batch_size=int(batch_size),
        verbose=0,
        purify=True,
        purify_q=float(config.purify_q),
        purify_max_remove=float(config.purify_max_remove),
        purify_epochs=int(purify_epochs),
        purify_iters=1,
    )
    pred, scores, parts = model.predict(
        xp,
        yf,
        return_scores=True,
        return_parts=True,
    )
    runtime = time.perf_counter() - started

    metrics = evaluate_metrics(y_true, pred[eval_idx], scores[eval_idx])
    pmetrics = purification_metrics(model, contam_mask, purify_enabled=True)
    row = {
        **scenario,
        **config.to_flat_dict(),
        "N_Features": int(n_features),
        "EvaluationScheme": evaluation_scheme,
        "EvalNormalWindows": int((y_true == 0).sum()),
        "EvalAnomalyWindows": int((y_true == 1).sum()),
        "DecisionRule": "rank",
        "RankTopFrac": float(rank_top_frac),
        "ScoreParts": ",".join(sorted(parts.keys())),
        "Runtime": float(runtime),
        **metrics,
        **pmetrics,
    }
    return row


def run_stage(
    *,
    stage_name: str,
    configs: Sequence[SensitivityConfig],
    detector_class: Type[Any],
    scenarios: Sequence[Mapping[str, Any]],
    checkpoint_path: Path,
    n_features: int,
    evaluation_scheme: str,
    eval_buffer: int,
    epochs: int,
    purify_epochs: int,
    batch_size: int,
    rank_top_frac: float,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    completed: set[Tuple[Any, ...]] = set()
    if checkpoint_path.exists():
        try:
            existing = pd.read_csv(checkpoint_path)
            rows = existing.to_dict("records")
            completed = {checkpoint_key(row) for row in rows}
            print(f"[{stage_name}] resumed {len(rows)} rows")
        except Exception as exc:
            print(f"[{stage_name}] checkpoint could not be read: {exc}")

    total = len(configs) * len(scenarios)
    counter = 0
    stage_start = time.perf_counter()
    for config in configs:
        for scenario in scenarios:
            counter += 1
            fake = {
                **scenario,
                "ConfigID": config.config_id,
                "N_Features": n_features,
                "EvaluationScheme": evaluation_scheme,
            }
            key = checkpoint_key(fake)
            if key in completed:
                continue
            elapsed = time.perf_counter() - stage_start
            print(
                f"[{stage_name} {counter}/{total}] {config.config_id} | "
                f"{scenario['Protocol']} | {scenario['Anomaly']} | "
                f"contamination={scenario['ContamRate']:.2f} | "
                f"seed={scenario['Seed']} | elapsed={elapsed:.1f}s"
            )
            try:
                row = run_one_configuration(
                    detector_class=detector_class,
                    config=config,
                    scenario=scenario,
                    n_features=n_features,
                    evaluation_scheme=evaluation_scheme,
                    eval_buffer=eval_buffer,
                    epochs=epochs,
                    purify_epochs=purify_epochs,
                    batch_size=batch_size,
                    rank_top_frac=rank_top_frac,
                )
                if row is None:
                    continue
                rows.append(row)
                completed.add(checkpoint_key(row))
                save_csv_atomic(pd.DataFrame(rows), checkpoint_path)
            except Exception as exc:
                print(
                    f"[{stage_name}] ERROR {config.config_id}: "
                    f"{type(exc).__name__}: {exc}"
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def architecture_marginal_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for param in ARCH_GRID:
        for level, subset in df.groupby(param):
            row: Dict[str, Any] = {
                "Stage": "architecture",
                "Component": param,
                "Level": level,
            }
            for metric in METRICS:
                row[metric] = float(subset[metric].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def one_at_a_time_summary(
    df: pd.DataFrame,
    base: SensitivityConfig,
    stage: str,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    baseline_rows = df[df["VaryParam"] == "baseline"]
    if baseline_rows.empty:
        return pd.DataFrame()

    if stage == "detector":
        grids: Mapping[str, Sequence[Any]] = DETECTOR_GRID
        baseline_values = {param: getattr(base, param) for param in grids}
    elif stage == "weights":
        grids = WEIGHT_GRID
        baseline_values = {param: float(base.weights[param]) for param in grids}
    else:
        raise ValueError(stage)

    for param in grids:
        levels = _ordered_unique([baseline_values[param], *grids[param]])
        for level in levels:
            if (
                isinstance(level, (float, np.floating))
                and isinstance(baseline_values[param], (float, np.floating))
                and abs(float(level) - float(baseline_values[param])) < 1e-12
            ) or level == baseline_values[param]:
                subset = baseline_rows
            else:
                subset = df[
                    (df["VaryParam"] == param)
                    & (pd.to_numeric(df["Level"], errors="coerce").round(12)
                       == round(float(level), 12))
                ]
            if subset.empty:
                continue
            row = {"Stage": stage, "Component": param, "Level": level}
            for metric in METRICS:
                row[metric] = float(subset[metric].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def config_summary(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "ConfigID",
        "Stage",
        "VaryParam",
        "Level",
        "d_model",
        "num_heads",
        "ff_dim",
        "lstm_units",
        "lr",
        "purify_q",
        "purify_max_remove",
        "n_neighbors",
        "dyn_lag",
        "smooth_span",
        "forecast_loss_weight",
        "reconstruction_loss_weight",
        *ALL_COMPONENTS,
    ]
    return (
        df.groupby(group_cols, as_index=False)[list(METRICS)]
        .mean(numeric_only=True)
        .sort_values(
            ["AUROC", "F1", "Precision", "Recall", "FPR", "Runtime"],
            ascending=[False, False, False, False, True, True],
        )
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sensitivity analysis for corrected no-refinement ReGEN-TAD"
    )
    parser.add_argument("--regentad", type=Path, default=DEFAULT_REGENTAD)
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("architecture", "detector", "weights"),
        default=["architecture", "detector", "weights"],
    )
    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=tuple(PROTOCOLS),
        default=["structural", "stocks"],
    )
    parser.add_argument(
        "--profile",
        choices=("minimal", "representative", "full"),
        default="representative",
    )
    parser.add_argument(
        "--sample-sizes",
        nargs="+",
        type=parse_sample_size,
        default=[(200, 20), (500, 100)],
        metavar="N_NORMAL:N_SHOCK",
    )
    parser.add_argument(
        "--contamination-rates",
        nargs="+",
        type=float,
        default=[0.01, 0.15],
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
    parser.add_argument("--rank-top-frac", type=float, default=DEFAULT_RANK_TOP_FRAC)
    parser.add_argument(
        "--downstream-architecture",
        choices=("baseline", "best"),
        default="baseline",
        help=(
            "Architecture used for detector and weight sensitivity. Baseline is "
            "preferred for one-factor-at-a-time interpretation."
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    if args.reps < 1:
        parser.error("--reps must be at least 1")
    if not all(0 <= rate < 1 for rate in args.contamination_rates):
        parser.error("contamination rates must be in [0, 1)")

    if args.fast:
        args.stages = [args.stages[0]]
        args.protocols = [args.protocols[0]]
        args.profile = "minimal"
        args.sample_sizes = [(200, 20)]
        args.contamination_rates = [0.10]
        args.reps = 1
        args.n_features = min(args.n_features, 20)
        args.epochs = min(args.epochs, 3)
        args.purify_epochs = min(args.purify_epochs, 2)

    defaults = extract_defaults(args.regentad)
    base = baseline_config(defaults)
    raw_class = load_regentad_class(
        args.regentad,
        "regentad_no_refinement_sensitivity_runtime",
    )
    detector_class = make_tracked_class(raw_class)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "regentad_source": str(Path(args.regentad).resolve()),
        "stages": list(args.stages),
        "protocols": list(args.protocols),
        "profile": args.profile,
        "sample_sizes": [list(x) for x in args.sample_sizes],
        "contamination_rates": list(args.contamination_rates),
        "reps": args.reps,
        "n_features": args.n_features,
        "evaluation": args.evaluation,
        "eval_buffer": args.eval_buffer,
        "epochs": args.epochs,
        "purify_epochs": args.purify_epochs,
        "rank_top_frac": args.rank_top_frac,
        "downstream_architecture": args.downstream_architecture,
        "baseline": base.to_flat_dict(),
        "architecture_grid": ARCH_GRID,
        "detector_grid": DETECTOR_GRID,
        "weight_grid": WEIGHT_GRID,
    }
    (args.out_dir / "sensitivity_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=list)
    )

    scenarios = list(
        scenario_iterator(
            protocols=args.protocols,
            profile=args.profile,
            sample_sizes=args.sample_sizes,
            contamination_rates=args.contamination_rates,
            reps=args.reps,
        )
    )

    stage_results: Dict[str, pd.DataFrame] = {}

    if "architecture" in args.stages:
        arch_configs = build_architecture_configs(base)
        if args.fast:
            arch_configs = arch_configs[:2]
        stage_results["architecture"] = run_stage(
            stage_name="architecture",
            configs=arch_configs,
            detector_class=detector_class,
            scenarios=scenarios,
            checkpoint_path=args.out_dir / "checkpoint_architecture.csv",
            n_features=args.n_features,
            evaluation_scheme=args.evaluation,
            eval_buffer=args.eval_buffer,
            epochs=args.epochs,
            purify_epochs=args.purify_epochs,
            batch_size=args.batch_size,
            rank_top_frac=args.rank_top_frac,
        )
    else:
        arch_path = args.out_dir / "checkpoint_architecture.csv"
        stage_results["architecture"] = (
            pd.read_csv(arch_path) if arch_path.exists() else pd.DataFrame()
        )

    downstream_base = choose_downstream_architecture(
        stage_results["architecture"],
        base,
        args.downstream_architecture,
    )
    print(
        "[downstream] architecture = "
        f"d={downstream_base.d_model}, heads={downstream_base.num_heads}, "
        f"ff={downstream_base.ff_dim}, lstm={downstream_base.lstm_units}, "
        f"lr={downstream_base.lr:g}"
    )

    if "detector" in args.stages:
        detector_configs = build_detector_configs(downstream_base)
        if args.fast:
            detector_configs = detector_configs[:3]
        stage_results["detector"] = run_stage(
            stage_name="detector",
            configs=detector_configs,
            detector_class=detector_class,
            scenarios=scenarios,
            checkpoint_path=args.out_dir / "checkpoint_detector.csv",
            n_features=args.n_features,
            evaluation_scheme=args.evaluation,
            eval_buffer=args.eval_buffer,
            epochs=args.epochs,
            purify_epochs=args.purify_epochs,
            batch_size=args.batch_size,
            rank_top_frac=args.rank_top_frac,
        )

    if "weights" in args.stages:
        weight_configs = build_weight_configs(downstream_base)
        if args.fast:
            weight_configs = weight_configs[:3]
        stage_results["weights"] = run_stage(
            stage_name="weights",
            configs=weight_configs,
            detector_class=detector_class,
            scenarios=scenarios,
            checkpoint_path=args.out_dir / "checkpoint_weights.csv",
            n_features=args.n_features,
            evaluation_scheme=args.evaluation,
            eval_buffer=args.eval_buffer,
            epochs=args.epochs,
            purify_epochs=args.purify_epochs,
            batch_size=args.batch_size,
            rank_top_frac=args.rank_top_frac,
        )

    nonempty = [df for df in stage_results.values() if not df.empty]
    if not nonempty:
        raise SystemExit("No sensitivity runs completed.")
    all_results = pd.concat(nonempty, ignore_index=True, sort=False)
    save_csv_atomic(all_results, args.out_dir / "sensitivity_raw_all.csv")

    marginal_tables: List[pd.DataFrame] = []
    if not stage_results.get("architecture", pd.DataFrame()).empty:
        marginal_tables.append(
            architecture_marginal_summary(stage_results["architecture"])
        )
    if not stage_results.get("detector", pd.DataFrame()).empty:
        marginal_tables.append(
            one_at_a_time_summary(
                stage_results["detector"], downstream_base, "detector"
            )
        )
    if not stage_results.get("weights", pd.DataFrame()).empty:
        marginal_tables.append(
            one_at_a_time_summary(
                stage_results["weights"], downstream_base, "weights"
            )
        )
    marginal = pd.concat(marginal_tables, ignore_index=True, sort=False)
    save_csv_atomic(marginal, args.out_dir / "sensitivity_marginal_summary.csv")

    configs = config_summary(all_results)
    save_csv_atomic(configs, args.out_dir / "sensitivity_config_summary.csv")
    save_csv_atomic(configs.head(20), args.out_dir / "top_20_configs_by_auroc.csv")

    purification = (
        all_results.groupby(
            ["Stage", "VaryParam", "Level", "purify_q", "purify_max_remove"],
            as_index=False,
        )[
            [
                "PurifyRemovedFraction",
                "PurifyPrecision",
                "PurifyRecall",
            ]
        ]
        .mean(numeric_only=True)
        .sort_values(["Stage", "VaryParam", "Level"])
    )
    save_csv_atomic(
        purification,
        args.out_dir / "sensitivity_purification_diagnostics.csv",
    )

    print("\n[done] Marginal sensitivity summary:")
    print(
        marginal[
            [
                "Stage",
                "Component",
                "Level",
                "Precision",
                "Recall",
                "F1",
                "FPR",
                "AUROC",
                "PurifyRemovedFraction",
                "PurifyPrecision",
                "PurifyRecall",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(f"\nOutputs written to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()

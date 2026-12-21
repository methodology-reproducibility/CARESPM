"""Data generation, truth masks, scoring, decisions, and localization metrics.

No TensorFlow is imported in this module. Generators are NEW controlled DGPs,
not the unavailable generators behind previously uploaded detection CSVs.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

COMPONENTS = ("err", "recon", "knn", "dyn", "regime", "vol")
METHODS = ("CARESPM", "Departure_only", "Sensitivity_only", "Reconstruction_error", "Random_expected")


def stable_seed(*parts: Any) -> int:
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little") % (2**31 - 1)


def fingerprint(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def clean_json(obj: Any) -> Any:
    """Convert NumPy values and nonfinite numbers to interoperable JSON."""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    if isinstance(obj, np.generic):
        return clean_json(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(clean_json(obj), f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def validate_config(c: dict) -> None:
    positive = ["p", "n_groups", "replicates", "train_points", "calibration_points",
                "monitor_points", "past_len", "horizon", "duration", "attribution_stride"]
    for k in positive:
        if not isinstance(c[k], int) or c[k] < 1:
            raise ValueError(f"{k} must be a positive integer.")
    if c.get("schema_version") != 1:
        raise ValueError("Unsupported configuration schema_version.")
    if c["n_groups"] > c["p"]:
        raise ValueError("n_groups cannot exceed p.")
    if len(set(c["families"])) != len(c["families"]):
        raise ValueError("Duplicate families are not allowed.")
    for family in c["families"]:
        if family not in ("structural", "stock_like", "empirical"):
            raise ValueError(f"Unknown family {family}.")
    for k in ("group_sizes", "strengths", "layouts", "anomaly_types"):
        if not c[k] or len(c[k]) != len(set(c[k])):
            raise ValueError(f"{k} must be nonempty and contain no duplicates.")
    if any(not isinstance(s, int) or not 0 < s < c["p"] for s in c["group_sizes"]):
        raise ValueError("Every group_size must be an integer in [1,p-1].")
    if any(x <= 0 for x in c["strengths"]):
        raise ValueError("Strengths must be positive; include_null adds the no-injection control.")
    if set(c["anomaly_types"]) - {"mean_shift", "volatility", "trend", "jump_bursts"}:
        raise ValueError("Unsupported anomaly type.")
    if set(c["layouts"]) - {"clustered", "dispersed"}:
        raise ValueError("Layouts must be clustered or dispersed.")
    if "clustered" in c["layouts"] and any(f != "empirical" for f in c["families"]):
        if max(c["group_sizes"]) > math.ceil(c["p"] / c["n_groups"]):
            raise ValueError("A clustered support must fit within a simulated group.")
    L, H = c["past_len"], c["horizon"]
    for name in ("train_points", "calibration_points", "monitor_points"):
        if c[name] < L + H + c["scoring"]["dyn_lag"] + 5:
            raise ValueError(f"{name} is too short for the requested windows/history.")
    if not L + c["decision"]["min_history"] <= c["onset_min"] <= c["onset_max"]:
        raise ValueError("onset_min/onset_max must allow pre-injection history.")
    if c["onset_max"] + c["duration"] + L + H > c["monitor_points"]:
        raise ValueError("Monitoring data must include the episode and a full post-episode window.")
    if not 0 < c["jump_probability"] <= 1:
        raise ValueError("jump_probability must be in (0,1].")
    if not 0 <= c["train_contamination"] < 1:
        raise ValueError("train_contamination must be in [0,1).")
    d = c["decision"]
    if set(d["rules"]) - {"rank", "threshold", "static_calibration"}:
        raise ValueError("Unknown decision rule.")
    if not 0 < d["alpha"] < 1 or not 0 <= d["quantile_buffer"]:
        raise ValueError("Invalid alpha or quantile_buffer.")
    if not 0 < d["quantile_cap"] < 1 or not 0 < d["rank_fraction"] < 1:
        raise ValueError("Quantile cap and rank fraction must lie in (0,1).")
    if not 1 <= d["min_history"] <= d["window"] or d["persistence"] < 1:
        raise ValueError("Invalid history or persistence settings.")
    fit = c["fit"]
    if min(fit["epochs"], fit["purify_epochs"], fit["batch_size"], fit["inference_batch_size"],
           fit["checkpoint_every_epochs"]) < 1:
        raise ValueError("Epochs and batch/checkpoint settings must be positive.")
    if not 0 < fit["purify_q"] < 1 or not 0 <= fit["purify_max_remove"] < 1:
        raise ValueError("Invalid purification quantile/removal cap.")
    score = c["scoring"]
    if set(score["weights"]) != set(COMPONENTS) or min(score["weights"].values()) < 0:
        raise ValueError("Provide six nonnegative scoring weights.")
    if sum(score["weights"].values()) == 0 or min(score["iqr_floor"], score["ridge"], score["attribution_epsilon"]) <= 0:
        raise ValueError("Weights must not all be zero; numerical stabilizers must be positive.")
    if score["dyn_lag"] < 1 or score["smooth_span"] < 1 or score["n_neighbors"] < 1:
        raise ValueError("Invalid dynamic lag, smoothing span, or neighbor count.")
    net = c["network"]
    if min(net["forecast_weight"], net["reconstruction_weight"], net["latent_l2"]) < 0:
        raise ValueError("Loss weights must be nonnegative.")
    if net["forecast_weight"] + net["reconstruction_weight"] == 0:
        raise ValueError("At least one prediction/reconstruction loss weight must be positive.")
    if c["runtime"]["export_every_cases"] < 1 or c["runtime"]["max_attempts"] < 1:
        raise ValueError("Invalid export/retry settings.")


def unit_specs(c: dict):
    for family in c["families"]:
        for rep in range(c["replicates"]):
            yield {"unit_id": f"{family}_rep{rep:04d}", "family": family, "replicate": rep,
                   "unit_seed": stable_seed(c["seed"], family, rep, "baseline")}


def case_specs(c: dict, unit: dict):
    if c["include_null"]:
        yield {**unit, "case_id": unit["unit_id"] + "_null", "anomaly": "none", "group_size": 0,
               "layout": "none", "strength": 0.0, "case_seed": stable_seed(unit["unit_seed"], "null")}
    for anomaly in c["anomaly_types"]:
        for layout in c["layouts"]:
            for size in c["group_sizes"]:
                for strength in c["strengths"]:
                    spec = {**unit, "anomaly": anomaly, "group_size": int(size), "layout": layout,
                            "strength": float(strength)}
                    spec["case_seed"] = stable_seed(unit["unit_seed"], anomaly, layout, size, strength)
                    spec["case_id"] = unit["unit_id"] + "_" + fingerprint(spec)[:16]
                    yield spec


def _synthetic_panel(c: dict, family: str, rng: np.random.Generator):
    p, ng = c["p"], c["n_groups"]
    groups = np.arange(p) % ng
    rng.shuffle(groups)  # Do not systematically favor low feature indices in ties.
    load_m = rng.uniform(0.35, 0.65, p)
    load_g = rng.uniform(0.50, 0.80, p)
    scales = rng.uniform(0.7, 1.3, p)
    n = c["train_points"] + c["calibration_points"] + c["monitor_points"]
    n_total = n + c["burn_in"]
    out = np.empty((n_total, p), dtype=np.float64)
    if family == "structural":
        market = 0.0
        factors = np.zeros(ng)
        idio = np.zeros(p)
        for t in range(n_total):
            old_f, old_idio = factors.copy(), idio.copy()
            market = 0.65 * market + np.sqrt(1-0.65**2) * rng.normal()
            factors = 0.50 * factors + 0.20 * market + 0.70 * rng.normal(size=ng)
            idio = 0.25 * idio + 0.85 * rng.normal(size=p)
            nonlinear = 0.20 * np.tanh(old_f[groups]) * old_idio
            out[t] = scales * (load_m * market + load_g * factors[groups] + 0.75 * idio + nonlinear)
    elif family == "stock_like":
        # Standardized Student-t innovations and GARCH(1,1) innovation variances.
        m = 1 + ng + p
        var = np.ones(m)
        innovation = np.zeros(m)
        latent = np.zeros(m)
        phi = np.r_[0.12, np.repeat(0.10, ng), np.repeat(0.05, p)]
        for t in range(n_total):
            var = 0.03 + 0.08 * innovation**2 + 0.89 * var
            innovation = np.sqrt(var) * rng.standard_t(5, size=m) / np.sqrt(5/3)
            latent = phi * latent + innovation
            out[t] = scales * (load_m * latent[0] + load_g * latent[1:1+ng][groups]
                               + 0.70 * latent[1+ng:])
    else:
        raise ValueError(f"Not a synthetic family: {family}")
    return out[c["burn_in"]:], groups, np.array([f"x{j+1:03d}" for j in range(p)]), {}


def _empirical_panel(c: dict, rng: np.random.Generator):
    e = c["empirical"]
    df = pd.read_csv(e["returns_csv"])
    dates = None
    if e.get("date_column"):
        datecol = e["date_column"]
        dates = pd.to_datetime(df.pop(datecol), errors="raise")
        if dates.duplicated().any() or not dates.is_monotonic_increasing:
            raise ValueError("Empirical dates must be unique and increasing.")
    df = df.apply(pd.to_numeric, errors="raise")
    values = df.to_numpy(dtype=float)
    if values.shape[1] != c["p"] or not np.isfinite(values).all():
        raise ValueError("Returns CSV must contain p finite numeric feature columns (no imputation is done).")
    groups_df = pd.read_csv(e["groups_csv"], dtype=str)
    if not {"feature", "group"}.issubset(groups_df.columns) or groups_df["feature"].duplicated().any():
        raise ValueError("groups_csv requires unique feature and group columns.")
    group_map = groups_df.set_index("feature")["group"]
    if set(df.columns) - set(group_map.index):
        raise ValueError("Every returns column must have a group label.")
    labels = group_map.loc[df.columns].to_numpy(dtype=str)
    groups, names = pd.factorize(labels, sort=True)
    nref = c["train_points"] + c["calibration_points"]
    available = len(values) - nref - c["monitor_points"]
    if available < 0:
        raise ValueError("Empirical CSV is too short for disjoint training/calibration/monitoring blocks.")
    start = nref + int(rng.integers(available+1))
    selected = np.concatenate([values[:nref], values[start:start+c["monitor_points"]]], axis=0)
    metadata = {"empirical_monitor_start_row": start, "empirical_monitor_end_row": start+c["monitor_points"]-1,
                "empirical_group_names": names.tolist(), "inference_scope": "conditional_on_supplied_panel"}
    if dates is not None:
        metadata.update(monitor_start_date=str(dates.iloc[start]), monitor_end_date=str(dates.iloc[start+c["monitor_points"]-1]))
    return selected, groups, df.columns.to_numpy(dtype=str), metadata


def build_baseline(c: dict, unit: dict) -> dict:
    rng = np.random.default_rng(unit["unit_seed"])
    if unit["family"] == "empirical":
        panel, groups, features, meta = _empirical_panel(c, rng)
    else:
        panel, groups, features, meta = _synthetic_panel(c, unit["family"], rng)
        meta["inference_scope"] = "new_independent_simulated_reference_and_monitoring_sequence"
    ntr, ncal = c["train_points"], c["calibration_points"]
    train = panel[:ntr].copy()
    sigma_clean = train.std(axis=0, ddof=0)
    if c["train_contamination"] > 0:
        # Inject point contamination only into training; its mask is not supplied to fitting.
        count = int(np.floor(c["train_contamination"] * ntr))
        rows = rng.choice(ntr, size=count, replace=False)
        train[rows] += c["contamination_strength"] * sigma_clean * rng.choice([-1., 1.], (count, c["p"]))
    # Scaling uses only the observed training segment, before purification.
    center = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0, ddof=0), c["scoring"]["attribution_epsilon"])
    standardized = (panel - center) / scale
    standardized[:ntr] = (train-center)/scale
    if not np.isfinite(standardized).all():
        raise FloatingPointError("Nonfinite generated or standardized data.")
    return {"train": standardized[:ntr].astype(np.float32),
            "cal": standardized[ntr:ntr+ncal].astype(np.float32),
            "monitor": standardized[ntr+ncal:].astype(np.float32),
            "groups": np.asarray(groups, dtype=np.int32), "features": features,
            "scaler_mean": center, "scaler_scale": scale, "metadata": meta}


def windows(values: np.ndarray, L: int, H: int):
    n = len(values) - L - H + 1
    if n < 1:
        raise ValueError("Not enough observations for windows.")
    origins = np.arange(L-1, len(values)-H)
    X = np.stack([values[i:i+L] for i in range(n)]).astype(np.float32)
    F = np.stack([values[i+L:i+L+H] for i in range(n)]).astype(np.float32)
    return X, F, origins


def choose_support(c: dict, case: dict, groups: np.ndarray):
    # A given size/layout/replicate uses the SAME support across types and strengths.
    rng = np.random.default_rng(stable_seed(case["unit_seed"], "support", case["layout"], case["group_size"]))
    k = case["group_size"]
    distinct = np.unique(groups)
    if case["layout"] == "clustered":
        eligible = [g for g in distinct if np.sum(groups == g) >= k]
        if not eligible:
            raise ValueError(f"No group contains {k} variables. Change group_sizes or group metadata.")
        g = rng.choice(eligible)
        return np.sort(rng.choice(np.flatnonzero(groups == g), size=k, replace=False))
    buckets = {int(g): list(rng.permutation(np.flatnonzero(groups == g))) for g in distinct}
    order = list(rng.permutation(distinct))
    result = []
    while len(result) < k:
        for g in order:
            if buckets[int(g)]:
                result.append(buckets[int(g)].pop())
                if len(result) == k:
                    break
    return np.sort(np.array(result, dtype=int))


def inject(c: dict, case: dict, baseline: dict):
    clean = baseline["monitor"]
    changed = clean.copy()
    mask = np.zeros_like(changed, dtype=bool)
    if case["anomaly"] == "none":
        return changed, mask, np.array([], dtype=int), -1, -1
    S = choose_support(c, case, baseline["groups"])
    rng = np.random.default_rng(stable_seed(case["unit_seed"], "injection", case["anomaly"], case["layout"], case["group_size"]))
    start_rng = np.random.default_rng(stable_seed(case["unit_seed"], "onset", case["layout"], case["group_size"]))
    start = int(start_rng.integers(c["onset_min"], c["onset_max"]+1))
    end = start+c["duration"]  # half-open
    sigma = np.maximum(baseline["train"].std(axis=0), c["scoring"]["attribution_epsilon"])[S]
    mean = baseline["train"].mean(axis=0)[S]
    block = clean[start:end, S].copy()
    a = case["strength"]
    sign = rng.choice([-1., 1.])
    if case["anomaly"] == "mean_shift":
        modified = block + sign*a*sigma
    elif case["anomaly"] == "volatility":
        modified = mean + (1+a)*(block-mean)
    elif case["anomaly"] == "trend":
        modified = block + sign*a*np.linspace(1/c["duration"], 1., c["duration"])[:,None]*sigma
    else:
        jumps = rng.uniform(size=block.shape) < c["jump_probability"]
        sizes = (0.5+rng.exponential(size=block.shape))*a*sigma
        signs = rng.choice([-1., 1.], size=block.shape)
        modified = block+jumps*signs*sizes
    changed[np.ix_(np.arange(start,end),S)] = modified
    # Actual, not merely intended, support: handles sparse jumps/cancelled float changes.
    mask = changed != clean
    other = np.setdiff1d(np.arange(c["p"]),S)
    assert np.array_equal(changed[:,other],clean[:,other])
    assert not mask[:start].any() and not mask[end:].any()
    return changed, mask, S, start, end


def support_windows(mask: np.ndarray, L: int, H: int):
    n = len(mask)-L-H+1
    past = np.stack([mask[i:i+L].any(axis=0) for i in range(n)])
    future = np.stack([mask[i+L:i+L+H].any(axis=0) for i in range(n)])
    return past, future


def ewma(values: np.ndarray, span: float, initial: float | None = None):
    values = np.asarray(values, dtype=float)
    out = np.empty(len(values), dtype=float)
    rho = 2/(span+1)
    state = initial
    for i, value in enumerate(values):
        state = float(value) if state is None else rho*float(value)+(1-rho)*state
        out[i] = state
    return out


class ScoreCalibrator:
    """Six supplied diagnostics with a documented causal, carried-state startup.

    Calibration's first ell windows are excluded rather than backfilled. Monitor
    dynamics and EWMA start from observed calibration state. Rolling decision
    limits, unlike diagnostic state, start with no monitoring-score history.
    """
    def __init__(self, c: dict):
        self.c = c

    def raw(self, X, F, forecast, reconstruction, Z, prior_Z=None):
        cfg = self.c["scoring"]
        ell = cfg["dyn_lag"]
        history = np.empty((0,Z.shape[1])) if prior_Z is None else prior_Z[-ell:]
        zall = np.concatenate([history,Z])
        dyn = np.zeros(len(Z))
        offset = len(history)
        for i in range(len(Z)):
            pos = i+offset
            if pos >= ell:
                dyn[i] = np.sum((zall[pos]-zall[pos-ell:pos].mean(axis=0))**2)
        resid = np.asarray(F, dtype=float)-forecast
        delta = Z-self.mu
        regime = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",delta,self.inv_cov,delta),0))
        knn = self.neighbors.kneighbors(Z, return_distance=True)[0].mean(axis=1)
        v = np.column_stack([np.mean(resid**2,axis=(1,2)), np.mean((X-reconstruction)**2,axis=(1,2)),
                             knn, dyn, regime, np.std(resid,axis=(1,2),ddof=0)])
        if not np.isfinite(v).all():
            raise FloatingPointError("Nonfinite diagnostic.")
        return v

    def fit(self,X,F,pred):
        forecast,rec,Z = pred
        cfg = self.c["scoring"]
        self.mu = Z.mean(axis=0)
        cov = np.atleast_2d(np.cov(Z, rowvar=False)) + cfg["ridge"]*np.eye(Z.shape[1])
        self.inv_cov = np.linalg.pinv(cov)
        self.neighbors = NearestNeighbors(n_neighbors=min(cfg["n_neighbors"], len(Z))).fit(Z)
        ell = cfg["dyn_lag"]
        raw = self.raw(X,F,forecast,rec,Z)
        logged = np.log1p(raw[ell:])
        self.med = np.median(logged,axis=0)
        self.iqr = np.maximum(np.quantile(logged,.75,axis=0)-np.quantile(logged,.25,axis=0),cfg["iqr_floor"])
        self.weights = np.array([cfg["weights"][k] for k in COMPONENTS])
        scores = ewma((np.abs((logged-self.med)/self.iqr)*self.weights).mean(axis=1),cfg["smooth_span"])
        self.prior_Z = Z[-ell:].copy()
        self.prior_S = float(scores[-1])
        warmup = int(cfg["calibration_score_warmup"])
        if len(scores) <= warmup+5:
            raise ValueError("Not enough calibration scores after warmup.")
        self.cal_scores = scores[warmup:]
        return raw

    def evaluate(self,X,F,pred):
        raw = self.raw(X,F,*pred,prior_Z=self.prior_Z)
        logged = np.log1p(raw)
        standardized = np.abs((logged-self.med)/self.iqr)
        weighted = standardized*self.weights
        C = weighted.mean(axis=1)
        S = ewma(C,self.c["scoring"]["smooth_span"],self.prior_S)
        return {"raw":raw,"standardized":standardized,"weighted":weighted,"C":C,"S":S}


def causal_persistence(raw: np.ndarray, required: int):
    out = np.zeros(len(raw),dtype=np.int8)
    streak = 0
    for i,b in enumerate(raw):
        streak = streak+1 if b else 0
        out[i] = int(streak >= required)
    return out


def decisions(scores: np.ndarray, c: dict, cal_scores: np.ndarray):
    d = c["decision"]
    out = {}
    for rule in d["rules"]:
        if rule == "rank":
            b = max(1,min(len(scores),math.ceil(d["rank_fraction"]*len(scores))))
            initial = np.zeros(len(scores),dtype=np.int8)
            initial[np.argsort(scores,kind="stable")[-b:]] = 1
            # Fixed-budget ranking is not postprocessed or called an online signal.
            out[rule] = {"initial":initial,"reported":initial.copy(),"limits":np.full(len(scores),np.nan),"budget":b}
        else:
            nu = min(d["quantile_cap"],1-d["alpha"]+d["quantile_buffer"])
            limits = np.full(len(scores),np.inf)
            if rule == "static_calibration":
                limits[:] = np.quantile(cal_scores,nu)
            else:
                for i in range(d["min_history"],len(scores)):
                    limits[i] = np.quantile(scores[max(0,i-d["window"]):i],nu)
            initial = (scores >= limits).astype(np.int8)
            reported = causal_persistence(initial,d["persistence"])
            out[rule] = {"initial":initial,"reported":reported,"limits":limits,"budget":None}
    return out


def top_order(score: np.ndarray, tie_breakers: np.ndarray):
    """Uniform prespecified random tie breaking, shared by methods at each window."""
    return np.lexsort((tie_breakers,-np.asarray(score)))


def localization_metrics(score, truth, budgets, tie_breakers, random_expected=False):
    truth = np.asarray(truth,dtype=bool)
    m,p = int(truth.sum()),len(truth)
    names = ["MR","AMR","AveragePrecision","AttributionMass","ZeroVector"]
    names += [f"PrecisionAt{k}" for k in budgets]+[f"RecallAt{k}" for k in budgets]
    if not 0 < m < p:
        return {k:np.nan for k in names}
    if random_expected:
        result = {"MR":m/p,"AMR":0.,"AveragePrecision":np.nan,"AttributionMass":m/p,"ZeroVector":np.nan}
        for k in budgets:
            keff = min(k,p)
            result[f"PrecisionAt{k}"] = m/p
            result[f"RecallAt{k}"] = keff/p
        return result
    score = np.asarray(score,dtype=float)
    if not np.isfinite(score).all() or np.any(score < 0):
        raise ValueError("Attribution scores must be finite and nonnegative.")
    order = top_order(score,tie_breakers)
    mr = float(truth[order[:m]].sum()/m)
    total = float(score.sum())
    result = {"MR":mr,"AMR":(mr-m/p)/(1-m/p),
              "AveragePrecision":float(average_precision_score(truth,score)),
              "AttributionMass":float(score[truth].sum()/total) if total>0 else 0.,
              "ZeroVector":float(total==0)}
    for k in budgets:
        keff = min(k,p)
        hit = int(truth[order[:keff]].sum())
        result[f"PrecisionAt{k}"] = hit/keff
        result[f"RecallAt{k}"] = hit/m
    return result


def detection_metrics(case,c,origins,input_support,future_support,decision,start,end,scores):
    y = input_support.any(axis=1)|future_support.any(axis=1)
    reported = decision["reported"].astype(bool)
    tp,fp = int((reported&y).sum()),int((reported&~y).sum())
    fn,tn = int((~reported&y).sum()),int((~reported&~y).sum())
    precision = tp/(tp+fp) if tp+fp else np.nan
    recall = tp/(tp+fn) if tp+fn else np.nan
    f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan
    fpr = fp/(fp+tn) if fp+tn else np.nan
    indexes = np.flatnonzero(reported&y)
    first = int(indexes[0]) if len(indexes) else -1
    delay = float(origins[first]+c["horizon"]-start) if first>=0 and decision["rule"]!="rank" else np.nan
    pre = (origins+c["horizon"] < start) if start>=0 else np.ones(len(origins),dtype=bool)
    result = {**case,"decision_rule":decision["rule"],"TP":tp,"FP":fp,"FN":fn,"TN":tn,
              "Precision":precision,"Recall":recall,"F1":f1,"FPR":fpr,
              "AUROC":float(roc_auc_score(y,scores)) if 0<y.sum()<len(y) else np.nan,
              "FlagFraction":float(reported.mean()),"AnyFalseAlert":int(fp>0),
              "PreEpisodeAnyAlert":int(np.any(reported&pre)),
              "EpisodeDetected":int(first>=0) if case["anomaly"]!="none" else np.nan,
              "DetectionDelay":delay,"FirstDetectedOrigin":int(origins[first]) if first>=0 else None,
              "FirstDetectedDecisionTime":int(origins[first]+c["horizon"]) if first>=0 and decision["rule"]!="rank" else None,
              "FirstDetectedForecastOnly":int(not input_support[first].any()) if first>=0 else None,
              "first_true_flag_index":first,"EpisodeStart":start,"EpisodeEndExclusive":end,
              "RankBudget":decision["budget"],"n_windows":len(origins)}
    return result


def finite_mean(values):
    x = np.asarray(values,dtype=float)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else np.nan


def evaluate_case(c,case,baseline,net_predict,attribution_engine,calibrator,raw_path=None):
    """Evaluate every attribution rule on the same fit, injection, and windows."""
    import time
    started = time.monotonic()
    monitor,mask,S,start,end = inject(c,case,baseline)
    X,F,origins = windows(monitor,c["past_len"],c["horizon"])
    past,future = support_windows(mask,c["past_len"],c["horizon"])
    pred = net_predict(X)
    score = calibrator.evaluate(X,F,pred)
    rules = decisions(score["S"],c,calibrator.cal_scores)
    detection = []
    for rule,value in rules.items():
        value["rule"] = rule
        detection.append(detection_metrics(case,c,origins,past,future,value,start,end,score["S"]))
    eligible = (past.sum(axis=1)>0)&(past.sum(axis=1)<c["p"])
    sampled = np.flatnonzero(eligible)[::c["attribution_stride"]]
    full = sampled[(origins[sampled]-c["past_len"]+1 >= start)&(origins[sampled]<end)]
    scopes = [("input_overlap","none",sampled),("input_full_episode","none",full)]
    selected = set(sampled.tolist())
    for det in detection:
        rule = det["decision_rule"]
        flags = rules[rule]["reported"].astype(bool)
        flagged = sampled[flags[sampled]]
        first = det["first_true_flag_index"]
        first_indices = np.array([first],dtype=int) if first>=0 and eligible[first] else np.array([],dtype=int)
        localizable = np.flatnonzero(flags&eligible)
        first_local = localizable[:1]
        scopes += [("flagged_input_overlap",rule,flagged),("first_true_signal",rule,first_indices),
                   ("first_localizable_signal",rule,first_local)]
        selected.update(first_indices.tolist())
        selected.update(first_local.tolist())
        if first >= 0:
            selected.add(first)  # Save forecast-only first-signal evidence, but do not score it as input recovery.
    selected = np.array(sorted(selected),dtype=int)
    methods = list(METHODS)
    if c["randomized_sanity"]:
        methods.append("Randomized_CARESPM")
    attrs = attribution_engine.compute(X[selected]) if len(selected) else {}
    scores_lookup = {int(window):pos for pos,window in enumerate(selected)}
    perwindow = {method:{} for method in methods}
    for pos,index in enumerate(selected):
        tie = np.random.default_rng(stable_seed(case["case_seed"],"ties",int(index))).uniform(size=c["p"])
        for method in methods:
            perwindow[method][int(index)] = localization_metrics(
                None if method=="Random_expected" else attrs[method][pos],past[index],
                c["attribution_budgets"],tie,method=="Random_expected")
    rows=[]
    for scope,rule,indexes in scopes:
        for method in methods:
            metrics = [perwindow[method][int(i)] for i in indexes]
            names = ["MR","AMR","AveragePrecision","AttributionMass","ZeroVector"]
            names += [f"PrecisionAt{k}" for k in c["attribution_budgets"]]+[f"RecallAt{k}" for k in c["attribution_budgets"]]
            row = {"scope":scope,"decision_rule":rule,"method":method,"n_attribution_windows":len(indexes),
                   "MeanActiveSupport":float(past[indexes].sum(axis=1).mean()) if len(indexes) else np.nan,
                   "ChanceMR":float((past[indexes].sum(axis=1)/c["p"]).mean()) if len(indexes) else np.nan}
            row.update({name:finite_mean([m[name] for m in metrics]) for name in names})
            rows.append(row)
    if case["anomaly"] == "none":
        rows = [{"scope":"no_injection_control","decision_rule":d["decision_rule"],"method":"not_applicable", "n_attribution_windows":0} for d in detection]
    if raw_path is not None:
        arrays = {"origins":origins,"decision_times":origins+c["horizon"],
                  "injection_mask":mask,"intended_support":S,"input_support":past,"forecast_support":future,
                  "attribution_window_indices":selected,"sampled_input_indices":sampled,
                  "S":score["S"],"C":score["C"],"raw_diagnostics":score["raw"],
                  "standardized_diagnostics":score["standardized"],"weighted_diagnostics":score["weighted"],
                  "feature_names":baseline["features"],"group_ids":baseline["groups"],
                  "episode_start":np.array(start),"episode_end_exclusive":np.array(end)}
        for rule,value in rules.items():
            arrays["flags_"+rule] = value["reported"]
            arrays["limits_"+rule] = value["limits"]
        for method,a in attrs.items():
            arrays["attribution_scores_"+method] = a.astype(np.float32)
        if "CARESPM" in attrs:
            v=attrs["CARESPM"]
            arrays["a_carespm"] = v/(v.sum(axis=1,keepdims=True)+c["scoring"]["attribution_epsilon"])
        # The baseline panel is saved once per fit; save only nonzero modifications per case.
        locations = np.argwhere(mask)
        arrays["injected_locations"] = locations.astype(np.int32)
        arrays["injected_changes"] = (monitor-baseline["monitor"])[mask]
        atomic_npz(raw_path,**arrays)
    metadata={"intended_support":S.tolist(),"realized_episode_support":np.flatnonzero(mask.any(axis=0)).tolist(),
              "EpisodeStart":start,"EpisodeEndExclusive":end,"duration":c["duration"] if len(S) else 0,
              "p":c["p"],"L":c["past_len"],"H":c["horizon"],"train_contamination":c["train_contamination"],
              "case_seconds":time.monotonic()-started,"raw_file":str(raw_path.name) if raw_path else None,
              "protocol":"singlepass_causal_warmstart_v1",**baseline["metadata"]}
    return {"case":case,"metadata":metadata,"localization":rows,"detection":detection}

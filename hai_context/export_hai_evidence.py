#!/usr/bin/env python3
"""Collect frozen HAI evidence for the independent contextual-reporting study.

The vendored HAI benchmark and detector are imported without editing their
training, calibration, score, or decision implementation. An observer collects
the current two-channel post-alert attribution and descriptive statistics.

Existing score-only caches cannot supply reconstruction/attribution evidence:
this collector performs one original fit per test-file/seed/protocol unit.
Completed evidence units resume without refitting. No LLM request is made.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import inspect
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from carespm_context.attribution import (
    calibrate_channels, compute_evidence, select_alert_starts,
)

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
COMPONENTS = ("err", "recon", "knn", "dyn", "regime", "vol")
RULES = ("rank", "adaptive_quantile_threshold", "adaptive_threshold",
         "fixed_threshold", "heldout_fixed_threshold")
VERSION = "hai_context_evidence_v1"
LOG = logging.getLogger("hai_context_export")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256(str(array.shape).encode() + array.dtype.str.encode())
    if array.nbytes:
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _json(value):
    return json.dumps(_safe(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump(_safe(value), stream, indent=2, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_npz(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as stream:
            np.savez_compressed(stream, **values)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _snapshot_detector(model):
    """Hash scientific state around read-only attribution inference."""
    digest = hashlib.sha256()
    weights = getattr(model.network, "weights", ())
    for weight in weights:
        values = weight.numpy() if hasattr(weight, "numpy") else np.asarray(weight)
        digest.update(array_sha256(values).encode())
    for name in ("_baseline_mu", "_baseline_std", "_z_mu", "_z_inv_cov",
                 "_fixed_calibration_scores", "_heldout_calibration_scores"):
        value = getattr(model, name, None)
        if value is not None:
            digest.update(name.encode() + array_sha256(value).encode())
    bank = getattr(getattr(model, "nn", None), "_fit_X", None)
    if bank is not None:
        digest.update(array_sha256(bank).encode())
    digest.update(_json(getattr(model, "stats", {})).encode())
    digest.update(_json(getattr(model, "weights", {})).encode())
    return digest.hexdigest()


def make_observer_class(base_class, *, rule, alpha, startup_windows,
                        max_episodes, episode_gap, attribution_batch_size,
                        scratch_dir, capture, select_predictions):
    """Wrap the unchanged fit and full-sequence scorer; never chunk scoring."""
    if rule not in RULES:
        raise ValueError(f"Unknown decision rule: {rule}")

    class EvidenceObserver(base_class):
        def _context_reconstruct(self, x):
            # An inference function explicitly sets training=False in the
            # original detector. It returns only one small batch here.
            infer = getattr(self, "_context_infer", None)
            if infer is not None:
                # Reuse ONE original training=False inference graph. Building
                # a fresh tf.function per calibration batch would retrace it.
                _, reconstruction, _ = infer(x)
                if hasattr(reconstruction, "numpy"):
                    reconstruction = reconstruction.numpy()
                return reconstruction
            # Interface doubles can supply this fallback without TensorFlow.
            _, reconstruction, _ = self._predict_in_chunks(self.network, x, batch_size=attribution_batch_size)
            return reconstruction

        def fit(self, X, Y, *args, **kwargs):
            bound = inspect.signature(base_class.fit).bind_partial(self, X, Y, *args, **kwargs)
            bound.apply_defaults()
            validation_split = float(bound.arguments.get("validation_split", .2))
            result = super().fit(X, Y, *args, **kwargs)
            started = time.perf_counter()
            state_before = _snapshot_detector(self)
            if hasattr(self, "_make_infer_fn"):
                self._context_infer = self._make_infer_fn(self.network)
            split = int(len(X) * (1.0 - validation_split))
            self._context_channel_reference = calibrate_channels(
                X[split:], self._context_reconstruct,
                self._baseline_mu, self._baseline_std,
                batch_size=attribution_batch_size, scratch_dir=scratch_dir,
            )
            if _snapshot_detector(self) != state_before:
                raise RuntimeError("Attribution calibration changed frozen detector state.")
            self._context_test_ready = False
            self._context_test_captured = False
            capture["calibration_n"] = int(len(X) - split)
            capture["reference_mean"] = np.array(self._baseline_mu, copy=True)
            capture["reference_std"] = np.array(self._baseline_std, copy=True)
            capture["channel_median"] = self._context_channel_reference["median"].copy()
            capture["channel_iqr"] = self._context_channel_reference["iqr"].copy()
            capture["attribution_calibration_seconds"] = time.perf_counter() - started
            return result

        def set_heldout_calibration_scores(self, *args, **kwargs):
            result = super().set_heldout_calibration_scores(*args, **kwargs)
            # Original compute_unit sets this only after all external
            # historical limit/validation segments have been fully scored.
            self._context_test_ready = True
            return result

        def decision_function(self, X, Y, *args, **kwargs):
            result = super().decision_function(X, Y, *args, **kwargs)
            if not getattr(self, "_context_test_ready", False):
                return result
            if getattr(self, "_context_test_captured", False):
                raise RuntimeError("Unexpected second test-scoring call in an evidence unit.")
            if not isinstance(result, tuple) or len(result) != 2:
                raise RuntimeError("Evidence collection requires return_parts=True.")
            started = time.perf_counter()
            scores, parts = result
            score_before = array_sha256(scores)
            parts_before = {k: array_sha256(v) for k, v in parts.items()}
            state_before = _snapshot_detector(self)
            decisions = select_predictions(self, scores, alpha)
            pred, meta = decisions[rule]
            pred = np.asarray(pred, dtype=np.int64)
            selected = select_alert_starts(
                pred, startup=startup_windows, episode_gap=episode_gap,
                max_episodes=max_episodes,
            )
            capture["total_run_count"] = len(select_alert_starts(
                pred, startup=startup_windows, episode_gap=0, max_episodes=0,
            ))
            capture["gap_eligible_run_count"] = len(select_alert_starts(
                pred, startup=startup_windows, episode_gap=episode_gap, max_episodes=0,
            ))
            if "threshold_series" in meta:
                thresholds = np.asarray(meta["threshold_series"], dtype=np.float64).copy()
            else:
                thresholds = np.full(len(scores), float(meta["threshold_used"]), dtype=np.float64)
            capture.update({
                "selected_indices": selected, "predictions": pred.copy(),
                "thresholds": thresholds,
                "decision_metadata": _safe({k: v for k, v in meta.items() if k != "threshold_series"}),
                "score_sha256": score_before,
                "parts_sha256": parts_before,
                "state_sha256": state_before,
            })
            p, length = X.shape[-1], X.shape[1]
            keys = ("attributions", "contributions", "departure_excess", "reconstruction_excess",
                    "signed_mean", "slope", "dispersion_ratio")
            evidence = {key: np.empty((len(selected), p), dtype=np.float64) for key in keys}
            input_windows = np.empty((len(selected), length, p), dtype=np.float32)
            reconstruction_windows = np.empty_like(input_windows)
            for start in range(0, len(selected), attribution_batch_size):
                stop = min(start + attribution_batch_size, len(selected))
                x = np.array(X[selected[start:stop]], dtype=np.float32, copy=True)
                reconstruction = self._context_reconstruct(x)
                values = compute_evidence(x, reconstruction, self._baseline_mu,
                                          self._baseline_std, self._context_channel_reference)
                for key in keys:
                    evidence[key][start:stop] = values[key]
                input_windows[start:stop] = x
                reconstruction_windows[start:stop] = reconstruction
            capture.update(evidence)
            capture["input_windows"] = input_windows
            capture["reconstruction_windows"] = reconstruction_windows
            if (_snapshot_detector(self) != state_before or array_sha256(scores) != score_before
                    or {k: array_sha256(v) for k, v in parts.items()} != parts_before):
                raise RuntimeError("Evidence inference changed frozen detector outputs or state.")
            self._context_test_captured = True
            capture["attribution_test_seconds"] = time.perf_counter() - started
            return result

    return EvidenceObserver


def assemble_bundle(data, info, capture, *, feature_names, point_labels, raw_values,
                    past_len, horizon):
    """Separate observable evidence from evaluator-only labels explicitly."""
    scores = np.asarray(data["test_scores"], dtype=np.float64)
    availability = np.asarray(data["test_end_idx"], dtype=np.int64)
    origins = availability - int(horizon)
    selected = np.asarray(capture["selected_indices"], dtype=np.int64)
    if not np.array_equal(availability, np.arange(past_len + horizon - 1, len(raw_values))):
        raise ValueError("Unexpected window-to-row alignment.")
    if len(scores) != len(capture["predictions"]):
        raise ValueError("Decision/evidence length mismatch.")
    arrays = {
        "scores": scores,
        "parts": np.stack([data["test_part_" + key] for key in COMPONENTS], axis=1),
        "predictions": capture["predictions"],
        "thresholds": capture["thresholds"],
        "origins": origins,
        "available_rows": availability,
        "selected_indices": selected,
        "reporting_cutoff_rows": np.full(len(selected), len(raw_values) - 1, dtype=np.int64),
        "feature_names": np.asarray(feature_names, dtype=str),
        "component_names": np.asarray(COMPONENTS, dtype=str),
    }
    for key in ("attributions", "contributions", "departure_excess", "reconstruction_excess",
                "signed_mean", "slope", "dispersion_ratio", "input_windows",
                "reconstruction_windows", "reference_mean", "reference_std",
                "channel_median", "channel_iqr"):
        arrays[key] = np.asarray(capture[key])
    # i is an input-window START index; the legacy index is its forecast END.
    arrays["raw_input_windows"] = np.stack([raw_values[i:i + past_len] for i in selected]) if len(selected) else np.empty((0, past_len, len(feature_names)), dtype=np.float32)
    labels = np.asarray(point_labels, dtype=np.int64)
    if labels.ndim != 1 or len(labels) != len(raw_values) or not np.isin(labels, (0, 1)).all():
        raise ValueError("Invalid evaluator-only point labels.")
    input_labels = np.asarray([int(labels[i:i + past_len].max()) for i in selected], dtype=np.int64)
    truth = {
        "point_labels": labels,
        "forecast_block_labels": np.asarray(data["test_y"], dtype=np.int64),
        "selected_input_overlap_labels": input_labels,
        "selected_forecast_block_labels": np.asarray(data["test_y"], dtype=np.int64)[selected],
        "selected_indices": selected,
    }
    for key, values in arrays.items():
        if values.dtype.kind == "O":
            raise ValueError(f"Object dtype is not permitted: {key}")
        if values.dtype.kind in "fci" and key != "thresholds" and not np.isfinite(values).all():
            raise ValueError(f"Nonfinite evidence: {key}")
    return arrays, truth


def _load_vendor(name):
    if not (VENDOR / (name + ".py")).exists():
        raise FileNotFoundError(f"Missing unchanged vendored source: {VENDOR / (name + '.py')}")
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    module = importlib.import_module(name)
    if Path(module.__file__).resolve() != (VENDOR / (name + ".py")).resolve():
        raise RuntimeError(f"Refusing a different imported {name}; start in a fresh Python process.")
    return module


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--rule", choices=RULES, default="adaptive_quantile_threshold")
    parser.add_argument("--release", choices=["20.07", "21.03", "22.04", "23.05"],
                        help="Release identifier; inferred from a standard hai-XX.XX directory when omitted.")
    parser.add_argument("--max-episodes", type=int, default=40,
                        help="Evenly spaced flagged run starts per unit; 0 retains all.")
    parser.add_argument("--episode-gap", type=int, default=0)
    parser.add_argument("--attribution-batch-size", type=int, default=128)
    parser.add_argument("--attribution-scratch-dir")
    extra, remaining = parser.parse_known_args(argv)
    benchmark = _load_vendor("HAI_benchmark_heldout")
    if "--help" in remaining or "-h" in remaining:
        print(__doc__)
        print("Additional reporting-evidence options:")
        print(parser.format_help())
    args = benchmark.parse_args(remaining)
    if not any(token == "--out-dir" or token.startswith("--out-dir=") for token in remaining):
        args.out_dir = "hai_context_evidence"
    normalized_root = str(args.data_root).lower().replace("\\", "/")
    inferred = [release for release in ("20.07", "21.03", "22.04", "23.05")
                if any(marker in normalized_root for marker in
                       ("hai-" + release, "hai_" + release, "hai" + release.replace(".", "")))
                or normalized_root.rstrip("/").split("/")[-1] == release]
    if len(inferred) == 1:
        if extra.release is not None and extra.release != inferred[0]:
            parser.error("--release disagrees with the release in --data-root.")
        extra.release = inferred[0]
    elif extra.release is None:
        parser.error("Cannot identify the HAI release from --data-root; specify --release explicitly.")
    if extra.max_episodes < 0 or extra.episode_gap < 0 or extra.attribution_batch_size < 1:
        parser.error("Invalid episode cap, gap, or attribution batch size.")
    return args, extra, benchmark


def _completed_units(out, signature_hash):
    complete = {}
    for path in sorted((out / "units").glob("*.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if metadata.get("signature_sha256") != signature_hash:
            raise RuntimeError(f"Evidence metadata belongs to another run: {path}")
        bundle = path.with_suffix(".npz")
        truth = out / "evaluator_only" / (path.stem + ".npz")
        for candidate, expected in ((bundle, metadata["bundle_sha256"]),
                                    (truth, metadata["truth_sha256"])):
            if not candidate.exists() or file_sha256(candidate) != expected:
                raise RuntimeError(f"Completed unit has missing/changed bytes: {candidate}")
        complete[metadata["unit_id"]] = metadata
    return complete


def _export_checkpoint(out, plan, complete, failures):
    value = {
        "schema_version": 1, "planned_units": len(plan),
        "completed_units": len(complete), "failed_units": len(failures),
        "pending_units": len(plan) - len(complete),
        "selected_reports": sum(v["n_selected"] for v in complete.values()),
        "finished_without_failures": len(complete) == len(plan) and not failures,
        "completed": sorted(complete), "failures": failures,
    }
    atomic_json(out / "checkpoint.json", value)
    return value


def main(argv=None):
    args, extra, benchmark = parse_args(argv)
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    support = _load_vendor("heldout_support")
    with support.single_writer(out):
        if args.summarize_only:
            manifest = json.loads((out / "evidence_manifest.json").read_text())
            plan = json.loads((out / "evidence_plan.json").read_text())["units"]
            complete = _completed_units(out, manifest["signature_sha256"])
            failures = json.loads((out / "failures.json").read_text()) if (out / "failures.json").exists() else {}
            print(json.dumps(_export_checkpoint(out, plan, complete, failures), indent=2))
            return 0
        io = _load_vendor("_hai_legacy_helpers")
        if io.tf is None:
            raise RuntimeError("TensorFlow is required only for evidence collection. Use the existing CARESPM environment. Reporting from exported bundles does not need TensorFlow.")
        detector_module = _load_vendor("CARESPM_heldout_threshold")
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.StreamHandler(sys.stdout),
                                      logging.FileHandler(out / "evidence_collection.log", encoding="utf-8")])
        collection = io.load_hai_collection(
            Path(args.data_root), Path(args.train_dir) if args.train_dir else None,
            Path(args.test_dir) if args.test_dir else None, stride=args.stride,
            max_rows_per_file=args.max_rows_per_file, train_glob=args.train_glob,
            test_glob=args.test_glob,
        )
        selected = collection.test_segments
        if args.test_files:
            wanted = set(args.test_files)
            selected = [s for s in selected if s.path.name in wanted or str(s.path) in wanted or str(s.path.resolve()) in wanted]
            if not selected:
                raise ValueError("No test files matched.")
        protocols = ["phase2_clean", "phase1_contaminated"] if args.protocol == "both" else [args.protocol]
        jobs = [(p, s, seed) for p in protocols for s in selected for seed in range(args.reps)]
        signature = {
            "version": VERSION, "benchmark": benchmark.run_signature(args, io, collection),
            "reporting_evidence": vars(extra),
            "collector_sha256": file_sha256(__file__),
            "attribution_sha256": file_sha256(ROOT / "carespm_context" / "attribution.py"),
            "loaded_data_hashes": [{"path": str(s.path.resolve()), "X": array_sha256(s.X),
                                    "y": array_sha256(s.y)}
                                   for s in collection.train_segments + collection.test_segments],
        }
        signature_hash = hashlib.sha256(_json(signature).encode()).hexdigest()
        manifest_path = out / "evidence_manifest.json"
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text())
            if previous.get("signature_sha256") != signature_hash:
                raise RuntimeError("Source/configuration/data changed. Use a NEW output directory.")
        else:
            if any(out.iterdir()) and any(p.name not in {".writer.lock", "evidence_collection.log"} for p in out.iterdir()):
                raise RuntimeError("Output contains another study. Use a NEW evidence output directory.")
            atomic_json(manifest_path, {"signature_sha256": signature_hash, "signature": signature,
                                       "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        plan = [{"unit_id": hashlib.sha256(benchmark.unit_key(p, s, k).encode()).hexdigest()[:24],
                 "protocol": p, "test_file": s.path.name, "seed": k} for p, s, k in jobs]
        atomic_json(out / "evidence_plan.json", {"units": plan})
        complete = _completed_units(out, signature_hash)
        failures_path = out / "failures.json"
        failures = json.loads(failures_path.read_text()) if failures_path.exists() else {}
        store_class = support.safe_window_store_class(io)
        new_count = 0
        try:
            with io.large_numpy_inputs_on_cpu(args.input_placement, args.cpu_input_min_mib):
                for job, (protocol, segment, seed) in zip(plan, jobs):
                    unit_id = job["unit_id"]
                    if unit_id in complete:
                        LOG.info("Skipping completed evidence unit %s", unit_id)
                        continue
                    capture = {}
                    observer = make_observer_class(
                        detector_module.CARESPM, rule=extra.rule, alpha=args.alpha,
                        startup_windows=args.startup_windows, max_episodes=extra.max_episodes,
                        episode_gap=extra.episode_gap, attribution_batch_size=extra.attribution_batch_size,
                        scratch_dir=extra.attribution_scratch_dir or args.scratch_dir,
                        capture=capture, select_predictions=support.select_predictions,
                    )
                    try:
                        LOG.info("Collecting %s: %s, seed=%d", protocol, segment.path.name, seed)
                        data, info = benchmark.compute_unit(args, io, store_class, observer,
                                                            collection, segment, protocol, seed)
                        if "selected_indices" not in capture:
                            raise RuntimeError("Observer did not capture the test sequence.")
                        # Verify decisions again using the original score-only replay.
                        rows, diagnostic, decisions = benchmark.make_rows(
                            args, io, detector_module.CARESPM, data, info, segment, protocol, seed,
                        )
                        if not np.array_equal(capture["predictions"], decisions["pred_" + extra.rule]):
                            raise RuntimeError("Observer decisions differ from the original benchmark replay.")
                        arrays, truth = assemble_bundle(
                            data, info, capture, feature_names=collection.feature_names,
                            point_labels=segment.y, raw_values=segment.X,
                            past_len=args.past_len, horizon=args.horizon,
                        )
                        bundle_path = out / "units" / f"{unit_id}.npz"
                        truth_path = out / "evaluator_only" / f"{unit_id}.npz"
                        atomic_npz(bundle_path, arrays)
                        atomic_npz(truth_path, truth)
                        metadata = {
                            "schema_version": 1, "unit_id": unit_id, "release": extra.release,
                            "sequence_id": hashlib.sha256(str(segment.path.resolve()).encode()).hexdigest()[:16],
                            "protocol": protocol, "seed": seed, "rule": extra.rule,
                            "L": args.past_len, "H": args.horizon, "stride": args.stride,
                            "n_windows": len(arrays["scores"]), "n_features": len(collection.feature_names),
                            "n_selected": len(arrays["selected_indices"]),
                            "reporting_mode": "retrospective", "selection_used_full_sequence": True,
                            "selection": {"method": "evenly_spaced_final_flag_run_starts", "max_episodes": extra.max_episodes,
                                          "episode_gap": extra.episode_gap, "startup_windows": args.startup_windows,
                                          "total_run_count": capture["total_run_count"],
                                          "gap_eligible_run_count": capture["gap_eligible_run_count"],
                                          "retained_run_count": len(arrays["selected_indices"]), "labels_used": False},
                            "selection_interpretation": "Final legacy flags may be backdated by persistence/dilation. Records are retrospectively selected; score availability rows are not claimed online alarm times.",
                            "component_names": list(COMPONENTS),
                            "component_interpretation": "weighted IQR-standardized absolute log1p diagnostic departures before EWMA; not an additive decomposition of S_t",
                            "score_weights": info["score_weights"],
                            "feature_names": collection.feature_names,
                            "attribution": {"method": "two_channel_calibrated_excess", "weights": [.5, .5],
                                            "epsilon": 1e-8, "iqr_floor": 1e-6,
                                            "calibration_windows": capture["calibration_n"],
                                            "reference": "retained-fitting pooled mean/std and original internal calibration windows"},
                            "scales": {"signed_mean": "retained-fitting reference SDs",
                                       "slope": "retained-fitting reference SDs per sampled observation",
                                       "dispersion_ratio": "input-window population SD / retained-fitting reference SD",
                                       "input_windows": "original benchmark standardized model input",
                                       "reconstruction_windows": "original benchmark standardized model input",
                                       "raw_input_windows": "loaded unstandardized HAI values; original loader missing-value processing retained",
                                       "row_indices": "zero-based rows after original stride/subsetting"},
                            "invariance": {"original_scores_unchanged": True, "original_components_unchanged": True,
                                           "original_decisions_replayed_identically": True,
                                           "frozen_state_sha256": capture["state_sha256"],
                                           "score_sha256": capture["score_sha256"]},
                            "reporting_evidence_overhead_seconds": {
                                "calibration": capture["attribution_calibration_seconds"],
                                "test": capture["attribution_test_seconds"],
                            },
                            "runtime_note": "Evaluator audit benchmark timers include observer work and are not comparable to detection-only runtime rows.",
                            "signature_sha256": signature_hash,
                            "bundle_sha256": file_sha256(bundle_path), "truth_sha256": file_sha256(truth_path),
                        }
                        # Evaluator-only audit includes labels, performance, paths, and full
                        # benchmark settings. It must never be passed to the reporter.
                        atomic_json(out / "evaluator_only" / f"{unit_id}.json", {
                            "test_path": str(segment.path.resolve()), "unit_key": benchmark.unit_key(protocol, segment, seed),
                            "benchmark_metrics": rows, "diagnostic": diagnostic,
                            "benchmark_info": info,
                            "label_meaning": "point labels are published attack indicators, not independently verified physical root causes",
                        })
                        atomic_json(out / "units" / f"{unit_id}.json", metadata)
                        complete[unit_id] = metadata
                        failures.pop(unit_id, None)
                        new_count += 1
                        LOG.info("Committed %d report candidates for %s", metadata["n_selected"], unit_id)
                    except Exception:
                        message = traceback.format_exc()
                        failures[unit_id] = message
                        LOG.error(message)
                        atomic_json(failures_path, failures)
                        if args.fail_fast:
                            raise
                    atomic_json(failures_path, failures)
                    state = _export_checkpoint(out, plan, complete, failures)
                    LOG.info("Progress: %s", state)
                    if args.max_new_units is not None and new_count >= args.max_new_units:
                        break
                    gc.collect()
        except KeyboardInterrupt:
            LOG.warning("Interrupted. Completed units are preserved; an incomplete fit restarts.")
            return 130
        finally:
            atomic_json(failures_path, failures)
            state = _export_checkpoint(out, plan, complete, failures)
        print(json.dumps(state, indent=2))
        return 0 if state["finished_without_failures"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

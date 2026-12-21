"""Construct label-blind report records from immutable numerical evidence bundles."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .common import digest, file_digest, read_json
from .context import SUPPORTED_RELEASES, select_context


COMPONENT_DESCRIPTIONS = {
    "err": "forecast discrepancy",
    "recon": "reconstruction discrepancy",
    "knn": "local latent-reference distance",
    "dyn": "recent latent-dynamics discrepancy",
    "regime": "global latent-reference distance",
    "vol": "forecast-residual dispersion",
}


def scalar(x):
    number = float(x)
    if not math.isfinite(number):
        raise ValueError("Nonfinite numerical evidence cannot be reported.")
    return number


def fmt(x):
    return format(float(x), ".6g")


def _fact(identifier, kind, text, value=None, unit=None):
    out = {"id": identifier, "kind": kind, "text": text}
    if value is not None:
        out["value"] = value
    if unit is not None:
        out["unit"] = unit
    return out


def infer_evidence_release(directory):
    """Infer one release from bundle metadata, checking manifest agreement.

    This does not read event truth or require a complete collector checkpoint:
    the standalone prepare command also supports explicitly selected subsets.
    The reporting-only driver performs the complete frozen-evidence audit.
    """
    directory = Path(directory)
    paths = sorted((directory / "units").glob("*.npz"))
    if not paths:
        raise FileNotFoundError("No rich units/*.npz evidence bundles.")
    releases = set()
    for path in paths:
        metadata = read_json(path.with_suffix(".json"))
        release = metadata.get("release") if isinstance(metadata, dict) else None
        if release not in SUPPORTED_RELEASES:
            raise ValueError(f"Unsupported or missing HAI evidence release in {path.stem}: {release!r}")
        releases.add(release)
    if len(releases) != 1:
        raise ValueError("Evidence directory mixes HAI releases; prepare a separate study for each release.")
    release = next(iter(releases))
    manifest_path = directory / "evidence_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        try:
            selection = manifest["signature"]["reporting_evidence"]
        except (KeyError, TypeError) as exc:
            raise ValueError("Malformed evidence manifest reporting settings.") from exc
        if not isinstance(selection, dict):
            raise ValueError("Malformed evidence manifest reporting settings.")
        declared = selection.get("release")
        if declared is not None and declared != release:
            raise ValueError("Evidence manifest and bundles disagree on HAI release.")
    return release


def validate_bundle(data, metadata):
    required = ("scores", "parts", "predictions", "thresholds", "origins", "available_rows",
                "selected_indices", "attributions", "departure_excess", "reconstruction_excess",
                "signed_mean", "slope", "dispersion_ratio", "feature_names")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError("Incomplete rich evidence bundle: " + ", ".join(missing)
                         + ". A legacy score-only cache cannot supply attributions.")
    n = len(data["scores"])
    names = [str(x) for x in data["feature_names"]]
    if len(set(names)) != len(names) or not names:
        raise ValueError("Feature names must be unique and nonempty.")
    if np.asarray(data["scores"]).ndim != 1 or not np.isfinite(data["scores"]).all():
        raise ValueError("Malformed scores.")
    for key in ("predictions", "thresholds", "origins", "available_rows"):
        if np.asarray(data[key]).shape != (n,):
            raise ValueError(f"Shape mismatch: {key}")
    for key in ("origins", "available_rows"):
        if not np.issubdtype(np.asarray(data[key]).dtype, np.integer):
            raise ValueError(f"{key} must contain integer row indices.")
    if not np.isin(data["predictions"], [0, 1]).all():
        raise ValueError("Binary predictions are required.")
    if not (np.diff(data["origins"]) > 0).all():
        raise ValueError("Forecast origins must be strictly increasing within a sequence.")
    selected = np.asarray(data["selected_indices"])
    if selected.ndim != 1 or not np.issubdtype(selected.dtype, np.integer):
        raise ValueError("selected_indices must be a one-dimensional integer array.")
    if len(selected) and (selected.min() < 0 or selected.max() >= n):
        raise ValueError("Selected indices out of range.")
    if len(np.unique(selected)) != len(selected):
        raise ValueError("Duplicate selected indices.")
    if not np.asarray(data["predictions"])[selected].all():
        raise ValueError("Selected report windows must be actual reported signals.")
    shape = (len(selected), len(names))
    for key in ("attributions", "departure_excess", "reconstruction_excess", "signed_mean", "slope", "dispersion_ratio"):
        value = np.asarray(data[key])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Malformed variable-level evidence: {key}")
    for key in ("attributions", "departure_excess", "reconstruction_excess", "dispersion_ratio"):
        if (np.asarray(data[key]) < 0).any():
            raise ValueError(f"Expected nonnegative evidence: {key}")
    if (np.asarray(data["attributions"]).sum(axis=1) > 1 + 1e-5).any():
        raise ValueError("Attribution weights must sum to at most one.")
    parts = np.asarray(data["parts"])
    component_names = metadata.get("component_names", ["err", "recon", "knn", "dyn", "regime", "vol"])
    if parts.shape != (n, len(component_names)) or not np.isfinite(parts).all():
        raise ValueError("Malformed weighted-component matrix.")
    if metadata.get("reporting_mode") != "retrospective":
        raise ValueError("This exporter is evaluated retrospectively; online timing needs separate validation.")
    if metadata.get("release") not in SUPPORTED_RELEASES:
        raise ValueError("Evidence must identify a supported HAI release explicitly.")
    return names, list(component_names)


def records_from_bundle(npz_path, context, *, top_k=8, history_windows=120):
    """Never reads evaluator_only files or attack labels."""
    npz_path = Path(npz_path)
    metadata = read_json(npz_path.with_suffix(".json"))
    if not isinstance(metadata, dict) or context.get("release") != metadata.get("release"):
        raise ValueError("Context release does not match the numerical evidence bundle release.")
    with np.load(npz_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    names, components = validate_bundle(data, metadata)
    if int(top_k) < 1 or int(history_windows) < 1:
        raise ValueError("top_k and history_windows must be positive.")
    vocabulary = {tag: f"X{j + 1:03d}" for j, tag in enumerate(names)}
    selected = np.asarray(data["selected_indices"], dtype=int)
    source_hash = file_digest(npz_path)
    if metadata.get("bundle_sha256") and metadata["bundle_sha256"] != source_hash:
        raise ValueError("Collector bundle differs from its committed SHA-256: " + str(npz_path))
    records = []
    applicable = select_context(context, names)
    length = int(metadata.get("L", metadata.get("past_len", 30)))
    horizon = int(metadata.get("H", metadata.get("horizon", 5)))
    for row, index in enumerate(selected):
        a = data["attributions"][row]
        # Stable deterministic tie order. Ties are not evidence that one variable is stronger.
        ranked = np.argsort(-a, kind="stable")[:min(top_k, len(names))]
        top_tags = {names[j] for j in ranked}
        top_aliases = [vocabulary[names[j]] for j in ranked]
        origin = int(data["origins"][index])
        availability = int(data["available_rows"][index])
        if availability != origin + horizon:
            raise ValueError("Origin/forecast-availability alignment does not match H.")
        record_id = "rec_" + digest({"source": source_hash, "index": int(index)})[:20]
        facts = [
            _fact("E_DECISION", "decision", "The frozen decision marks this window as a signal.", True),
            _fact("E_SCORE", "score", f"The frozen monitoring statistic is {fmt(data['scores'][index])}.", scalar(data["scores"][index])),
            _fact("E_TIMING", "timing", f"The forecast origin is row {origin}; the complete forecast score requires row {availability}. Rows are zero-based sampled observations, not seconds."),
            _fact("E_MODE", "limitation", "This is retrospective reporting from a batch-scored sequence. Score availability is not a validated online alarm time; selection may depend on later windows."),
            _fact("E_RANKING", "ranking", "The displayed variable ranking is " + ", ".join(top_aliases) + ". Equal weights are ties resolved by stored feature order; the ranking is diagnostic."),
            _fact("E_ATTRIBUTION", "limitation", "Attribution uses an equal-weight combination of positive calibrated mean-departure and squared-reconstruction-error channels. Weights are not probabilities, causal effects, or an additive decomposition of the monitoring statistic."),
            _fact("E_COMPONENTS", "limitation", "Component values below are weighted standardized diagnostic inputs before temporal smoothing. Absolute standardization allows departures on either side of a reference median; a large value does not alone establish an increase in the raw diagnostic."),
            _fact("E_SCALE", "limitation", "Signed mean and slope are measured in retained-reference standard-deviation units. Dispersion is window standard deviation divided by retained-reference standard deviation. These descriptive quantities have no attached significance test."),
        ]
        threshold = float(data["thresholds"][index])
        if math.isfinite(threshold):
            facts.append(_fact("E_LIMIT", "threshold", f"The stored decision limit at the selected window is {fmt(threshold)}. Postprocessing can affect the final flag.", threshold))
        else:
            facts.append(_fact("E_LIMIT", "limitation", "No finite pointwise limit is stored for this selected window/rule. The signal is the frozen reported decision; no limit is invented."))
        for column in np.argsort(-data["parts"][index], kind="stable"):
            name = components[column]
            value = scalar(data["parts"][index, column])
            facts.append(_fact("E_COMP_" + name.upper(), "component", f"The weighted {COMPONENT_DESCRIPTIONS.get(name, name)} component equals {fmt(value)}.", value))
        for rank, j in enumerate(ranked, 1):
            alias = vocabulary[names[j]]
            values = [("WEIGHT", "attribution", a[j], "relative attribution weight"),
                      ("MEAN", "signed_mean", data["signed_mean"][row, j], "signed mean departure in reference-standard-deviation units"),
                      ("SLOPE", "slope", data["slope"][row, j], "slope in reference-standard-deviation units per sampled step"),
                      ("DISP", "dispersion_ratio", data["dispersion_ratio"][row, j], "window-to-reference standard-deviation ratio"),
                      ("DEP", "channel", data["departure_excess"][row, j], "calibrated positive mean-departure channel"),
                      ("REC", "channel", data["reconstruction_excess"][row, j], "calibrated positive reconstruction channel")]
            for suffix, kind, value, meaning in values:
                facts.append(_fact(f"E_{alias}_{suffix}", kind, f"{alias}: {meaning} = {fmt(value)}.", scalar(value)))
        required = ["E_DECISION", "E_SCORE", "E_RANKING", "E_ATTRIBUTION", "E_MODE"]
        required += [f"E_{v}_WEIGHT" for v in top_aliases[:3]]
        if not (a > 0).any():
            facts.append(_fact("E_ZERO", "limitation", "All attribution weights are zero. The displayed tie order supplies no variable-localization evidence."))
            required.append("E_ZERO")
        context_facts = []
        relevant_tags = set(top_tags)
        for fact in applicable:
            tags = set(fact.get("tags", []))
            if not tags or tags & top_tags:
                context_facts.append({key: value for key, value in fact.items() if key in {"id", "kind", "text", "source_ids"}})
                relevant_tags |= tags
        variable_map = context.get("variables", {})
        mapped, unmapped = [], []
        for tag in sorted(relevant_tags):
            if tag in variable_map and tag in vocabulary:
                mapped.append(tag)
                entry = variable_map[tag]
                context_facts.append({"id": "K_MAP_" + vocabulary[tag], "kind": "role",
                                      "text": f"{vocabulary[tag]} is the observed dataset tag {tag}: {entry['description']}.",
                                      "source_ids": entry["source_ids"]})
            elif tag in vocabulary:
                unmapped.append(tag)
        mapped_ranked = [names[j] for j in ranked if names[j] in variable_map]
        if mapped_ranked:
            required_context = ["K_MAP_" + vocabulary[mapped_ranked[0]]]
        else:
            required_context = [f["id"] for f in context_facts if f["kind"] == "limitation"][:1]
        start = max(0, index - history_windows + 1)
        # Plot panel deliberately stops at the selected origin's score, although selection is retrospective.
        plot = {"origins": data["origins"][start:index + 1].astype(int).tolist(),
                "scores": data["scores"][start:index + 1].astype(float).tolist(),
                "thresholds": [float(x) if np.isfinite(x) else None for x in data["thresholds"][start:index + 1]],
                "top_variables": [{"alias": vocabulary[names[j]], "tag": names[j], "weight": scalar(a[j])} for j in ranked],
                "label": "Retrospective selected report; no future trace is displayed."}
        internal = {"unit_id": metadata["unit_id"], "sequence_id": str(metadata["sequence_id"]),
                    "cluster_id": str(metadata["release"]) + ":" + str(metadata["sequence_id"]),
                    "release": str(metadata["release"]), "seed": metadata.get("seed"),
                    "protocol": metadata["protocol"], "rule": metadata["rule"],
                    "window_index": int(index), "origin": origin, "available_row": availability,
                    "reporting_mode": "retrospective", "L": length, "H": horizon,
                    "source_sha256": source_hash, "feature_aliases": {vocabulary[t]: t for t in names},
                    "mapped_top_count": len(top_tags & set(variable_map)),
                    "mapped_positive_top_count": int(sum(names[j] in variable_map and a[j] > 0 for j in ranked)),
                    "unmapped_top_aliases": [vocabulary[names[j]] for j in ranked if names[j] not in variable_map],
                    "context_sha256": digest(context), "context_sources": context["sources"],
                    "top_count": len(top_tags), "plot": plot}
        record = {"schema_version": 1, "record_id": record_id, "facts": facts,
                  "required_fact_ids": required, "required_context_fact_ids": required_context,
                  "context_facts": context_facts, "internal": internal}
        record["evidence_sha256"] = digest({k: v for k, v in record.items() if k != "internal"})
        records.append(record)
    return records, {"unit_id": metadata["unit_id"], "n_windows": len(data["scores"]),
                     "n_signaled_windows": int(np.sum(data["predictions"])), "n_selected_records": len(records),
                     "release": metadata["release"], "sequence_id": str(metadata["sequence_id"]),
                     "selection": metadata.get("selection", {}), "npz_sha256": source_hash,
                     "metadata_sha256": file_digest(npz_path.with_suffix(".json"))}


def verify_record(record):
    expected = digest({k: v for k, v in record.items() if k not in ("internal", "evidence_sha256")})
    if record.get("evidence_sha256") != expected:
        raise ValueError("Frozen evidence hash mismatch for " + str(record.get("record_id")))
    ids = [fact["id"] for fact in record["facts"] + record.get("context_facts", [])]
    if len(ids) != len(set(ids)):
        raise ValueError("Evidence identifiers must be unique within a report.")
    return True

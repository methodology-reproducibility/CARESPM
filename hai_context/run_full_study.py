#!/usr/bin/env python3
"""HAI 23.05 collection and multi-release frozen-evidence reporting driver.

For a reporting-only rerun, use rerun_reporting.py. Importing this module
does not import the collector, vendored detector, or TensorFlow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

from carespm_context.context import SUPPORTED_RELEASES, resolve_context_path

ROOT = Path(__file__).resolve().parent
RULES = ("rank", "adaptive_quantile_threshold", "adaptive_threshold",
         "fixed_threshold", "heldout_fixed_threshold")
COLLECTION_DEFAULTS = {"rule": "adaptive_quantile_threshold", "alpha": .01,
                       "past_len": 30, "horizon": 5, "reps": 1, "max_episodes": 40}
TEMPLATE_CONDITIONS = ("template_numeric", "template_context")
LLM_CONDITIONS = ("llm_numeric", "llm_context")


def _read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def frozen_evidence_settings(evidence):
    """Verify committed collection settings, without importing detector code.

    Legacy v1 manifests can omit a duplicated setting only when explicit unit
    metadata (or evaluator Alpha values) still establishes it consistently.
    Current defaults are never substituted for missing collection provenance.
    The prepare subprocess subsequently checks the numerical bundle hashes.
    """
    evidence = Path(evidence).resolve()
    state = _read_json(evidence / "checkpoint.json")
    n = state.get("completed_units")
    if not (state.get("finished_without_failures") is True
            and type(n) is int and n > 0 and state.get("planned_units") == n
            and state.get("pending_units") == 0 and state.get("failed_units") == 0):
        raise ValueError("A completed, successful evidence/checkpoint.json is required. "
                         "Resume collection first; use the separate prepare command for an intentional subset.")
    manifest = _read_json(evidence / "evidence_manifest.json")
    signature = manifest.get("signature")
    if not isinstance(signature, dict):
        raise ValueError("Evidence manifest has no committed signature.")
    encoded = json.dumps(signature, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(encoded.encode()).hexdigest() != manifest.get("signature_sha256"):
        raise ValueError("Evidence manifest signature does not match its contents.")
    benchmark = signature.get("benchmark", {})
    parameters = benchmark.get("parameters", {}) if isinstance(benchmark, dict) else {}
    selection = signature.get("reporting_evidence", {})
    if not isinstance(parameters, dict) or not isinstance(selection, dict):
        raise ValueError("Malformed committed collection settings.")
    paths = sorted((evidence / "units").glob("*.json"))
    if len(paths) != n:
        raise ValueError("Completed checkpoint count disagrees with unit metadata inventory.")
    units = []
    for path in paths:
        unit = _read_json(path)
        if unit.get("signature_sha256") != manifest["signature_sha256"]:
            raise ValueError(f"Unit belongs to a different collection signature: {path.name}")
        if unit.get("unit_id") != path.stem or not path.with_suffix(".npz").is_file():
            raise ValueError(f"Unit metadata or numerical bundle is incomplete: {path.name}")
        if not isinstance(unit.get("selection"), dict):
            raise ValueError(f"Unit selection metadata is malformed: {path.name}")
        units.append(unit)
    if "completed" in state and set(state["completed"]) != {u["unit_id"] for u in units}:
        raise ValueError("Completed checkpoint IDs disagree with committed units.")

    def same(name, committed, per_unit):
        if any(value is None for value in per_unit):
            raise ValueError(f"Unit metadata lacks an explicit {name}; cannot verify frozen settings.")
        if len({json.dumps(value, sort_keys=True) for value in per_unit}) != 1:
            raise ValueError(f"Evidence units disagree on {name}.")
        value = per_unit[0]
        if committed is not None and committed != value:
            raise ValueError(f"Evidence manifest and units disagree on {name}.")
        return value

    effective = {
        "release": same("release", selection.get("release"), [u.get("release") for u in units]),
        "rule": same("rule", selection.get("rule"), [u.get("rule") for u in units]),
        "past_len": same("past_len", parameters.get("past_len"), [u.get("L") for u in units]),
        "horizon": same("horizon", parameters.get("horizon"), [u.get("H") for u in units]),
        "protocol": same("protocol", parameters.get("protocol"), [u.get("protocol") for u in units]),
        "max_episodes": same("max_episodes", selection.get("max_episodes"),
                             [u.get("selection", {}).get("max_episodes") for u in units]),
        "episode_gap": same("episode_gap", selection.get("episode_gap"),
                            [u.get("selection", {}).get("episode_gap") for u in units]),
        "startup_windows": same("startup_windows", parameters.get("startup_windows"),
                                [u.get("selection", {}).get("startup_windows") for u in units]),
        "stride": same("stride", parameters.get("stride"), [u.get("stride") for u in units]),
    }
    groups = {}
    for unit in units:
        seed = unit.get("seed")
        if type(seed) is not int or seed < 0 or not unit.get("sequence_id"):
            raise ValueError("Unit metadata lacks a valid seed or sequence identity.")
        seeds = groups.setdefault((unit["protocol"], unit["sequence_id"]), set())
        if seed in seeds:
            raise ValueError("Duplicate sequence/protocol/seed unit.")
        seeds.add(seed)
    seed_sets = list(groups.values())
    reps = parameters.get("reps", len(seed_sets[0]))
    if type(reps) is not int or reps < 1 or any(seeds != set(range(reps)) for seeds in seed_sets):
        raise ValueError("Unit seed inventory does not match completed repetitions.")
    effective["reps"] = reps
    # ModelAlpha is deliberately not a fallback: it can differ from the Alpha
    # passed to the decision rule (0.05 versus 0.01 in the uploaded run).
    audit_alphas = []
    for unit in units:
        audit_path = evidence / "evaluator_only" / (unit["unit_id"] + ".json")
        if audit_path.exists():
            rows = _read_json(audit_path).get("benchmark_metrics", [])
            audit_alphas.extend(row["Alpha"] for row in rows if isinstance(row, dict) and "Alpha" in row)
    alpha = parameters.get("alpha")
    if alpha is None:
        if not audit_alphas or len(set(audit_alphas)) != 1:
            raise ValueError("No unambiguous committed threshold Alpha; cannot derive it from ModelAlpha.")
        alpha = audit_alphas[0]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("Invalid committed threshold Alpha.")
    if any(value != alpha for value in audit_alphas):
        raise ValueError("Evaluator Alpha disagrees with the collection manifest.")
    effective["alpha"] = alpha
    if effective["release"] not in SUPPORTED_RELEASES:
        raise ValueError("Unsupported committed HAI release.")
    if effective["rule"] not in RULES:
        raise ValueError("Unknown committed decision rule.")
    for key in ("past_len", "horizon", "stride"):
        if type(effective[key]) is not int or effective[key] < 1:
            raise ValueError(f"Invalid committed {key}.")
    for key in ("max_episodes", "episode_gap", "startup_windows"):
        if type(effective[key]) is not int or effective[key] < 0:
            raise ValueError(f"Invalid committed {key}.")
    return effective


def add_reporting_arguments(parser, *, local_defaults=False, include_max_new=True):
    parser.add_argument("--context", type=Path,
                        help="Verified context JSON; defaults to the frozen evidence release's bundled file. Overrides must match that release.")
    parser.add_argument("--model", default=os.environ.get("CARESPM_LLM_MODEL"))
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1" if local_defaults else "https://api.openai.com/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--templates-only", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0 if local_defaults else None)
    parser.add_argument("--generation-seed", type=int, default=2026 if local_defaults else None)
    parser.add_argument("--timeout", type=float, default=300.0 if local_defaults else 60.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--max-completion-tokens", type=int, default=4096)
    parser.add_argument("--token-parameter", choices=["max_tokens", "max_completion_tokens"],
                        default="max_tokens" if local_defaults else "max_completion_tokens")
    formatting = parser.add_mutually_exclusive_group()
    formatting.add_argument("--response-format", choices=["json_schema", "json_object"], default="json_schema")
    formatting.add_argument("--no-json-mode", action="store_true", help="Explicitly disable provider JSON formatting.")
    if include_max_new:
        parser.add_argument("--max-new-reports", type=int, help="Cap newly attempted LLM jobs, not templates.")
    parser.add_argument("--retry-failed", action="store_true",
                        help="Retry transport/runtime failures; invalid reports are not regenerated.")


def validate_reporting_settings(a, parser):
    for key in ("top_k", "history_windows", "repetitions", "max_attempts", "max_completion_tokens"):
        if getattr(a, key) < 1:
            parser.error(key.replace("_", "-") + " must be positive.")
    if a.max_words < 50:
        parser.error("max-words must be at least 50.")
    if len(set(a.variants)) != len(a.variants):
        parser.error("Prompt variants must be unique.")
    if not 0 <= a.min_mapped_top <= a.top_k:
        parser.error("min-mapped-top must be nonnegative and cannot exceed top-k.")
    if not math.isfinite(a.timeout) or not 0 < a.timeout <= 600:
        parser.error("timeout must be finite and in (0, 600] seconds.")
    if a.max_attempts > 10:
        parser.error("max-attempts must be between 1 and 10.")
    if getattr(a, "max_new_reports", None) is not None and a.max_new_reports < 1:
        parser.error("max-new-reports must be positive.")
    if a.temperature is not None and (not math.isfinite(a.temperature) or not 0 <= a.temperature <= 2):
        parser.error("temperature must be finite and between zero and two.")
    if a.templates_only:
        return
    if not a.model or not a.model.strip():
        parser.error("Select --model (or CARESPM_LLM_MODEL), or use --templates-only.")
    try:
        endpoint = urlsplit(a.base_url)
        endpoint.port
    except ValueError:
        parser.error("API base URL is malformed.")
    if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
        parser.error("API base URL must not contain credentials, a query, or a fragment.")
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname or any(c.isspace() for c in a.base_url):
        parser.error("A valid HTTP(S) API base URL is required.")
    if endpoint.hostname not in ("localhost", "127.0.0.1", "::1"):
        if endpoint.scheme != "https":
            parser.error("Remote API services require HTTPS.")
        if not os.environ.get(a.api_key_env):
            parser.error(f"Set the {a.api_key_env} environment variable before requesting LLM reports.")


def validate_output_locations(evidence, study, parser):
    if study == evidence or evidence in study.parents or study in evidence.parents:
        parser.error("The reporting output must be separate from evidence, not nested in it.")
    if study.exists() and not study.is_dir():
        parser.error("The reporting output must be a directory.")


def reporting_commands(a, evidence, study, *, max_new_reports=None, attempted_showcase=False):
    py = [sys.executable, "-u", str(ROOT / "hai_context_study.py")]
    prepare = py + ["prepare", "--evidence-dir", str(evidence), "--out-dir", str(study),
                    "--top-k", str(a.top_k), "--min-mapped-top", str(a.min_mapped_top),
                    "--history-windows", str(a.history_windows), "--variants", *a.variants,
                    "--repetitions", str(a.repetitions), "--max-words", str(a.max_words)]
    if a.context is not None:
        prepare += ["--context", str(a.context)]
    templates = py + ["run", "--study-dir", str(study), "--conditions", *TEMPLATE_CONDITIONS]
    if a.retry_failed:
        templates += ["--retry-failed"]
    commands = [prepare, templates]
    if not a.templates_only:
        llm = py + ["run", "--study-dir", str(study), "--conditions", *LLM_CONDITIONS,
                    "--model", a.model, "--base-url", a.base_url, "--api-key-env", a.api_key_env,
                    "--timeout", str(a.timeout), "--max-attempts", str(a.max_attempts),
                    "--max-completion-tokens", str(a.max_completion_tokens),
                    "--token-parameter", a.token_parameter, "--fail-fast"]
        llm += ["--no-json-mode"] if a.no_json_mode else ["--response-format", a.response_format]
        if a.temperature is not None:
            llm += ["--temperature", str(a.temperature)]
        if a.generation_seed is not None:
            llm += ["--generation-seed", str(a.generation_seed)]
        if a.retry_failed:
            llm += ["--retry-failed"]
        if max_new_reports is not None:
            llm += ["--max-new-reports", str(max_new_reports)]
        commands.append(llm)
    commands.extend(py + [name, "--study-dir", str(study)]
                    for name in ("summarize", "review-export"))
    showcase = py + ["showcase", "--study-dir", str(study)]
    if attempted_showcase:
        showcase.append("--attempted-llm")
    commands.append(showcase)
    return commands


def execute_commands(commands, study):
    """Preserve response audits and attempt every export after reporting errors."""
    final_status = 0
    try:
        for i, cmd in enumerate(commands, 1):
            stage = cmd[3]
            print(f"Step {i}/{len(commands)}: {Path(cmd[2]).name} {stage}", flush=True)
            result = subprocess.run(cmd, check=False)
            if not result.returncode:
                continue
            if result.returncode == 130:
                return 130
            if stage == "run" and (study / "checkpoint.sqlite").exists():
                print("Reporting includes failed or invalid records; retaining checkpoints and exporting audits.", file=sys.stderr)
                final_status = final_status or result.returncode
            elif stage in ("summarize", "review-export", "showcase"):
                print(f"Audit export {stage} failed; attempting remaining exports.", file=sys.stderr)
                final_status = final_status or result.returncode
            else:
                print(f"Stage exited with status {result.returncode}. Completed checkpoints are retained.", file=sys.stderr)
                return result.returncode
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        print(f"Could not start a subprocess: {exc}. Completed checkpoints are retained.", file=sys.stderr)
        return 2
    print(f"Study outputs: {study}. Human faithfulness outcomes require completed review forms.", flush=True)
    return final_status


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, help="Required for collection; not read with --skip-collection.")
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--reports-dir", type=Path, help="Separate reporting version; defaults to out-root/reports.")
    p.add_argument("--release", choices=SUPPORTED_RELEASES,
                   help="Collection remains restricted to 23.05; reporting-only use derives the release from frozen evidence.")
    p.add_argument("--skip-collection", action="store_true")
    # None distinguishes an omitted setting from an explicit request when
    # existing evidence has different, fully recorded collection settings.
    p.add_argument("--rule", choices=RULES)
    p.add_argument("--alpha", type=float)
    p.add_argument("--past-len", type=int)
    p.add_argument("--horizon", type=int)
    p.add_argument("--reps", type=int)
    p.add_argument("--max-episodes", type=int)
    p.add_argument("--min-mapped-top", type=int, default=2)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--history-windows", type=int, default=120)
    p.add_argument("--variants", nargs="+", choices=["primary", "paraphrase"], default=["primary"])
    p.add_argument("--repetitions", type=int, default=1)
    p.add_argument("--max-words", type=int, default=500)
    p.add_argument("--scratch-dir", type=Path)
    p.add_argument("--cpu", action="store_true")
    add_reporting_arguments(p)
    a = p.parse_args(argv)
    validate_reporting_settings(a, p)
    if a.out_root.exists() and not a.out_root.is_dir():
        p.error("out-root must be a directory.")
    if a.scratch_dir and a.scratch_dir.exists() and not a.scratch_dir.is_dir():
        p.error("scratch-dir must be a directory.")
    evidence = a.out_root.resolve() / "evidence"
    study = a.reports_dir.resolve() if a.reports_dir else a.out_root.resolve() / "reports"
    validate_output_locations(evidence, study, p)
    if a.skip_collection:
        try:
            frozen = frozen_evidence_settings(evidence)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            p.error(f"Cannot reuse frozen evidence: {exc}")
        if frozen["protocol"] != "phase2_clean":
            p.error("This full-study driver expects phase2_clean evidence; use the separate reporting entrypoint for another committed protocol.")
        for key in (*COLLECTION_DEFAULTS, "release"):
            requested = getattr(a, key)
            if requested is not None and requested != frozen[key]:
                p.error(f"--{key.replace('_', '-')}={requested!r} disagrees with frozen evidence ({frozen[key]!r}). "
                        "Reporting cannot change the detector or selection; collect separately for a new rule.")
            setattr(a, key, frozen[key])
        print("Using committed evidence settings: " + json.dumps(frozen, sort_keys=True), flush=True)
    else:
        if a.release is not None and a.release != "23.05":
            p.error("This full driver collects HAI 23.05 only; use existing evidence with rerun_reporting.py for other releases.")
        for key, value in COLLECTION_DEFAULTS.items():
            if getattr(a, key) is None:
                setattr(a, key, value)
        if a.data_root is None or not a.data_root.is_dir():
            p.error("data-root must be an existing HAI data directory for collection.")
        name = str(a.data_root).lower().replace("\\", "/").rstrip("/")
        inferred = [r for r in ("20.07", "21.03", "22.04", "23.05")
                    if any(marker in name for marker in ("hai-" + r, "hai_" + r, "hai" + r.replace(".", "")))
                    or name.split("/")[-1] == r]
        if inferred and inferred != ["23.05"]:
            p.error("This driver uses HAI 23.05 boiler context; data-root identifies another or ambiguous release.")
        if not inferred and a.release is None:
            p.error("Cannot infer HAI 23.05 from data-root. Specify --release 23.05 for a custom-named directory.")
        a.release = "23.05"
    try:
        a.context = resolve_context_path(a.release, a.context)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.error(f"Cannot select release-matched context: {exc}")
    if not math.isfinite(a.alpha) or not 0 < a.alpha < 1:
        p.error("alpha must be finite and strictly between zero and one.")
    if any(getattr(a, key) < 1 for key in ("past_len", "horizon", "reps")):
        p.error("past-len, horizon, and reps must be positive.")
    if a.max_episodes < 0:
        p.error("max-episodes must be nonnegative; zero retains all episodes.")
    commands = []
    if not a.skip_collection:
        cmd = [sys.executable, "-u", str(ROOT / "export_hai_evidence.py"),
               "--data-root", str(a.data_root.resolve()), "--out-dir", str(evidence),
               "--release", a.release, "--protocol", "phase2_clean", "--rule", a.rule,
               "--alpha", str(a.alpha), "--past-len", str(a.past_len), "--horizon", str(a.horizon),
               "--reps", str(a.reps), "--max-episodes", str(a.max_episodes),
               "--window-storage", "memmap", "--fail-fast"]
        if a.scratch_dir:
            cmd += ["--scratch-dir", str(a.scratch_dir.resolve())]
        if a.cpu:
            cmd += ["--cpu"]
        commands.append(cmd)
    commands.extend(reporting_commands(a, evidence, study, max_new_reports=a.max_new_reports))
    return execute_commands(commands, study)


if __name__ == "__main__":
    raise SystemExit(main())

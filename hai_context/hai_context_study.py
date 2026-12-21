#!/usr/bin/env python3
"""Prepare, run, resume, inspect, and evaluate a frozen HAI reporting study.

No neural training and no LLM requests occur on import. The separate
export_hai_evidence.py collector creates the rich input bundles.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

import numpy as np

from carespm_context.common import (atomic_csv, atomic_json, atomic_text, canonical,
                                    code_fingerprints, digest, file_digest, read_json,
                                    read_jsonl, writer_lock)
from carespm_context.context import load_context, resolve_context_path
from carespm_context.evidence import infer_evidence_release, records_from_bundle, verify_record
from carespm_context.reporting import (build_payload, call_llm, make_messages,
                                       build_factual_brief, reporting_word_budgets,
                                       render_template, validate_report,
                                       PROMPT_VERSION, VALIDATION_VERSION,
                                       GENERATION_CONTRACT_VERSION,
                                       REPORTING_DESIGN_VERSION)
from carespm_context.evaluation import EVALUATION_VERSION
from carespm_context.store import CONDITIONS, Journal, status_read_only


ROOT = Path(__file__).resolve().parent
DEFAULT_CONTEXT = ROOT / "context" / "context_hai_23_05_boiler.json"


def emit(value):
    print(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), flush=True)


def prepare(a):
    source = Path(a.evidence_dir).resolve()
    out = Path(a.out_dir).resolve()
    if out == source or source in out.parents or out in source.parents:
        raise ValueError("The reporting output must be separate from the collector output, not nested in it.")
    paths = sorted((source / "units").glob("*.npz"))
    if not paths:
        raise FileNotFoundError("No rich units/*.npz bundles. Run export_hai_evidence.py first; a summary CSV is insufficient.")
    release = infer_evidence_release(source)
    context_path = resolve_context_path(release, a.context)
    context = load_context(context_path, release=release)
    records, accounting = [], []
    for path in paths:
        batch, info = records_from_bundle(path, context, top_k=a.top_k, history_windows=a.history_windows)
        retained = [r for r in batch if r["internal"]["mapped_positive_top_count"] >= a.min_mapped_top]
        info.update({"eligible_boiler_records": len(retained), "excluded_by_context_scope": len(batch) - len(retained)})
        records.extend(retained)
        accounting.append(info)
    records.sort(key=lambda r: (r["internal"]["sequence_id"], r["internal"].get("seed") or 0,
                                r["internal"]["window_index"], r["record_id"]))
    if not records:
        raise ValueError("No records met the prespecified context-scope criterion. Inspect collector counts or start a separately declared study with --min-mapped-top 0.")
    if len({r["record_id"] for r in records}) != len(records):
        raise ValueError("Duplicate numerical source bundles/record IDs; remove duplicates from the input inventory.")
    for record in records:
        verify_record(record)
        for with_context in (False, True):
            payload = build_payload(record, with_context)
            # Fail before writing a study or making a model request if the
            # common factual brief cannot fit its prespecified word budget.
            build_factual_brief(payload, max_words=a.max_words)
    text = "".join(canonical(record) + "\n" for record in records)
    definition = {"schema_version": 1, "study": "HAI boiler contextual interpretation addenda", "release": release,
                  "mode": "retrospective", "conditions": list(CONDITIONS),
                  "source_directory": str(source), "sources": accounting,
                  "context_sha256": file_digest(context_path),
                  "selection": {"top_k": a.top_k, "min_mapped_positive_top": a.min_mapped_top,
                                "history_windows": a.history_windows,
                                "criterion": "At least the specified number of positive attributed leading variables have verified boiler roles; no attack labels are consulted."},
                  "n_records": len(records), "n_sequence_clusters": len({r["internal"]["cluster_id"] for r in records}),
                  "variants": a.variants, "repetitions": a.repetitions,
                  "max_words": a.max_words, "code_sha256": code_fingerprints(ROOT),
                  "prompt_version": PROMPT_VERSION,
                  "validation_version": VALIDATION_VERSION,
                  "generation_contract_version": GENERATION_CONTRACT_VERSION,
                  "reporting_design_version": REPORTING_DESIGN_VERSION,
                  "evaluation_version": EVALUATION_VERSION,
                  "reporting_word_budgets": reporting_word_budgets(a.max_words),
                  "claim_review_scope": "interpretive addendum only",
                  "reader_task_scope": "whole composed report",
                  "records_sha256": digest(records),
                  "notes": ["Reports are evaluated conditionally on the frozen selected signals.",
                            "The selected sample is scoped to documented boiler context, not the full HAI plant.",
                            "Repeated seeds and windows from the same test sequence are not independent clusters.",
                            "Template and LLM arms display the same deterministic factual brief within each context condition.",
                            "Human claim support is assessed on the interpretive addendum; copied facts do not enter its denominator.",
                            "Automatic citation checks and factual-brief consistency do not establish semantic faithfulness.",
                            "This addendum experiment differs from earlier full-report generation pilots; their pass rates must not be pooled."]}
    with writer_lock(out):
        manifest = out / "study_manifest.json"
        if manifest.exists():
            if read_json(manifest) != definition or (out / "records.jsonl").read_text(encoding="utf-8") != text:
                raise ValueError("Prepared study differs from the existing frozen study. Use a new directory.")
        else:
            if (out / "checkpoint.sqlite").exists() or (out / "records.jsonl").exists():
                raise ValueError("Unrecognized partial output directory; use a clean directory.")
            atomic_text(out / "records.jsonl", text)
            atomic_json(out / "verified_context.json", context)
            atomic_json(manifest, definition)
            atomic_csv(out / "selection_accounting.csv", [
                {k: v if not isinstance(v, dict) else canonical(v) for k, v in item.items()} for item in accounting])
    return {"prepared": len(records), "sequence_clusters": definition["n_sequence_clusters"],
            "study_directory": str(out), "estimated_llm_requests": len(records) * 2 * len(a.variants) * a.repetitions,
            "message": "No LLM calls have been made. Inspect the evidence and run templates first."}


def load_study(directory):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "study_manifest.json")
    if (manifest.get("reporting_design_version") != REPORTING_DESIGN_VERSION
            or manifest.get("evaluation_version") != EVALUATION_VERSION):
        raise ValueError("This code uses the grounded-addendum reporting experiment. Prepare a new output directory; earlier reporting studies are not migrated or reclassified.")
    records = read_jsonl(directory / "records.jsonl")
    if digest(records) != manifest["records_sha256"]:
        raise ValueError("Frozen record file was changed; use an explicitly new prepared study.")
    if code_fingerprints(ROOT) != manifest["code_sha256"]:
        raise ValueError("Study code changed after preparation. Use a new study directory to preserve provenance.")
    if file_digest(directory / "verified_context.json") != manifest["context_sha256"]:
        # Source JSON and normalized saved JSON can have different whitespace: compare canonical content.
        record_context_hashes = {r["internal"]["context_sha256"] for r in records}
        if record_context_hashes != {digest(read_json(directory / "verified_context.json"))}:
            raise ValueError("Verified context was changed after preparation.")
    for record in records:
        verify_record(record)
    return directory, manifest, records


def read_rows(directory):
    import sqlite3
    path = Path(directory) / "checkpoint.sqlite"
    if not path.exists():
        return []
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
    db.row_factory = sqlite3.Row
    try:
        rows = [dict(row) for row in db.execute("SELECT * FROM reports ORDER BY record_id,condition,variant,repetition")]
        for row in rows:
            row["result"] = json.loads(row["result"]) if row["result"] else None
        return rows
    finally:
        db.close()


def run(a):
    out, manifest, records = load_study(a.study_dir)
    conditions = list(CONDITIONS) if a.conditions == ["all"] else a.conditions
    if "all" in conditions or not set(conditions) <= set(CONDITIONS):
        raise ValueError("Use --conditions all alone, or explicit reporting conditions.")
    llm_requested = any(condition.startswith("llm_") for condition in conditions)
    model = a.model or os.environ.get("CARESPM_LLM_MODEL")
    if llm_requested and not model:
        raise ValueError("Choose --model or set CARESPM_LLM_MODEL. No model or API spending is selected automatically.")
    if llm_requested:
        endpoint = urlsplit(a.base_url)
        if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
            raise ValueError("Use an API base URL without embedded credentials, query parameters, or fragments.")
        if endpoint.scheme not in ("https", "http") or not endpoint.hostname:
            raise ValueError("A valid API base URL is required.")
        if endpoint.hostname not in ("localhost", "127.0.0.1", "::1"):
            if endpoint.scheme != "https":
                raise ValueError("Remote API services require HTTPS.")
            if not os.environ.get(a.api_key_env):
                raise ValueError(f"Set the {a.api_key_env} environment variable before requesting LLM reports.")
    by_id = {r["record_id"]: r for r in records}
    new_count = 0
    with writer_lock(out):
        journal = Journal(out / "checkpoint.sqlite")
        try:
            journal.bind("study_definition", manifest)
            journal.plan(records, manifest["variants"], manifest["repetitions"])
            if llm_requested:
                journal.bind("llm_configuration", {"model": model, "base_url": a.base_url,
                              "max_completion_tokens": a.max_completion_tokens,
                              "token_parameter": a.token_parameter, "json_mode": not a.no_json_mode,
                              "response_format": "none" if a.no_json_mode else a.response_format,
                              "prompt_version": PROMPT_VERSION,
                              "validation_version": VALIDATION_VERSION,
                              "generation_contract_version": GENERATION_CONTRACT_VERSION,
                              "reporting_design_version": REPORTING_DESIGN_VERSION,
                              "evaluation_version": EVALUATION_VERSION,
                              "reporting_word_budgets": manifest["reporting_word_budgets"],
                              "temperature": a.temperature, "seed": a.generation_seed})
            jobs = journal.jobs(conditions, retry_failed=a.retry_failed)
            print(f"Pending selected reports: {len(jobs)}. Completed reports are skipped.", flush=True)
            for job in jobs:
                record = by_id[job["record_id"]]
                snapshot = canonical(record)
                payload = build_payload(record, with_context=job["condition"].endswith("_context"))
                started = time.perf_counter()
                attempt_id = journal.begin(job["job_id"])
                result = None
                try:
                    if job["condition"].startswith("template_"):
                        report = render_template(payload, max_words=manifest["max_words"])
                        validation = validate_report(report, payload, max_words=manifest["max_words"])
                        result = {"report": report, "payload": payload, "validation": validation,
                                  "elapsed_seconds": time.perf_counter() - started,
                                  "messages": [], "usage": {}, "raw_response": None,
                                  "raw_text": canonical(report["interpretation"]),
                                  "generated_report": None,
                                  "interpretation_origin": "deterministic_template",
                                  "reporting_design_version": REPORTING_DESIGN_VERSION,
                                  "prompt_version": PROMPT_VERSION,
                                  "validation_version": VALIDATION_VERSION,
                                  "generation_contract_version": GENERATION_CONTRACT_VERSION,
                                  "factual_brief_sha256": digest(report["factual_brief"])}
                    else:
                        result = call_llm(payload, model=model, base_url=a.base_url,
                                          api_key_env=a.api_key_env, timeout=a.timeout,
                                          max_attempts=a.max_attempts, variant=job["variant"],
                                          max_words=manifest["max_words"],
                                          max_completion_tokens=a.max_completion_tokens,
                                          temperature=a.temperature, seed=a.generation_seed,
                                          json_mode=not a.no_json_mode, response_format=a.response_format,
                                          token_parameter=a.token_parameter)
                        result["payload"] = payload
                    if canonical(record) != snapshot:
                        raise RuntimeError("Reporting altered its numerical evidence record.")
                    result["frozen_evidence_sha256"] = record["evidence_sha256"]
                    result["input_invariance_passed"] = True
                    validation = result.get("validation") or {}
                    valid = (validation.get("schema_valid", False)
                             and validation.get("reference_integrity_valid", False)
                             and validation.get("factual_brief_consistent", False))
                    if (result.get("generation_error") or validation.get("numeric_errors")
                            or not validation.get("within_word_limit", True)
                            or not validation.get("within_interpretation_word_limit", True)):
                        valid = False
                    status = "complete" if valid else "invalid"
                    journal.finish(job["job_id"], attempt_id, status, result=result,
                                   error=result.get("generation_error"))
                except Exception as exc:
                    # The HTTP adapter redacts provider error bodies and credentials.
                    journal.finish(job["job_id"], attempt_id, "failed", error=f"{type(exc).__name__}: {exc}")
                    print(f"FAILED {job['job_id']}: {exc}", file=sys.stderr, flush=True)
                    if a.fail_fast:
                        raise
                new_count += 1
                state = journal.export_progress(out)
                warning_count = ((result.get("validation") or {}).get("n_contract_warnings", 0)
                                 if isinstance(result, dict) else 0)
                print(f"Saved {job['condition']} {job['record_id']}: "
                      f"{state['complete']} complete, {state['invalid']} invalid, {state['failed']} failed / {state['planned']} planned", flush=True)
                if warning_count:
                    print(f"  Output-contract warnings retained: {warning_count}; inspect the saved validation.", flush=True)
                if isinstance(result, dict):
                    # Print saved reasons, without revalidating, repairing, or
                    # retrying a generated response. This makes pilot failures
                    # diagnosable from the console as well as the checkpoint.
                    saved_validation = result.get("validation") or {}
                    issues = ([str(result["generation_error"])]
                              if result.get("generation_error") else [])
                    issues.extend(str(issue) for issue in saved_validation.get("errors", []))
                    if saved_validation.get("within_word_limit") is False:
                        issues.append(f"Narrative has {saved_validation.get('word_count')} words; limit={manifest['max_words']}.")
                    if saved_validation.get("within_interpretation_word_limit") is False:
                        issues.append("Interpretive addendum exceeds its prespecified word budget.")
                    if issues:
                        print("  Saved rejection reasons: " + " | ".join(
                            issue.replace("\n", " ") for issue in issues[:6]), flush=True)
                        if len(issues) > 6:
                            print(f"  {len(issues) - 6} additional reasons are stored in the checkpoint.", flush=True)
                if a.max_new_reports is not None and new_count >= a.max_new_reports:
                    break
        except KeyboardInterrupt:
            print("Interrupted. Completed responses remain committed; an uncommitted request may incur a repeated API charge on resume.", file=sys.stderr)
            return {"interrupted": True, **journal.export_progress(out)}
        finally:
            state = journal.export_progress(out)
            journal.close()
    return state


def demo(a):
    """Create synthetic software-test bundles, never represented as HAI results."""
    out = Path(a.out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new empty --out-dir for the synthetic demo.")
    evidence_dir = out / "demo_evidence"
    units = evidence_dir / "units"
    units.mkdir(parents=True)
    names = np.array(["P1_PIT01", "P1_PCV01D", "P1_PCV01Z", "P1_PCV02D", "P1_PCV02Z", "P2_UNKNOWN"])
    for sequence in range(2):
        n, p, length, horizon = 70, len(names), 30, 5
        rng = np.random.default_rng(100 + sequence)
        scores = 1 + rng.uniform(0, .2, n)
        selected = np.array([20, 50], dtype=int)
        predictions = np.zeros(n, dtype=int)
        for index in selected:
            scores[index:index + 3] += 3
            predictions[index:index + 3] = 1
        attr = np.array([[.3, .25, .2, .1, .08, .02], [.12, .3, .25, .2, .08, .02]])
        origins = np.arange(length - 1, length - 1 + n)
        stem = units / f"demo_{sequence}"
        np.savez_compressed(stem.with_suffix(".npz"), scores=scores, parts=rng.uniform(.1, 2, (n, 6)),
                            predictions=predictions, thresholds=np.full(n, 2.5), origins=origins,
                            available_rows=origins + horizon, selected_indices=selected,
                            attributions=attr, departure_excess=attr * 6, reconstruction_excess=attr * 5,
                            signed_mean=np.array([[1.5, .9, .8, -.4, -.3, .0], [.8, -1., -1.2, .2, .1, .0]]),
                            slope=rng.normal(0, .01, (2, p)), dispersion_ratio=rng.uniform(.7, 1.3, (2, p)),
                            feature_names=names)
        atomic_json(stem.with_suffix(".json"), {"schema_version": 1, "unit_id": f"demo_{sequence}",
                    "sequence_id": f"synthetic_software_test_{sequence}", "release": "23.05", "seed": 100 + sequence,
                    "protocol": "synthetic_software_test", "rule": "demo_threshold", "L": length, "H": horizon,
                    "component_names": ["err", "recon", "knn", "dyn", "regime", "vol"],
                    "reporting_mode": "retrospective", "selection": {"data_origin": "synthetic_software_test"}})
    args = argparse.Namespace(evidence_dir=evidence_dir, context=DEFAULT_CONTEXT, out_dir=out / "demo_study",
                              top_k=5, min_mapped_top=2, history_windows=30, variants=["primary"],
                              repetitions=1, max_words=500)
    prepared = prepare(args)
    study = out / "demo_study"
    manifest = read_json(study / "study_manifest.json")
    records = read_jsonl(study / "records.jsonl")
    for record in records:
        record["facts"].insert(0, {"id": "E_DEMO", "kind": "limitation",
                                   "text": "These numbers are synthetic software-test data, not HAI measurements or study results."})
        record["required_fact_ids"].insert(0, "E_DEMO")
        record["internal"]["data_origin"] = "synthetic_software_test"
        record["evidence_sha256"] = digest({k: v for k, v in record.items() if k not in ("internal", "evidence_sha256")})
    manifest["records_sha256"] = digest(records)
    manifest["study"] = "Synthetic software demo — not HAI experimental results"
    atomic_text(study / "records.jsonl", "".join(canonical(r) + "\n" for r in records))
    atomic_json(study / "study_manifest.json", manifest)
    run_args = argparse.Namespace(study_dir=study, conditions=["template_numeric", "template_context"], model=None,
        base_url="https://api.openai.com/v1", api_key_env="OPENAI_API_KEY", max_completion_tokens=4096,
        token_parameter="max_completion_tokens", no_json_mode=False, response_format="json_schema",
        temperature=None, generation_seed=None,
        timeout=60., max_attempts=3, retry_failed=False, max_new_reports=None, fail_fast=True)
    state = run(run_args)
    from carespm_context.showcase import export_cases
    cases = export_cases(study, read_jsonl(study / "records.jsonl"), read_rows(study), limit=4)
    return {"data_origin": "synthetic software test only", "prepared": prepared, "checkpoint": state, "cases": cases}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prepare", help="Freeze rich numerical bundles into label-blind study records.")
    q.add_argument("--evidence-dir", type=Path, required=True)
    q.add_argument("--out-dir", type=Path, required=True)
    q.add_argument("--context", type=Path,
                   help="Verified context JSON; defaults to the exact release inferred from bundle metadata.")
    q.add_argument("--top-k", type=int, default=8)
    q.add_argument("--min-mapped-top", type=int, default=2,
                   help="Prespecified minimum positive-weight leading variables with verified boiler roles.")
    q.add_argument("--history-windows", type=int, default=120)
    q.add_argument("--variants", nargs="+", choices=["primary", "paraphrase"], default=["primary"])
    q.add_argument("--repetitions", type=int, default=1)
    q.add_argument("--max-words", type=int, default=500)
    q = sub.add_parser("run", help="Generate reports, checkpoint each response, and resume identical work.")
    q.add_argument("--study-dir", type=Path, required=True)
    q.add_argument("--conditions", nargs="+", choices=["all", *CONDITIONS], default=["all"])
    q.add_argument("--model", help="Explicit provider model identifier; alternatively CARESPM_LLM_MODEL.")
    q.add_argument("--base-url", default="https://api.openai.com/v1")
    q.add_argument("--api-key-env", default="OPENAI_API_KEY")
    q.add_argument("--temperature", type=float)
    q.add_argument("--generation-seed", type=int)
    q.add_argument("--timeout", type=float, default=60.)
    q.add_argument("--max-attempts", type=int, default=3)
    q.add_argument("--max-completion-tokens", type=int, default=4096)
    q.add_argument("--token-parameter", choices=["max_completion_tokens", "max_tokens"], default="max_completion_tokens")
    output_group = q.add_mutually_exclusive_group()
    output_group.add_argument("--response-format", choices=["json_schema", "json_object"],
                              default="json_schema",
                              help="Request the constrained report schema by default; json_object is an explicit compatibility mode.")
    output_group.add_argument("--no-json-mode", action="store_true",
                              help="Explicitly omit provider response-format constraints; returned content is still validated.")
    q.add_argument("--max-new-reports", type=int)
    q.add_argument("--retry-failed", action="store_true", help="Retry transport/runtime failures, never cherry-pick invalid generated content.")
    q.add_argument("--fail-fast", action="store_true",
                   help="Stop on transport/runtime exceptions; invalid generated outputs are saved and do not trigger retries.")
    q = sub.add_parser("status", help="Read-only checkpoint progress.")
    q.add_argument("--study-dir", type=Path, required=True)
    q = sub.add_parser("review-export", help="Create blinded human-review packets and blank rating forms.")
    q.add_argument("--study-dir", type=Path, required=True)
    q.add_argument("--seed", type=int, default=2026)
    q = sub.add_parser("summarize", help="Export automatic checks and optional actual human-reviewed outcomes.")
    q.add_argument("--study-dir", type=Path, required=True)
    q.add_argument("--reviews", nargs="*", type=Path, default=[])
    q.add_argument("--bootstrap-reps", type=int, default=2000)
    q.add_argument("--seed", type=int, default=2026)
    q = sub.add_parser("showcase", help="Export self-contained HTML case comparisons with numerical plots.")
    q.add_argument("--study-dir", type=Path, required=True)
    q.add_argument("--limit", type=int, default=6)
    q.add_argument("--attempted-llm", action="store_true",
                   help="Show attempted LLM records in record-ID order, including invalid/failed jobs; intended for pilot inspection.")
    q = sub.add_parser("demo", help="Offline synthetic software demo; templates only, no training or API calls.")
    q.add_argument("--out-dir", type=Path, required=True)
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    for key in ("top_k", "history_windows", "repetitions", "max_words", "max_attempts", "max_completion_tokens", "bootstrap_reps", "limit"):
        if hasattr(a, key) and getattr(a, key) < 1:
            p.error(key + " must be positive.")
    if getattr(a, "min_mapped_top", 0) < 0:
        p.error("min-mapped-top must be nonnegative.")
    if getattr(a, "max_new_reports", None) is not None and a.max_new_reports < 1:
        p.error("max-new-reports must be positive.")
    if hasattr(a, "variants") and len(set(a.variants)) != len(a.variants):
        p.error("Prompt variants must be unique.")
    if getattr(a, "max_words", 500) < 50:
        p.error("max-words must be at least 50.")
    if hasattr(a, "min_mapped_top") and a.min_mapped_top > a.top_k:
        p.error("min-mapped-top cannot exceed top-k.")
    try:
        if a.command == "prepare":
            result = prepare(a)
        elif a.command == "run":
            result = run(a)
        elif a.command == "status":
            result = status_read_only(a.study_dir / "checkpoint.sqlite")
        elif a.command == "demo":
            result = demo(a)
        else:
            out, manifest, records = load_study(a.study_dir)
            rows = read_rows(out)
            if a.command == "review-export":
                from carespm_context.evaluation import export_review
                with writer_lock(out):
                    result = export_review(out, records, rows, a.seed)
            elif a.command == "summarize":
                from carespm_context.evaluation import summarize
                with writer_lock(out):
                    result = summarize(out, records, rows, a.reviews, a.bootstrap_reps, a.seed)
            elif a.command == "showcase":
                from carespm_context.showcase import export_cases
                if a.attempted_llm:
                    attempted = {r["record_id"] for r in rows
                                 if r["condition"].startswith("llm_") and r.get("attempts", 0) > 0}
                    records = sorted((r for r in records if r["record_id"] in attempted),
                                     key=lambda r: r["record_id"])
                    if not records:
                        raise ValueError("No LLM jobs have been attempted; omit --attempted-llm to view templates.")
                with writer_lock(out):
                    result = export_cases(out, records, rows, limit=a.limit)
                result["selection"] = ("attempted_llm_records_by_id_including_invalid_and_failed"
                                       if a.attempted_llm else "frozen_record_order")
        emit(result)
        if a.command == "run":
            if result.get("interrupted"):
                return 130
            selected = list(CONDITIONS) if a.conditions == ["all"] else a.conditions
            if any(result.get("by_condition", {}).get(c, {}).get(s, 0)
                   for c in selected for s in ("invalid", "failed")):
                return 2
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Inspect saved CARESPM reporting diagnostics without regenerating reports.

Use a completed/stopped reporting checkpoint, or a stable copied checkpoint
with its matching WAL if present. This is not a live SQLite backup utility.
The source files are opened only for reading. A private temporary byte copy
is queried with SQLite mode=ro and PRAGMA query_only; source sidecars are never
created or modified. Saved statuses and validation results are not recomputed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile


SCHEMA_VERSION = 1
REQUIRED_COLUMNS = {"job_id", "record_id", "condition", "status", "attempts", "result", "error"}
OPTIONAL_COLUMNS = ("variant", "repetition", "started_at", "finished_at")
VALIDATION_FIELDS = ("schema_valid", "reference_integrity_valid", "structured_numeric_accuracy",
                     "within_word_limit", "word_count", "n_claims", "n_numeric_claims",
                     "n_correct_numeric_claims", "claimed_required_coverage", "cited_required_coverage",
                     "claimed_evidence_coverage", "cited_evidence_coverage", "has_limitation",
                     "has_next_check", "validation_version", "coverage_scope",
                     "factual_brief_consistent", "factual_brief_word_count",
                     "interpretation_word_count", "within_interpretation_word_limit",
                     "semantic_faithfulness_assessed", "n_contract_warnings", "contract_warnings")
ERROR_FIELDS = ("errors", "schema_errors", "reference_errors", "numeric_errors")


def _source_files(checkpoint):
    """Stat only the database and WAL; SHM is rebuilt in the private copy."""
    journal = Path(str(checkpoint) + "-journal")
    if journal.exists() and journal.stat().st_size:
        raise ValueError("A nonempty SQLite rollback journal is present. Stop the writer and let it close cleanly before auditing.")
    files = {"database": checkpoint}
    wal = Path(str(checkpoint) + "-wal")
    if wal.exists():
        files["wal"] = wal
    states = {}
    for key, path in files.items():
        stat = path.stat()
        if not path.is_file():
            raise ValueError(f"Checkpoint source is not a regular file: {path}")
        states[key] = (path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return states


def _copy_stable_source(checkpoint, directory):
    before = _source_files(checkpoint)
    target = Path(directory) / "checkpoint.sqlite"
    hashes = {}
    for key, signature in before.items():
        destination = target if key == "database" else Path(str(target) + "-wal")
        digest = hashlib.sha256()
        with signature[0].open("rb") as source, destination.open("xb") as output:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
                output.write(chunk)
        hashes[key] = digest.hexdigest()
    if _source_files(checkpoint) != before:
        raise ValueError("Checkpoint changed while it was copied. Stop reporting or obtain a stable checkpoint before auditing.")
    return target, hashes


def _reject_constant(value):
    raise ValueError(f"Nonstandard JSON numeric constant: {value}")


def _saved_result(raw):
    if raw is None:
        return {}, None
    try:
        result = json.loads(raw, parse_constant=_reject_constant)
        if not isinstance(result, dict):
            raise ValueError("Saved result is not a JSON object.")
        return result, None
    except (TypeError, ValueError, UnicodeError) as exc:
        return {}, f"{type(exc).__name__}: {exc}"


def _saved_error_list(value):
    # Do not drop malformed diagnostics or infer a replacement validation.
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _reason_groups(job):
    """Categorize saved diagnostics, never decide whether a report is valid."""
    categories = []
    generation = job.get("generation_error")
    truncated = job.get("finish_reason") == "length" or (
        isinstance(generation, str) and "finish_reason=length" in generation)
    if truncated:
        categories.append("truncated")
    references = job["saved_validation"]["reference_errors"]
    missing = [e for e in references if isinstance(e, str)
               and e.startswith("Claimed essential fact ") and "has no cited narrative claim" in e]
    duplicate = [e for e in references if isinstance(e, str)
                 and "essential_fact_ids" in e and "duplicate" in e.lower()]
    if missing:
        categories.append("essential_fact_without_narrative_citation")
    if duplicate:
        categories.append("duplicate_essential_ids")
    if job["saved_validation"].get("within_word_limit") is False:
        categories.append("word_limit")
    if job["saved_validation"]["numeric_errors"]:
        categories.append("numeric_mismatch")
    if job["saved_validation"]["schema_errors"] and not truncated:
        categories.append("schema_error_without_truncation")
    if any(e not in missing and e not in duplicate for e in references):
        categories.append("other_reference_error")
    if generation and not truncated:
        categories.append("other_generation_error")
    if job.get("saved_result_parse_error") or job.get("saved_validation_parse_error"):
        categories.append("unreadable_saved_diagnostics")
    return categories or ["unclassified_saved_invalid"]


def _job_diagnostic(row):
    result, parse_error = _saved_result(row["result"])
    validation = result.get("validation")
    if validation is None:
        validation = {}
    validation_error = None
    if not isinstance(validation, dict):
        validation_error = "Saved validation is not a JSON object."
        validation = {}
    usage = result.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    request = result.get("request_parameters")
    request = request if isinstance(request, dict) else {}
    saved_validation = {key: validation.get(key) for key in VALIDATION_FIELDS}
    saved_validation.update({key: _saved_error_list(validation.get(key)) for key in ERROR_FIELDS})
    diagnostic = {
        "job_id": row["job_id"], "record_id": row["record_id"], "condition": row["condition"],
        "saved_status": row["status"], "job_attempt_count": row["attempts"],
        "request_attempt_count": result.get("attempts"),
        "variant": row["variant"], "repetition": row["repetition"],
        "started_at": row["started_at"], "finished_at": row["finished_at"],
        "provider_model": result.get("provider_model"), "finish_reason": result.get("finish_reason"),
        "reporting_design_version": result.get("reporting_design_version"),
        "prompt_version": result.get("prompt_version"),
        "generation_contract_version": result.get("generation_contract_version"),
        "tokens": {key: usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
        "requested_token_limit": request.get("max_completion_tokens", request.get("max_tokens")),
        "elapsed_seconds": result.get("elapsed_seconds"),
        "saved_error": row["error"], "generation_error": result.get("generation_error"),
        "saved_result_parse_error": parse_error, "saved_validation_parse_error": validation_error,
        "saved_validation": saved_validation,
    }
    # The status check is intentional: valid/failed/pending saved jobs are not
    # relabeled from validation flags, nor included in the invalid denominator.
    diagnostic["invalid_reason_groups"] = _reason_groups(diagnostic) if row["status"] == "invalid" else []
    return diagnostic


def diagnose(checkpoint):
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    with tempfile.TemporaryDirectory(prefix="carespm_checkpoint_audit_") as temporary:
        copied, hashes = _copy_stable_source(checkpoint, temporary)
        db = sqlite3.connect(copied.as_uri() + "?mode=ro", uri=True, timeout=5)
        try:
            db.execute("PRAGMA query_only=ON")
            if db.execute("PRAGMA query_only").fetchone()[0] != 1:
                raise ValueError("Read-only SQLite query guard could not be established.")
            integrity = [row[0] for row in db.execute("PRAGMA quick_check")]
            if integrity != ["ok"]:
                raise ValueError("SQLite integrity check did not return ok.")
            table = db.execute("SELECT type,sql FROM sqlite_master WHERE name='reports'").fetchone()
            if not table or table[0] != "table" or "CREATE VIRTUAL TABLE" in (table[1] or "").upper():
                raise ValueError("Checkpoint has no ordinary reports table.")
            columns = {row[1] for row in db.execute("PRAGMA table_info(reports)")}
            missing = sorted(REQUIRED_COLUMNS - columns)
            if missing:
                raise ValueError("reports table lacks required columns: " + ", ".join(missing))
            counts = [dict(condition=row[0], status=row[1], count=row[2]) for row in db.execute(
                "SELECT condition,status,COUNT(*) FROM reports GROUP BY condition,status ORDER BY condition,status")]
            selected_columns = ["job_id", "record_id", "condition", "status", "attempts", "result", "error"]
            selected_columns += [key if key in columns else "NULL AS " + key for key in OPTIONAL_COLUMNS]
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT " + ",".join(selected_columns) + " FROM reports "
                              "WHERE substr(condition,1,4)='llm_' "
                              "AND (attempts>0 OR result IS NOT NULL OR error IS NOT NULL "
                              "OR status NOT IN ('pending','running')) ORDER BY record_id,condition,job_id")
            jobs = [_job_diagnostic(dict(row)) for row in rows]
        finally:
            db.close()
    invalid = [job for job in jobs if job["saved_status"] == "invalid"]
    groups = defaultdict(list)
    for job in invalid:
        for category in job["invalid_reason_groups"]:
            groups[category].append(job["job_id"])
    word_limit = [job for job in invalid if "word_limit" in job["invalid_reason_groups"]]
    by_condition = defaultdict(Counter)
    for job in invalid:
        by_condition[job["condition"]].update(job["invalid_reason_groups"])
    return {
        "schema_version": SCHEMA_VERSION, "checkpoint": str(checkpoint),
        "source_sha256": hashes, "read_mode": "stable temporary copy; SQLite mode=ro; PRAGMA query_only=ON",
        "saved_status_counts": counts, "total_jobs": sum(row["count"] for row in counts),
        "attempted_llm_jobs": len(jobs), "invalid_llm_jobs": len(invalid),
        "invalid_reasons": {
            "counts": {key: len(value) for key, value in sorted(groups.items())},
            "job_ids": dict(sorted(groups.items())),
            "by_condition": {key: dict(sorted(value.items())) for key, value in sorted(by_condition.items())},
            "groups_overlap": True,
            "jobs_with_multiple_groups": sum(len(job["invalid_reason_groups"]) > 1 for job in invalid),
            "word_limit_jobs_also_in_other_groups": sum(len(job["invalid_reason_groups"]) > 1 for job in word_limit),
            "word_limit_only_jobs": sum(len(job["invalid_reason_groups"]) == 1 for job in word_limit),
        },
        "llm_jobs": jobs,
        "notes": ["Statuses and validation fields are copied from the saved checkpoint, not revalidated.",
                  "Invalid-reason groups can overlap; do not add their counts as independent failures.",
                  "Missing values mean absent saved diagnostics, not a passing validation.",
                  "Automatic checks do not establish semantic faithfulness or contextual usefulness.",
                  "In the grounded-addendum design, copied factual statements are excluded from interpretation claim assessment; numeric-copy accuracy is not an LLM outcome.",
                  "Raw prompts, payloads, responses, and report prose are omitted.",
                  "Use a completed/stopped checkpoint. This temporary-copy audit is not a live backup guarantee."],
    }


def _tsv(rows, fieldnames):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(row.get(key), ensure_ascii=False, allow_nan=False)
                         if isinstance(row.get(key), (dict, list)) else row.get(key) for key in fieldnames})
    return buffer.getvalue().encode("utf-8")


def audit_files(audit):
    flattened = []
    for job in audit["llm_jobs"]:
        row = {key: value for key, value in job.items() if key not in ("tokens", "saved_validation")}
        row.update(job["tokens"])
        row.update(job["saved_validation"])
        flattened.append(row)
    fields = ["job_id", "record_id", "condition", "saved_status", "job_attempt_count", "request_attempt_count",
              "variant", "repetition", "started_at", "finished_at", "provider_model", "finish_reason",
              "reporting_design_version", "prompt_version", "generation_contract_version",
              "prompt_tokens", "completion_tokens", "total_tokens", "requested_token_limit", "elapsed_seconds",
              *VALIDATION_FIELDS, "saved_error", "generation_error", *ERROR_FIELDS,
              "saved_result_parse_error", "saved_validation_parse_error", "invalid_reason_groups"]
    grouped = [{"reason": reason, "count": count, "groups_overlap": True,
                "job_ids": audit["invalid_reasons"]["job_ids"][reason]}
               for reason, count in audit["invalid_reasons"]["counts"].items()]
    return {
        "checkpoint_diagnostics.json": (json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8"),
        "llm_jobs.tsv": _tsv(flattened, fields),
        "status_counts.tsv": _tsv(audit["saved_status_counts"], ["condition", "status", "count"]),
        "invalid_reasons.tsv": _tsv(grouped, ["reason", "count", "groups_overlap", "job_ids"]),
    }


def write_audits(out_dir, audit):
    """Write only into a new/empty directory or accept an identical prior audit."""
    directory = Path(out_dir).expanduser().resolve()
    files = audit_files(audit)
    if directory.exists():
        if not directory.is_dir():
            raise ValueError("Audit output is not a directory.")
        contents = list(directory.iterdir())
        if contents:
            equal = set(path.name for path in contents) == set(files)
            equal = equal and all(path.is_file() and not path.is_symlink()
                                  and path.read_bytes() == files[path.name] for path in contents)
            if equal:
                return directory
            raise ValueError("Audit output is nonempty and differs. Choose a NEW directory; no files were overwritten.")
    else:
        directory.mkdir(parents=True)
    for name, contents in files.items():
        with (directory / name).open("xb") as stream:
            stream.write(contents)
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, help="New/empty directory for JSON and TSV audits; identical existing audits are accepted.")
    args = parser.parse_args(argv)
    try:
        audit = diagnose(args.checkpoint)
        if args.out_dir is not None:
            write_audits(args.out_dir, audit)
        print(json.dumps(audit, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}", "source_writes_performed": False}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

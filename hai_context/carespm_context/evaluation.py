"""Blinded report review and paired, sequence-clustered descriptive evaluation.

Automatic consistency checks are deliberately NOT labelled faithfulness. Human
claim support and optional coverage refer ONLY to the interpretive addendum and
are calculated only for complete reviewer forms. Fixed factual sentences never
enter the claim-support denominator. Whole-report reader tasks include both sections. Prompt repetitions do not create independent observations. With fewer
than five independent sequence clusters, confidence intervals are not reported.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import atomic_csv, atomic_json, atomic_text, canonical, digest
from .reporting import build_payload
from .store import CONDITIONS


EVALUATION_VERSION = "hai-addendum-evaluation-v1"
REPORTING_DESIGN_VERSION = "hai-grounded-addendum-v1"

AUTO = ("schema_valid", "reference_integrity_valid", "citation_id_validity",
        "cited_required_coverage", "cited_evidence_coverage", "cited_context_coverage",
        "factual_brief_consistent", "has_next_check", "has_limitation", "elapsed_seconds")
HUMAN = ("human_supported_rate", "human_unsupported_rate", "human_contradiction_rate",
         "human_not_assessable_rate", "human_unsupported_causal_rate",
         "human_addendum_required_coverage", "human_addendum_evidence_coverage", "human_addendum_context_coverage",
         "reader_task_accuracy", "reader_completion_seconds", "reader_clarity")
STATUSES = {"pending", "running", "complete", "invalid", "failed"}
SUPPORT = {"supported", "unsupported", "contradicted", "not_assessable"}
CLAIM_FIELDS = ["review_type", "blinded_id", "claim_id", "claim_kind", "claim_text",
                "evidence_ids", "reviewer_id", "support_class",
                "unsupported_causal_assertion", "notes"]
COVERAGE_FIELDS = ["review_type", "blinded_id", "fact_id", "fact_text", "reviewer_id", "covered", "notes"]
TASK_FIELDS = ["review_type", "blinded_id", "reader_id", "task_correct", "completion_seconds", "clarity", "notes"]


def _index(records, rows):
    recs = {}
    for record in records:
        rid = record.get("record_id")
        if not isinstance(rid, str) or not rid or rid in recs:
            raise ValueError("Missing or duplicate record_id")
        if not isinstance(record.get("internal", {}).get("cluster_id"), str):
            raise ValueError("Each record requires an independent sequence cluster_id")
        recs[rid] = record
    jobs, logical = {}, set()
    for row in rows:
        required = {"job_id", "record_id", "condition", "variant", "repetition", "status", "result"}
        if not isinstance(row, dict) or not required <= set(row):
            raise ValueError("Malformed journal result row")
        jid = row["job_id"]
        if not isinstance(jid, str) or not jid or jid in jobs:
            raise ValueError("Missing or duplicate job_id")
        if row["record_id"] not in recs or row["condition"] not in CONDITIONS:
            raise ValueError("Journal row references an unknown record or reporting condition")
        if row["status"] not in STATUSES or row["variant"] not in {"primary", "paraphrase"}:
            raise ValueError("Unknown journal status or prompt variant")
        if type(row["repetition"]) is not int or row["repetition"] < 0:
            raise ValueError("Invalid repetition index")
        key = (row["record_id"], row["condition"], row["variant"], row["repetition"])
        if key in logical:
            raise ValueError("Duplicate record/condition/variant/repetition")
        logical.add(key)
        result = row["result"]
        if result is not None and not isinstance(result, dict):
            raise ValueError("A saved result must be an object or null")
        if row["status"] == "complete" and not isinstance(result, dict):
            raise ValueError("A completed row must have a saved result")
        if isinstance(result, dict):
            design = result.get("reporting_design_version")
            if design is not None and design != REPORTING_DESIGN_VERSION:
                raise ValueError("Report belongs to a different reporting design: " + jid)
            report = result.get("report")
            if isinstance(report, dict) and "claims" in report:
                raise ValueError("Legacy full-report output cannot be evaluated as an interpretive addendum: " + jid)
            if row["status"] == "complete" and (not isinstance(report, dict)
                    or not isinstance(report.get("factual_brief"), list)
                    or not isinstance(report.get("interpretation"), dict)):
                raise ValueError("A complete addendum report requires separate factual_brief and interpretation sections: " + jid)
        jobs[jid] = row
    _verify_shared_briefs(rows)
    return recs, jobs


def _verify_shared_briefs(rows):
    """Detect unequal displayed evidence within matched reporting conditions.

    This is a software/design check. It does not score an LLM's numerical ability
    or recompute saved validation. Missing invalid output is retained as missing.
    """
    briefs = {}
    for row in rows:
        report = (row.get("result") or {}).get("report")
        if not isinstance(report, dict) or not isinstance(report.get("factual_brief"), list):
            continue
        key = (row["record_id"], row["condition"].endswith("_context"))
        encoded = canonical(report["factual_brief"])
        if key in briefs and briefs[key] != encoded:
            raise ValueError("Matched template/LLM reports have different frozen factual briefs: " + row["record_id"])
        briefs[key] = encoded


def _payload(record, row):
    expected = build_payload(record, with_context=row["condition"].endswith("_context"))
    stored = (row.get("result") or {}).get("payload")
    if stored is not None and stored != expected:
        raise ValueError("Stored report payload disagrees with frozen evidence: " + row["job_id"])
    return expected


def _reviewable(row):
    # Invalid responses are included, not selected away after generation.
    return row["status"] in {"complete", "invalid"} and isinstance(row.get("result"), dict)


def _review_claims(row):
    """Return ONLY interpretive claims, never deterministic factual sentences.

    Malformed free text is exported for inspection and addendum-coverage review,
    but no invented segmentation is used for a claim-level support rate.
    """
    report = (row.get("result") or {}).get("report")
    interpretation = report.get("interpretation") if isinstance(report, dict) else None
    if not isinstance(interpretation, dict) or not isinstance(interpretation.get("claims"), list):
        return []
    claims = interpretation["claims"]
    if not all(isinstance(c, dict) and isinstance(c.get("kind"), str)
               and isinstance(c.get("text"), str)
               and isinstance(c.get("evidence_ids"), list)
               and all(isinstance(fid, str) for fid in c["evidence_ids"])
               for c in claims):
        return []
    return claims


def _blinded(seed, job_id):
    return "B" + hashlib.sha256((str(seed) + "\0" + job_id).encode()).hexdigest()[:20]


def _html_report(blinded_id, payload, factual_brief, claims_list, raw_text):
    escape = lambda x: html.escape(str(x), quote=True)
    brief = "".join(
        f'<li><p>{escape(c.get("text", ""))}</p>'
        f'<small>References: {escape(", ".join(map(str, c.get("evidence_ids", [])))) or "none"}</small></li>'
        for c in factual_brief if isinstance(c, dict))
    claims = "".join(
        f'<li><strong>C{i:03d} · {escape(c["kind"])}</strong><p>{escape(c["text"])}</p>'
        f'<small>References: {escape(", ".join(c["evidence_ids"])) or "none"}</small></li>'
        for i, c in enumerate(claims_list, 1))
    raw = ("<details><summary>Original interpretive output</summary><pre>" + escape(raw_text) + "</pre></details>") if raw_text else ""
    if not claims_list:
        raw = "<p>No usable structured claim list was returned for the interpretive addendum. Claim-level support is unavailable; inspect the original output. Do not score the fixed brief as generated interpretation.</p>" + (raw or "<p>No interpretive output returned.</p>")
    facts = "".join(f'<tr><td>{escape(f["id"])}</td><td>{escape(f["text"])}</td></tr>'
                    for f in payload["facts"] + payload.get("context_facts", []))
    return ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Report {escape(blinded_id)}</title>'
            '<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1080px;margin:36px auto;padding:0 20px;color:#172432}'
            'li{margin-bottom:18px}p{margin:4px 0}table{border-collapse:collapse;width:100%}'
            'td{border-bottom:1px solid #ddd;padding:8px;vertical-align:top}td:first-child{font:12px monospace;width:180px}'
            'small{color:#536374}h1{font-size:25px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>'
            f'<h1>Report {escape(blinded_id)}</h1>'
            '<h2>Fixed factual brief</h2><p>This section is supplied by deterministic code. '
            'It is shared by the two reporting mechanisms within the same information condition '
            'and is excluded from claim-support ratings.</p>'
            f'<ul>{brief}</ul><h2>Interpretive addendum</h2>'
            '<p>Rate only the numbered claims below for support. Whole-report reader tasks use both sections.</p>'
            f'<ol>{claims}</ol>{raw}'
            '<h2>Evidence available to the reporting method</h2>'
            '<p>Assess support from these facts. An existing reference identifier alone does not establish that a claim is supported.</p>'
            f'<table>{facts}</table></html>\n')


def export_review(study_dir: Path, records: list[dict], rows: list[dict], seed: int = 2026) -> dict:
    """Create a reproducible blinded snapshot; never overwrite entered ratings.

    Identical calls reuse an existing snapshot and verify its immutable report
    files. More completed jobs create a new snapshot. Keep evaluator_only away
    from blinded reviewers. Natural wording may still reveal a report's origin.
    """
    study_dir = Path(study_dir)
    recs, jobs = _index(records, rows)
    selected = sorted((row for row in rows if _reviewable(row)), key=lambda r: _blinded(seed, r["job_id"]))
    immutable, claim_rows, coverage_rows, task_rows, key_rows = {}, [], [], [], []
    for row in selected:
        rid, jid = row["record_id"], row["job_id"]
        bid = _blinded(seed, jid)
        payload = _payload(recs[rid], row)
        report = row["result"].get("report")
        factual_brief = report.get("factual_brief", []) if isinstance(report, dict) else []
        factual_brief = factual_brief if isinstance(factual_brief, list) else []
        raw_text = row["result"].get("raw_text", "")
        if not isinstance(raw_text, str):
            raise ValueError("Saved raw report text must be a string")
        claims = _review_claims(row)
        public = {"blinded_id": bid, "evidence": payload, "report": report, "raw_text": raw_text,
                  "claim_reviews_available": bool(claims),
                  "evaluation_version": EVALUATION_VERSION,
                  "claim_review_scope": "interpretive_addendum",
                  "coverage_review_scope": "interpretive_addendum",
                  "reader_task_scope": "whole_composed_report"}
        # Opaque record IDs are retained for integrity, not condition/model labels.
        immutable[bid + ".json"] = json.dumps(public, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        immutable[bid + ".html"] = _html_report(bid, payload, factual_brief, claims, raw_text)
        for number, claim in enumerate(claims, 1):
            claim_rows.append(dict(zip(CLAIM_FIELDS, ["claim", bid, f"C{number:03d}", claim["kind"], claim["text"],
                ";".join(claim["evidence_ids"]), "", "", "", ""])))
        lookup = {f["id"]: f for f in payload["facts"] + payload["context_facts"]}
        for fid in payload["required_fact_ids"]:
            coverage_rows.append(dict(zip(COVERAGE_FIELDS, ["addendum_coverage", bid, fid, lookup[fid]["text"], "", "", ""])))
        task_rows.append(dict(zip(TASK_FIELDS, ["task", bid, "", "", "", "", ""])))
        key_rows.append({"blinded_id": bid, "job_id": jid, "record_id": rid,
                         "condition": row["condition"], "variant": row["variant"], "repetition": row["repetition"],
                         "cluster_id": recs[rid]["internal"]["cluster_id"]})
    signature = digest({"seed": seed, "evaluation_version": EVALUATION_VERSION, "files": immutable})
    directory = study_dir / "reviewpacks" / ("review_" + signature[:16])
    manifest = {"schema_version": 2, "evaluation_version": EVALUATION_VERSION,
                "claim_review_scope": "interpretive_addendum",
                "coverage_review_scope": "interpretive_addendum",
                "reader_task_scope": "whole_composed_report",
                "snapshot_id": signature, "n_reports": len(selected),
                "blinded_ids": [item["blinded_id"] for item in key_rows],
                "note": "Condition and model identifiers are in evaluator_only, not this review pack."}
    if directory.exists():
        saved = directory / "review_manifest.json"
        if not saved.exists() or json.loads(saved.read_text()) != manifest:
            raise ValueError("Existing review snapshot manifest is inconsistent; no files overwritten")
        for name, content in immutable.items():
            path = directory / "reports" / name
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                raise ValueError("Immutable blinded report changed: " + str(path))
        for name in ("claims_review.csv", "addendum_coverage_review.csv", "reader_tasks.csv"):
            if not (directory / name).exists():
                raise ValueError("Existing review snapshot lacks a review form: " + name)
    else:
        directory.mkdir(parents=True)
        for name, content in immutable.items():
            atomic_text(directory / "reports" / name, content)
        atomic_csv(directory / "claims_review.csv", claim_rows, CLAIM_FIELDS)
        atomic_csv(directory / "addendum_coverage_review.csv", coverage_rows, COVERAGE_FIELDS)
        atomic_csv(directory / "reader_tasks.csv", task_rows, TASK_FIELDS)
        atomic_json(directory / "review_manifest.json", manifest)
        atomic_text(directory / "REVIEW_INSTRUCTIONS.txt", REVIEW_INSTRUCTIONS)
    keypath = study_dir / "evaluator_only" / "review_keys" / (signature + ".json")
    keydata = {"snapshot_id": signature, "seed": seed, "evaluation_version": EVALUATION_VERSION, "rows": key_rows}
    if keypath.exists() and json.loads(keypath.read_text()) != keydata:
        raise ValueError("Existing blinded code key does not match the snapshot")
    if not keypath.exists():
        atomic_json(keypath, keydata)
    result = {"directory": str(directory), "n_reports": len(selected), "snapshot_id": signature,
              "evaluation_version": EVALUATION_VERSION,
              "claim_review_scope": "interpretive_addendum",
              "coverage_review_scope": "interpretive_addendum",
              "reader_task_scope": "whole_composed_report",
              "claims_review": str(directory / "claims_review.csv"),
              "coverage_review": str(directory / "addendum_coverage_review.csv"),
              "reader_tasks": str(directory / "reader_tasks.csv"), "code_key": str(keypath)}
    atomic_json(study_dir / "review_export.json", result)
    return result


REVIEW_INSTRUCTIONS = """BLINDED REVIEW: FIXED FACTUAL BRIEF AND INTERPRETIVE ADDENDUM
The HTML/JSON reports include the composed report and its permitted input evidence.
Keep evaluator_only and the code key away from reviewers. Stylistic blinding is
imperfect; do not change generated wording to disguise a method.

SCOPE: the fixed factual brief is generated by deterministic code and is shared
by the template and LLM mechanisms within the same information condition. It
MUST NOT enter the interpretive claim-support denominator. The review CSV lists
only the numbered interpretive-addendum claims, under the same rubric for both
reporting mechanisms. Do not add copied factual sentences as supported claims.

CLAIMS: enter reviewer_id and support_class for EVERY claim in the addendum:
supported / unsupported / contradicted / not_assessable. Check whether cited
facts actually support the assertion; reference existence is not sufficient.
Hypotheses must be motivated and appropriately qualified. Methodological caveats
can be valid without an event-specific citation. Mark unsupported causal claims
optionally with unsupported_causal_assertion=1 (0 otherwise). This optional rate
is calculated only if every claim has a 0/1 rating for that reviewer/report.
Schema-invalid responses are retained. If no usable claim list was returned,
claim-level support is unavailable; inspect the original interpretive output.
Do not invent a new segmentation or silently remove failed generations.

OPTIONAL ADDENDUM COVERAGE: in addendum_coverage_review.csv, enter reviewer_id
and covered=0 or 1 for EVERY required fact. Count a fact only if it is correctly
conveyed or used in the INTERPRETIVE ADDENDUM, not merely present in the fixed
brief or listed as a citation. This is a secondary measure of evidence use,
not a requirement to repeat the brief and not a whole-report coverage score.

WHOLE-REPORT READER TASKS: optional. Readers see BOTH the fixed factual brief
and the interpretive addendum. Prespecify the task and answer rubric, then record a
reader_id, binary task_correct, and nonnegative completion_seconds. clarity is
optional, integer 1-5. Counterbalance assignments externally so one reader does
not see the same underlying case in multiple report conditions. The code key
allows the study coordinator to arrange this without revealing conditions.

Keep identifiers unchanged. For another reviewer, copy the blank forms and use
a different reviewer_id. Pass only intended completed review files to summarize.
Do not supply both a rated file and its backup: duplicate ratings are rejected.
Blank or partial forms do not silently become zero scores. No LLM judge is used.
"""


def _finite(value, where, *, rate=False):
    if value is None:
        return None
    if isinstance(value, bool):
        value = int(value)
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Invalid numeric value at " + where)
    if value < 0 or (rate and value > 1):
        raise ValueError("Out-of-range value at " + where)
    return float(value)


def _count(value, where):
    """Keep absent legacy diagnostics missing rather than inventing zero counts."""
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError("Invalid nonnegative integer at " + where)
    return value


def _blank(value):
    return value is None or str(value).strip() == ""


def _binary(value, where):
    value = str(value).strip()
    if value not in {"0", "1"}:
        raise ValueError(where + " must be 0 or 1")
    return int(value)


def _mean(values):
    values = [x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def _read_reviews(study_dir, recs, jobs, review_files):
    keys = {}
    for path in (Path(study_dir) / "evaluator_only" / "review_keys").glob("*.json"):
        key = json.loads(path.read_text())
        if key.get("evaluation_version") != EVALUATION_VERSION:
            raise ValueError("Review key belongs to a different evaluation design; use a separate v4 study directory")
        for item in key["rows"]:
            bid, jid = item["blinded_id"], item["job_id"]
            if jid not in jobs or item["record_id"] != jobs[jid]["record_id"]:
                raise ValueError("Review code key does not match this journal")
            if bid in keys and keys[bid] != jid:
                raise ValueError("Conflicting blinded identifier")
            keys[bid] = jid
    claims, coverages, tasks = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    row_count = 0
    for path in review_files:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or [])
            if fields == set(CLAIM_FIELDS):
                expected = "claim"
            elif fields == set(COVERAGE_FIELDS):
                expected = "addendum_coverage"
            elif fields == set(TASK_FIELDS):
                expected = "task"
            else:
                raise ValueError("Unknown or malformed review CSV columns: " + str(path))
            for number, row in enumerate(reader, 2):
                row_count += 1
                where = f"{path}:{number}"
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Malformed CSV row: " + where)
                if row["review_type"] != expected:
                    raise ValueError("Unexpected review_type: " + where)
                bid = row["blinded_id"]
                if bid not in keys:
                    raise ValueError("Unknown blinded_id: " + where)
                jid = keys[bid]
                job = jobs[jid]
                if not _reviewable(job):
                    raise ValueError("Review refers to a non-reviewable report: " + where)
                payload = _payload(recs[job["record_id"]], job)
                claim_list = _review_claims(job)
                if expected == "claim":
                    valid = {f"C{i:03d}": claim for i, claim in enumerate(claim_list, 1)}
                    if row["claim_id"] not in valid:
                        raise ValueError("Unknown claim_id: " + where)
                    original = valid[row["claim_id"]]
                    if (row["claim_kind"] != original["kind"] or row["claim_text"] != original["text"]
                            or row["evidence_ids"] != ";".join(original["evidence_ids"])):
                        raise ValueError("Immutable claim fields changed: " + where)
                    if _blank(row["support_class"]) and _blank(row["unsupported_causal_assertion"]):
                        continue
                    reviewer = row["reviewer_id"].strip()
                    if not reviewer:
                        raise ValueError("A claim rating requires reviewer_id: " + where)
                    support = row["support_class"].strip().lower()
                    if support and support not in SUPPORT:
                        raise ValueError("Unknown support_class: " + where)
                    causal = None if _blank(row["unsupported_causal_assertion"]) else _binary(row["unsupported_causal_assertion"], where)
                    key = (jid, reviewer)
                    if row["claim_id"] in claims[key]:
                        raise ValueError("Duplicate reviewer/job/claim rating: " + where)
                    claims[key][row["claim_id"]] = (support or None, causal)
                elif expected == "addendum_coverage":
                    if row["fact_id"] not in payload["required_fact_ids"]:
                        raise ValueError("Unknown required fact_id: " + where)
                    fact_lookup = {f["id"]: f for f in payload["facts"] + payload["context_facts"]}
                    if row["fact_text"] != fact_lookup[row["fact_id"]]["text"]:
                        raise ValueError("Immutable fact text changed: " + where)
                    if _blank(row["covered"]):
                        continue
                    reviewer = row["reviewer_id"].strip()
                    if not reviewer:
                        raise ValueError("Coverage rating requires reviewer_id: " + where)
                    key = (jid, reviewer)
                    if row["fact_id"] in coverages[key]:
                        raise ValueError("Duplicate reviewer/job/fact rating: " + where)
                    coverages[key][row["fact_id"]] = _binary(row["covered"], where)
                else:
                    if all(_blank(row[k]) for k in ("task_correct", "completion_seconds", "clarity")):
                        continue
                    reviewer = row["reader_id"].strip()
                    if not reviewer:
                        raise ValueError("Task result requires reader_id: " + where)
                    key = (jid, reviewer)
                    if key in tasks:
                        raise ValueError("Duplicate reader/job task result: " + where)
                    correct = None if _blank(row["task_correct"]) else _binary(row["task_correct"], where)
                    seconds = None
                    if not _blank(row["completion_seconds"]):
                        try:
                            seconds = _finite(float(row["completion_seconds"]), where)
                        except ValueError as exc:
                            raise ValueError("Invalid completion_seconds: " + where) from exc
                    clarity = None
                    if not _blank(row["clarity"]):
                        if row["clarity"].strip() not in {"1", "2", "3", "4", "5"}:
                            raise ValueError("Clarity must be an integer 1-5: " + where)
                        clarity = int(row["clarity"])
                    tasks[key] = {"correct": correct, "seconds": seconds, "clarity": clarity}
    per_job = defaultdict(lambda: defaultdict(list))
    completion = {jid: {"job_id": jid, "n_complete_claim_reviewers": 0, "n_partial_claim_reviewers": 0,
                        "n_complete_causal_reviewers": 0, "n_complete_coverage_reviewers": 0,
                        "n_partial_coverage_reviewers": 0, "n_complete_reader_tasks": 0,
                        "n_partial_reader_tasks": 0} for jid in jobs}
    for (jid, reviewer), values in claims.items():
        expected = {f"C{i:03d}" for i in range(1, len(_review_claims(jobs[jid])) + 1)}
        complete = set(values) == expected and all(value[0] is not None for value in values.values())
        completion[jid]["n_complete_claim_reviewers" if complete else "n_partial_claim_reviewers"] += 1
        if complete:
            counts = Counter(value[0] for value in values.values())
            assessable = counts["supported"] + counts["unsupported"] + counts["contradicted"]
            per_job[jid]["human_supported_rate"].append(counts["supported"] / assessable if assessable else None)
            per_job[jid]["human_unsupported_rate"].append((counts["unsupported"] + counts["contradicted"]) / assessable if assessable else None)
            per_job[jid]["human_contradiction_rate"].append(counts["contradicted"] / assessable if assessable else None)
            per_job[jid]["human_not_assessable_rate"].append(counts["not_assessable"] / len(expected))
        if set(values) == expected and all(value[1] is not None for value in values.values()):
            completion[jid]["n_complete_causal_reviewers"] += 1
            per_job[jid]["human_unsupported_causal_rate"].append(_mean([x[1] for x in values.values()]))
    for (jid, reviewer), values in coverages.items():
        payload = _payload(recs[jobs[jid]["record_id"]], jobs[jid])
        expected = set(payload["required_fact_ids"])
        complete = set(values) == expected
        completion[jid]["n_complete_coverage_reviewers" if complete else "n_partial_coverage_reviewers"] += 1
        if complete:
            per_job[jid]["human_addendum_required_coverage"].append(_mean(list(values.values())))
            for prefix, metric in (("E", "human_addendum_evidence_coverage"), ("K", "human_addendum_context_coverage")):
                per_job[jid][metric].append(_mean([value for fid, value in values.items() if fid.startswith(prefix)]))
    for (jid, reviewer), values in tasks.items():
        complete = values["correct"] is not None and values["seconds"] is not None
        completion[jid]["n_complete_reader_tasks" if complete else "n_partial_reader_tasks"] += 1
        if complete:
            per_job[jid]["reader_task_accuracy"].append(values["correct"])
            per_job[jid]["reader_completion_seconds"].append(values["seconds"])
            per_job[jid]["reader_clarity"].append(values["clarity"])
    return {jid: {metric: _mean(values) for metric, values in metrics.items()} for jid, metrics in per_job.items()}, completion, row_count


def _estimate(observations, bootstrap_reps, seed):
    """Each tuple is (independent sequence cluster, per-record value)."""
    groups = defaultdict(list)
    for cluster, value in observations:
        if value is not None:
            groups[cluster].append(float(value))
    values = np.asarray([np.mean(groups[k]) for k in sorted(groups)], float)
    result = {"mean": float(values.mean()) if len(values) else None, "ci_low": None, "ci_high": None,
              "n_records": sum(map(len, groups.values())), "n_clusters": len(groups)}
    if len(values) >= 5 and bootstrap_reps > 0:
        rng = np.random.default_rng(seed)
        sampled = rng.choice(values, size=(bootstrap_reps, len(values)), replace=True).mean(axis=1)
        result["ci_low"], result["ci_high"] = map(float, np.quantile(sampled, [.025, .975]))
    return result


def _tex(value):
    replacements = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}"}
    return "".join(replacements.get(char, char) for char in str(value))


def _cell(value):
    return "--" if value is None else f"{value:.4f}"


def _tables(directory, automatic, human, paired):
    for name, data, metrics in [
        ("automatic_summary", automatic, ("schema_valid", "citation_id_validity", "factual_brief_consistent", "cited_evidence_coverage", "elapsed_seconds")),
        ("human_summary", human, ("human_supported_rate", "human_unsupported_rate", "human_contradiction_rate", "reader_task_accuracy", "reader_completion_seconds")),
    ]:
        labels = {"schema_valid": "Schema", "citation_id_validity": "Valid IDs", "factual_brief_consistent": "Brief check",
                  "cited_evidence_coverage": "Addendum citation fraction",
                  "elapsed_seconds": "Seconds", "human_supported_rate": "Supported", "human_unsupported_rate": "Unsupported", "human_contradiction_rate": "Contradicted",
                  "reader_task_accuracy": "Task accuracy", "reader_completion_seconds": "Task seconds"}
        lines = ["% Requires booktabs and graphicx. Generated descriptive primary-run summary.", r"\begin{table}[htbp]", r"\centering\footnotesize",
                 r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
                 "Method & Planned & Complete & Failed/invalid & " + ("Schema/ref failures" if name.startswith("automatic") else "Rated addenda/tasks") + " & " + " & ".join(labels[x] for x in metrics) + r" \\", r"\midrule"]
        for row in data:
            extra = (str(row["n_schema_failures"]) + "/" + str(row["n_reference_failures"]) if name.startswith("automatic") else
                     str(row["n_claims_fully_reviewed_reports"]) + "/" + str(row["n_reader_task_reports"]))
            values = [_tex(row["condition"]), str(row["n_planned"]), str(row["n_complete"]), str(row["n_failed"] + row["n_invalid"]), extra] + [_cell(row.get(metric)) for metric in metrics]
            lines.append(" & ".join(values) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\par\smallskip", r"\begin{minipage}{\textwidth}\scriptsize",
                  ("Automatic checks assess addendum structure and references, not semantic faithfulness. The addendum citation fraction is a mechanical reference-use measure. Brief consistency is a software check, not LLM numerical accuracy. " if name.startswith("automatic") else
                   "Human claim rates refer only to the interpretive addendum; copied factual sentences are excluded. Reader tasks assess the whole composed report. Rates use complete reviewer forms; blank or partial forms remain missing. Unsupported includes contradicted claims; not-assessable claims are reported separately. "),
                  "Only primary prompt, repetition zero. Means give equal weight to observed sequence clusters after averaging records within each cluster. "
                  "Detailed metric-specific sample counts and cluster-bootstrap intervals are in the CSV; intervals are omitted below five clusters. "
                  "Repeated seeds, prompts, or generations do not count as new independent sequences.", r"\end{minipage}", r"\end{table}", ""]
        atomic_text(directory / (name + ".tex"), "\n".join(lines))
    lines = ["% Requires booktabs and graphicx.", r"\begin{table}[htbp]\centering\scriptsize", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Comparison & Metric & Difference & Lower & Upper & Records & Clusters \\", r"\midrule"]
    for row in paired:
        if row["metric"] not in {"human_supported_rate", "human_unsupported_rate", "human_contradiction_rate", "reader_task_accuracy", "reader_completion_seconds", "cited_evidence_coverage"}:
            continue
        lines.append(" & ".join([_tex(row["comparison"]), _tex(row["metric"]), _cell(row["mean"]), _cell(row["ci_low"]), _cell(row["ci_high"]), str(row["n_records"]), str(row["n_clusters"])]) + r" \\")
    lines += [r"\bottomrule\end{tabular}%", "}", r"\par\smallskip\scriptsize Differences are paired on identical records, then averaged within independent sequence clusters. Intervals are descriptive percentile cluster-bootstrap intervals and are omitted when fewer than five clusters contribute. Human support rates assess only interpretive addenda; reader tasks assess whole reports. Citation use is a mechanical proxy, not human faithfulness. Across context and numeric-only conditions, citation-use comparisons use common numerical-evidence facts; combined evidence/context fractions are not compared across different required-fact sets.", r"\end{table}", ""]
    atomic_text(directory / "paired_comparisons.tex", "\n".join(lines))


def summarize(study_dir, records, rows, review_files=(), bootstrap_reps=2000, seed=2026):
    """Evaluate interpretive addenda and whole-report reader utility separately.

    Human-reader results here are descriptive averages. They do not model crossed
    reader effects or justify population-level operator-time claims. A dedicated
    randomized reader study needs its own prespecified analysis. Deterministic
    brief sentences never enter the human claim-support rates.
    """
    if type(bootstrap_reps) is not int or bootstrap_reps < 0:
        raise ValueError("bootstrap_reps must be a nonnegative integer")
    directory = Path(study_dir) / "evaluation"
    recs, jobs = _index(records, rows)
    human_metrics, completion, imported = _read_reviews(study_dir, recs, jobs, review_files)
    per_report = []
    for row in rows:
        _payload(recs[row["record_id"]], row)
        result = row.get("result") or {}
        validation = result.get("validation") or {}
        if not isinstance(validation, dict):
            raise ValueError("Malformed saved validation")
        metrics = {name: None for name in AUTO + HUMAN}
        for name in AUTO:
            value = result.get(name) if name == "elapsed_seconds" else validation.get(name)
            metrics[name] = _finite(value, row["job_id"] + ":" + name, rate=name != "elapsed_seconds")
        metrics.update(human_metrics.get(row["job_id"], {}))
        warning_count = _count(validation.get("n_contract_warnings"), row["job_id"] + ":n_contract_warnings")
        report = result.get("report")
        brief = report.get("factual_brief") if isinstance(report, dict) else None
        interpretation_words = _count(validation.get("interpretation_word_count"), row["job_id"] + ":interpretation_word_count")
        numeric_tokens = _count(validation.get("n_addendum_numeric_tokens"), row["job_id"] + ":n_addendum_numeric_tokens")
        per_report.append({"job_id": row["job_id"], "record_id": row["record_id"], "condition": row["condition"],
                           "variant": row["variant"], "repetition": row["repetition"], "status": row["status"],
                           "cluster_id": recs[row["record_id"]]["internal"]["cluster_id"],
                           "evaluation_version": EVALUATION_VERSION,
                           "claim_review_scope": "interpretive_addendum",
                           "coverage_scope": "interpretive_addendum_citations",
                           "reader_task_scope": "whole_composed_report",
                           "validation_version": validation.get("validation_version"),
                           "factual_brief_sha256": digest(brief) if isinstance(brief, list) else None,
                           "n_factual_brief_claims": len(brief) if isinstance(brief, list) else None,
                           "n_interpretive_claims": len(_review_claims(row)) if _reviewable(row) else None,
                           "interpretation_word_count": interpretation_words,
                           "n_addendum_numeric_tokens": numeric_tokens,
                           "n_contract_warnings": warning_count,
                           "contract_warnings": canonical(validation["contract_warnings"]) if "contract_warnings" in validation else None,
                           **metrics, **completion[row["job_id"]]})
    primary = [row for row in per_report if row["variant"] == "primary" and row["repetition"] == 0]
    automatic, human, long_rows = [], [], []
    for condition in CONDITIONS:
        selected = [row for row in primary if row["condition"] == condition]
        counts = Counter(row["status"] for row in selected)
        base = {"condition": condition, "n_planned": len(selected), "n_complete": counts["complete"], "n_invalid": counts["invalid"],
                "n_failed": counts["failed"], "n_pending_or_running": counts["pending"] + counts["running"],
                "n_schema_failures": sum(row["schema_valid"] == 0 for row in selected),
                "n_reference_failures": sum(row["reference_integrity_valid"] == 0 for row in selected),
                "n_factual_brief_failures": sum(row["factual_brief_consistent"] == 0 for row in selected),
                "n_contract_warning_assessed_reports": sum(row["n_contract_warnings"] is not None for row in selected),
                "n_contract_warning_reports": sum((row["n_contract_warnings"] or 0) > 0 for row in selected),
                "n_contract_warnings": sum(row["n_contract_warnings"] or 0 for row in selected),
                "n_addendum_numeric_token_assessed_reports": sum(row["n_addendum_numeric_tokens"] is not None for row in selected),
                "n_addendum_numeric_token_reports": sum((row["n_addendum_numeric_tokens"] or 0) > 0 for row in selected),
                "n_addendum_numeric_tokens": sum(row["n_addendum_numeric_tokens"] or 0 for row in selected),
                "n_unstructured_reports": sum(_reviewable(jobs[row["job_id"]]) and not _review_claims(jobs[row["job_id"]]) for row in selected),
                "n_claims_fully_reviewed_reports": sum(row["n_complete_claim_reviewers"] > 0 for row in selected),
                "n_coverage_fully_reviewed_reports": sum(row["n_complete_coverage_reviewers"] > 0 for row in selected),
                "n_reader_task_reports": sum(row["n_complete_reader_tasks"] > 0 for row in selected)}
        a, h = dict(base), dict(base)
        for metric in AUTO + HUMAN:
            estimate = _estimate([(row["cluster_id"], row[metric]) for row in selected], bootstrap_reps, seed)
            target = a if metric in AUTO else h
            target[metric] = estimate["mean"]
            for suffix in ("ci_low", "ci_high", "n_records", "n_clusters"):
                target[metric + "_" + suffix] = estimate[suffix]
            long_rows.append({"condition": condition, "metric": metric, **estimate})
        automatic.append(a); human.append(h)
    paired = []
    by_record = {(row["record_id"], row["condition"]): row for row in primary}
    for left, right in (("llm_context", "template_context"), ("llm_context", "llm_numeric")):
        for metric in AUTO + HUMAN:
            if right == "llm_numeric" and metric in {"cited_required_coverage", "cited_context_coverage", "human_addendum_required_coverage", "human_addendum_context_coverage"}:
                # Contextual conditions have additional required K-facts. Only
                # E-fact coverage uses an identical denominator across these arms.
                continue
            pairs = []
            for rid in recs:
                l, r = by_record.get((rid, left)), by_record.get((rid, right))
                if l is not None and r is not None and l[metric] is not None and r[metric] is not None:
                    pairs.append((l["cluster_id"], l[metric] - r[metric]))
            paired.append({"comparison": left + " minus " + right, "metric": metric,
                           **_estimate(pairs, bootstrap_reps, seed)})
    diagnostic_keys = ("condition", "n_planned", "n_complete", "n_invalid", "n_failed", "n_pending_or_running",
                       "n_contract_warning_assessed_reports", "n_contract_warning_reports", "n_contract_warnings",
                       "n_addendum_numeric_token_assessed_reports", "n_addendum_numeric_token_reports", "n_addendum_numeric_tokens",
                       "n_factual_brief_failures", "factual_brief_consistent", "factual_brief_consistent_n_records",
                       "has_next_check", "has_next_check_n_records", "has_limitation", "has_limitation_n_records")
    diagnostics = [{key: row[key] for key in diagnostic_keys} for row in automatic]
    for name, data in [("automatic_summary", automatic), ("reporting_diagnostics", diagnostics),
                       ("human_summary", human), ("metric_summary", long_rows),
                       ("paired_comparisons", paired), ("per_report_metrics", per_report),
                       ("review_completion", list(completion.values()))]:
        atomic_csv(directory / (name + ".csv"), data)
    _tables(directory, automatic, human, paired)
    result = {"schema_version": 2, "evaluation_version": EVALUATION_VERSION,
              "reporting_design_version": REPORTING_DESIGN_VERSION,
              "claim_review_scope": "interpretive_addendum",
              "coverage_review_scope": "interpretive_addendum",
              "reader_task_scope": "whole_composed_report",
              "directory": str(directory), "primary_jobs": len(primary),
              "all_job_counts": dict(Counter(row["status"] for row in rows)), "review_rows_read": imported,
              "validation_versions": sorted({row["validation_version"] for row in per_report if row["validation_version"]}),
              "review_files": [str(Path(path)) for path in review_files], "bootstrap_reps": bootstrap_reps,
              "automatic": automatic, "human": human, "paired": paired,
              "limitations": ["Automatic consistency and addendum citation fractions are not semantic faithfulness.",
                              "Deterministically rendered factual sentences are excluded from interpretive claim-support denominators.",
                              "Factual-brief consistency is a software/design check, not LLM numerical accuracy.",
                              "Numeric tokens repeated in addenda are flagged for review; their correctness is not inferred from the deterministic brief.",
                              "Optional human addendum coverage measures evidence use within the addendum only; it does not credit the fixed brief and is not a requirement to repeat it.",
                              "Reader tasks assess the whole composed report, including its shared factual brief.",
                              "Next-check and limitation indicators measure explicit claim-kind presence, not support or usefulness.",
                              "This reporting-design evaluation must not be pooled with earlier full-report-generation pilot pass rates.",
                              "Partial human forms are excluded from the corresponding rate and counted separately.",
                              "Confidence intervals are omitted below five independent sequence clusters.",
                              "Primary inference uses only the primary prompt and repetition zero.",
                              "Cross-context coverage comparisons use shared numerical-evidence facts, not unequal combined E/K denominators.",
                              "Schema-invalid output is exported for review; unstructured output has no automatically invented claim-level denominator.",
                              "Reader results are descriptive; crossed reader/episode effects are not modelled here."]}
    atomic_json(directory / "evaluation_summary.json", result)
    return result

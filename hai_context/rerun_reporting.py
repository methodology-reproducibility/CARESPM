#!/usr/bin/env python3
"""Run the grounded-addendum reporting experiment from frozen HAI evidence.

This entrypoint never imports or launches the collector, vendored detector,
or TensorFlow. Use a NEW output directory after changing reporting source or
generation settings. Repeating an identical command resumes committed jobs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from carespm_context.context import resolve_context_path

from run_full_study import (
    add_reporting_arguments, execute_commands, frozen_evidence_settings,
    reporting_commands, validate_output_locations, validate_reporting_settings,
)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--pilot-pairs", type=int, default=5,
                       help="At most twice this many newly attempted paired-condition LLM jobs; default 5 pairs.")
    scope.add_argument("--complete", action="store_true",
                       help="Remove only the per-invocation job cap and resume the same frozen study.")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--min-mapped-top", type=int, default=2)
    p.add_argument("--history-windows", type=int, default=120)
    p.add_argument("--max-words", type=int, default=500)
    add_reporting_arguments(p, local_defaults=True, include_max_new=False)
    a = p.parse_args(argv)
    # One primary prompt/repetition makes each fresh two-job block a matched
    # numerical/contextual pair under the journal's record-first ordering.
    a.variants = ["primary"]
    a.repetitions = 1
    if a.pilot_pairs < 1:
        p.error("pilot-pairs must be positive.")
    validate_reporting_settings(a, p)
    evidence, study = a.evidence_dir.resolve(), a.out_dir.resolve()
    validate_output_locations(evidence, study, p)
    try:
        frozen = frozen_evidence_settings(evidence)
        a.context = resolve_context_path(frozen["release"], a.context)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.error(f"Cannot reuse frozen evidence: {exc}")
    print("Reporting only; committed evidence settings: " + json.dumps(frozen, sort_keys=True), flush=True)
    print("Reporting design: identical deterministic factual briefs within each context condition, "
          "plus template or LLM interpretive addenda. Claim review covers addenda only; "
          "automatic completion does not establish semantic correctness.", flush=True)
    cap = None if a.complete else 2 * a.pilot_pairs
    if not a.templates_only and cap is not None:
        print(f"Pilot limit: {cap} new LLM jobs, normally {a.pilot_pairs} matched pairs. "
              "Interrupted or failed jobs can leave incomplete pairs; inspect the checkpoint. "
              "Use --complete with otherwise identical settings to finish the study.", flush=True)
    commands = reporting_commands(a, evidence, study, max_new_reports=cap,
                                  attempted_showcase=not a.templates_only)
    status = execute_commands(commands, study)
    if status not in (0, 130):
        print("Reporting has invalid or failed outputs; audit exports were attempted. "
              "A service interruption can leave a pair incomplete. Keep the checkpoint and "
              "resume with identical settings; --retry-failed retries runtime failures only.", file=sys.stderr)
    return status


if __name__ == "__main__":
    raise SystemExit(main())

"""Load a release-specific, curated process context, without event truth.

The bundled context is a small, manually checked derivative of official HAI
documentation. This loader deliberately accepts a closed schema: attack labels,
targets, scenario descriptions, or arbitrary extra fields cannot be supplied as
hidden prompt context. A schema check cannot prove prose is free of leakage;
review custom context against the checklist in context/SOURCE_NOTES.md.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Iterable


SUPPORTED_RELEASES = ("20.07", "21.03", "22.04", "23.05")


class ContextError(ValueError):
    """Invalid, incompatible, or potentially label-bearing context."""


_ROOT_KEYS = {"schema_version", "release", "sources", "variables", "facts"}
_SOURCE_KEYS = {"id", "url", "locator", "sha256", "revision"}
_VARIABLE_KEYS = {"description", "role", "unit", "subsystem", "graph_node", "source_ids"}
_FACT_KEYS = {"id", "text", "tags", "source_ids", "kind"}
_ROLES = {"measurement", "setpoint", "command", "feedback", "control_output", "status"}
_KINDS = {"role", "relation", "limitation"}
_SCENARIO_TOKEN = re.compile(r"\b(?:AP|AE)\d{2}\b|\bA\d{3}\b")


def _object(value: Any, allowed: set[str], where: str, required: set[str] | None = None) -> dict:
    if not isinstance(value, dict):
        raise ContextError(f"{where} must be an object")
    extra = set(value) - allowed
    absent = (allowed if required is None else required) - set(value)
    if extra or absent:
        raise ContextError(f"{where}: unknown fields={sorted(extra)}, missing fields={sorted(absent)}")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContextError(f"{where} must be nonempty text")
    return value


def _strings(value: Any, where: str, *, empty_ok: bool = False) -> list[str]:
    if not isinstance(value, list) or (not value and not empty_ok):
        raise ContextError(f"{where} must be a {'possibly empty ' if empty_ok else 'nonempty '}list")
    result = [_text(x, where) for x in value]
    if len(set(result)) != len(result):
        raise ContextError(f"{where} has duplicate entries")
    return result


def validate_context(context: dict, release: str) -> dict:
    """Validate and copy context. Release matching is exact, with no fallback.

    All provenance is retained. Extra schema fields fail closed so that a file
    with event labels cannot accidentally become an input to the reporter.
    """
    _object(context, _ROOT_KEYS, "context")
    if type(context["schema_version"]) is not int or context["schema_version"] != 1:
        raise ContextError("Only context schema_version=1 is supported")
    if context["release"] != str(release):
        raise ContextError(f"Context release {context['release']!r} does not match {release!r}")
    if not isinstance(context["sources"], list) or not context["sources"]:
        raise ContextError("context.sources must be a nonempty list")
    source_ids: set[str] = set()
    for source in context["sources"]:
        _object(source, _SOURCE_KEYS, "source", {"id", "url", "locator", "sha256"})
        sid = _text(source["id"], "source.id")
        if sid in source_ids:
            raise ContextError(f"Duplicate source id {sid}")
        source_ids.add(sid)
        if not _text(source["url"], "source.url").startswith("https://"):
            raise ContextError("Source URL must use https://")
        _text(source["locator"], "source.locator")
        if not re.fullmatch(r"[0-9a-f]{64}", source["sha256"]):
            raise ContextError("Source sha256 must contain 64 lowercase hexadecimal characters")
        if "revision" in source:
            _text(source["revision"], "source.revision")
    variables = context["variables"]
    if not isinstance(variables, dict) or not variables:
        raise ContextError("context.variables must be a nonempty object")
    for tag, variable in variables.items():
        _text(tag, "variable tag")
        if not re.fullmatch(r"P1_[A-Za-z0-9_]+", tag):
            raise ContextError(f"This boiler-context schema only accepts P1_ tags: {tag}")
        _object(variable, _VARIABLE_KEYS, f"variable {tag}")
        _text(variable["description"], f"{tag}.description")
        if _SCENARIO_TOKEN.search(variable["description"]):
            raise ContextError(f"Scenario identifier in variable description: {tag}")
        if variable["role"] not in _ROLES:
            raise ContextError(f"Unrecognized variable role: {tag}")
        if variable["subsystem"] != "boiler":
            raise ContextError("The supplied graph context is scoped to the boiler subsystem")
        for field in ("unit", "graph_node"):
            if variable[field] is not None:
                _text(variable[field], f"{tag}.{field}")
        ids = _strings(variable["source_ids"], f"{tag}.source_ids")
        if not set(ids) <= source_ids:
            raise ContextError(f"Unknown source id for {tag}")
    if not isinstance(context["facts"], list):
        raise ContextError("context.facts must be a list")
    fact_ids: set[str] = set()
    for fact in context["facts"]:
        _object(fact, _FACT_KEYS, "fact")
        fid = _text(fact["id"], "fact.id")
        if not re.fullmatch(r"K[A-Za-z0-9_.-]+", fid) or fid in fact_ids:
            raise ContextError(f"Invalid or duplicate context fact id: {fid}")
        fact_ids.add(fid)
        text = _text(fact["text"], f"{fid}.text")
        if _SCENARIO_TOKEN.search(text):
            raise ContextError(f"Potential event-scenario identifier in {fid}")
        if fact["kind"] not in _KINDS:
            raise ContextError(f"Unrecognized context fact kind: {fid}")
        tags = _strings(fact["tags"], f"{fid}.tags", empty_ok=fact["kind"] == "limitation")
        if not set(tags) <= set(variables):
            raise ContextError(f"Unmapped context tags in {fid}")
        if fact["kind"] == "relation" and len(tags) < 2:
            raise ContextError(f"A relation must name at least two mapped variables: {fid}")
        ids = _strings(fact["source_ids"], f"{fid}.source_ids")
        if not set(ids) <= source_ids:
            raise ContextError(f"Unknown source id in {fid}")
    return copy.deepcopy(context)


def load_context(path: str | Path, release: str) -> dict:
    """Read a curated JSON context; no network calls or model inference."""
    with Path(path).open("r", encoding="utf-8") as stream:
        return validate_context(json.load(stream), release)


def resolve_context_path(release: str, path: str | Path | None = None) -> Path:
    """Resolve and validate context for exactly one supported HAI release.

    A missing release-specific file never falls back to another release. An
    explicit override must satisfy the same schema and exact-release checks.
    """
    if release not in SUPPORTED_RELEASES:
        raise ContextError(f"Unsupported HAI evidence release: {release!r}")
    candidate = (Path(path) if path is not None else
                 Path(__file__).resolve().parents[1] / "context" /
                 f"context_hai_{release.replace('.', '_')}_boiler.json")
    candidate = candidate.expanduser().resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"No verified context file for HAI {release}: {candidate}")
    load_context(candidate, release)
    return candidate


def select_context(context: dict, tags: Iterable[str]) -> list[dict]:
    """Return facts fully supported by the requested observed tag vocabulary.

    A relation is included only when *all* of its tags are requested. Unmapped
    variables receive no invented role or graph correspondence. Global scope
    limitations remain in every nonempty selection; they assert no event state.
    Results are fresh copies so renderers cannot alter the shared context.
    """
    selected = set(tags)
    if not selected:
        return []
    return [copy.deepcopy(fact) for fact in context["facts"]
            if set(fact["tags"]) <= selected]


def context_coverage(context: dict, tags: Iterable[str]) -> dict:
    """Explicitly report which measured tags have or lack a verified mapping."""
    tags = list(dict.fromkeys(str(tag) for tag in tags))
    known = set(context["variables"])
    return {"mapped": [tag for tag in tags if tag in known],
            "unmapped": [tag for tag in tags if tag not in known]}

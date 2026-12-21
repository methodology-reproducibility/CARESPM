"""Export self-contained case illustrations; no browser or network required."""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

from .common import atomic_text
from .evaluation import _verify_shared_briefs


def _claim_items(claims):
    """Render saved text without revising it; untrusted fields are escaped."""
    if not isinstance(claims, list):
        return ""
    content = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        identifiers = claim.get("evidence_ids")
        identifiers = identifiers if isinstance(identifiers, list) else []
        content.append("<li><strong>" + html.escape(str(claim.get("kind", ""))) + ":</strong> "
                       + html.escape(str(claim.get("text", ""))) + " <small>["
                       + html.escape(", ".join(map(str, identifiers))) + "]</small></li>")
    return "".join(content)


def _plot(record):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "<p>Install matplotlib to include the numerical evidence figure.</p>"
    plot = record["internal"].get("plot", {})
    if not plot:
        return ""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})
    x = plot["origins"]
    axes[0].plot(x, plot["scores"], color="#174e83", lw=1.7, label="Monitoring score")
    thresholds = [float("nan") if value is None else value for value in plot["thresholds"]]
    axes[0].plot(x, thresholds, "--", color="#b65b28", lw=1.3, label="Stored limit")
    axes[0].scatter(x[-1:], plot["scores"][-1:], c="#a83232", s=28, zorder=4)
    axes[0].set(xlabel="Forecast origin (sampled row)", ylabel="Statistic", title="Evidence at selected report")
    axes[0].legend(frameon=False, fontsize=8)
    items = list(reversed(plot["top_variables"]))
    axes[1].barh([item["alias"] for item in items], [item["weight"] for item in items], color="#407faa")
    axes[1].set(xlabel="Relative attribution weight", title="Frozen variable ranking")
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="x", color="#e5e8ec", lw=.5)
        ax.set_axisbelow(True)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    image = base64.b64encode(buffer.getvalue()).decode("ascii")
    return '<img alt="Frozen numerical evidence" style="width:100%;height:auto" src="data:image/png;base64,' + image + '">'


def export_cases(study_dir, records, rows, *, limit=6):
    """Select examples by frozen record order, never by report quality."""
    _verify_shared_briefs(rows)
    destination = Path(study_dir) / "case_illustrations"
    destination.mkdir(exist_ok=True)
    grouped = {}
    for row in rows:
        if row["variant"] == "primary" and row["repetition"] == 0:
            grouped.setdefault(row["record_id"], []).append(row)
    links = []
    for record in records[:limit]:
        rid = record["record_id"]
        cards = []
        for row in sorted(grouped.get(rid, []), key=lambda item: item["condition"]):
            result = row.get("result") or {}
            report = result.get("report") or {}
            brief = report.get("factual_brief", []) if isinstance(report, dict) else []
            interpretation = report.get("interpretation") if isinstance(report, dict) else None
            claims = interpretation.get("claims") if isinstance(interpretation, dict) else None
            content = _claim_items(claims)
            if not content:
                content = "<li>Interpretive addendum unavailable. Status: " + html.escape(row["status"]) + "</li>"
            raw = result.get("raw_text")
            original = ("<details><summary>Original interpretive output</summary><pre>"
                        + html.escape(raw) + "</pre></details>") if isinstance(raw, str) and raw else ""
            cards.append("<section><h2>" + html.escape(row["condition"]) + "</h2><p>Status: "
                         + html.escape(row["status"]) + "</p><h3>Fixed factual brief</h3><ul>"
                         + (_claim_items(brief) or "<li>Fixed brief unavailable.</li>")
                         + "</ul><h3>Interpretive addendum</h3><ul>" + content + "</ul>"
                         + original + "</section>")
        facts = "".join("<tr><td>" + html.escape(f["id"]) + "</td><td>" + html.escape(f["text"])
                        + "</td></tr>" for f in record["facts"] + record.get("context_facts", []))
        sources = "".join("<li>" + html.escape(s["id"]) + ": " + html.escape(s["locator"])
                          + ' <a href="' + html.escape(s["url"], quote=True) + '">source</a></li>'
                          for s in record["internal"].get("context_sources", []))
        page = """<!doctype html><html lang="en"><meta charset="utf-8"><title>CARESPM report comparison</title>
<style>body{font:16px/1.5 system-ui,sans-serif;margin:2rem auto;max-width:1120px;padding:0 1rem;color:#1b2937}
h1{font-size:1.6rem}.notice{background:#f1f5f9;padding:1rem;border-left:4px solid #355f8a}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:1rem}section{border:1px solid #ced6df;padding:1rem}
h2{font-size:1.1rem}h3{font-size:1rem}li{margin:.6rem 0}small{color:#586674}td{border-bottom:1px solid #ddd;padding:.5rem;vertical-align:top}table{border-collapse:collapse;width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>
<h1>CARESPM: frozen evidence and contextual reporting</h1>"""
        page += "<p>Record: " + html.escape(rid) + "</p><p class='notice'>Retrospective case illustration. "
        page += "The detector and attribution are frozen. Selection uses the fixed record order, not explanation quality. "
        page += "The fixed factual brief is identical between template and LLM reports within each information condition. "
        page += "Human claim-support rates assess only interpretive addenda; whole-report reader tasks use both sections. "
        page += "A complete status means the output contract passed, not that the interpretation is correct. "
        page += "Automatic consistency checks do not establish semantic faithfulness or an initiating cause.</p>"
        if record["internal"].get("data_origin") == "synthetic_software_test":
            page += "<p class='notice'><strong>SYNTHETIC SOFTWARE DEMO — NOT HAI EXPERIMENTAL RESULTS.</strong></p>"
        page += _plot(record) + '<div class="cards">' + "".join(cards) + "</div>"
        page += "<h2>Exact supplied evidence and context</h2><table>" + facts + "</table><h2>Context sources</h2><ul>" + sources + "</ul></html>"
        path = destination / (rid + ".html")
        atomic_text(path, page)
        links.append('<li><a href="' + path.name + '">' + html.escape(rid) + "</a></li>")
    atomic_text(destination / "index.html", '<!doctype html><meta charset="utf-8"><h1>Prespecified case illustrations</h1><ul>' + "".join(links) + "</ul>")
    return {"case_count": len(links), "index": str(destination / "index.html")}

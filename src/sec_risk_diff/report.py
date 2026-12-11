"""Readable year-over-year report from a stored analysis run.

Layout, most important first: findings that could not be verified (they need a
human), then verified findings grouped by significance (high, medium, low),
then a count of what did not change. Every verified quote carries the exact
character span in the filing's canonical text.

Honesty note printed in every report: the quotes are checked by code, the
summaries and significance ratings are the model's opinion and are not.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field

import psycopg

from .align import UNCHANGED_MIN_RATIO

UNCHANGED_PCT = f"{UNCHANGED_MIN_RATIO:.1%}".replace(".0%", "%")  # "98.5%"

LABEL_ORDER = {"new": 0, "removed": 1, "modified": 2}
SIGNIFICANCE_ORDER = ["high", "medium", "low", None]
SIGNIFICANCE_TITLE = {"high": "High significance", "medium": "Medium significance", "low": "Low significance", None: "Unrated"}
NOTE = (
    "Quotes are verified by code: each appears word for word inside the cited risk, "
    "at the character span shown. Summaries and significance ratings are written by the "
    "model and are not verified."
)


@dataclass
class EvidenceRow:
    side: str
    quote: str
    verified: bool
    start: int | None
    end: int | None
    reason: str


@dataclass
class FindingRow:
    label: str
    heading: str
    category: str | None
    status: str
    significance: str | None
    summary: str
    error: str
    evidence: list[EvidenceRow] = field(default_factory=list)
    changes: list[dict] = field(default_factory=list)


@dataclass
class ReportData:
    company: str
    old_period: str
    new_period: str
    old_accession: str
    new_accession: str
    model: str
    counts: dict[str, int]
    findings: list[FindingRow]


def load_report(conn: psycopg.Connection, run_id: int) -> ReportData:
    run = conn.execute(
        "SELECT r.model, r.old_accession, r.new_accession, co.name, co.ticker, co.cik,"
        " fo.report_date::text, fn.report_date::text"
        " FROM analysis_runs r JOIN filings fo ON fo.accession = r.old_accession"
        " JOIN filings fn ON fn.accession = r.new_accession JOIN companies co ON co.cik = fn.cik"
        " WHERE r.id = %s", (run_id,),
    ).fetchone()
    if run is None:
        raise LookupError(f"no analysis run {run_id}")
    model, old_acc, new_acc, name, ticker, cik, old_period, new_period = run
    company = name or cik
    if ticker:
        company += f" ({ticker})"
    counts = {"unchanged": 0, "modified": 0, "new": 0, "removed": 0}
    counts.update(dict(conn.execute("SELECT label, count(*) FROM alignments WHERE run_id = %s GROUP BY label", (run_id,))))

    rows = conn.execute(
        "SELECT f.id, a.label, COALESCE(rn.heading, ro.heading), COALESCE(rn.category, ro.category),"
        " f.status, f.significance, f.summary, f.error, f.changes"
        " FROM findings f JOIN alignments a ON a.id = f.alignment_id"
        " LEFT JOIN risks rn ON rn.id = a.new_risk_id LEFT JOIN risks ro ON ro.id = a.old_risk_id"
        " WHERE a.run_id = %s ORDER BY f.id", (run_id,),
    ).fetchall()
    findings = []
    for fid, label, heading, category, status, significance, summary, error, changes in rows:
        ev = [EvidenceRow(*e) for e in conn.execute(
            "SELECT side, quote, verified, start_offset, end_offset, reason FROM evidence WHERE finding_id = %s ORDER BY id", (fid,))]
        findings.append(FindingRow(label, heading, category, status, significance, summary, error, ev, changes or []))
    return ReportData(company, old_period or "?", new_period or "?", old_acc, new_acc, model, counts, findings)


def sections(data: ReportData) -> list[tuple[str, list[FindingRow]]]:
    """(title, findings) groups in reading order; empty groups are omitted."""
    def order(f: FindingRow):
        return (LABEL_ORDER.get(f.label, 9), f.heading)

    out: list[tuple[str, list[FindingRow]]] = []
    review = sorted((f for f in data.findings if f.status != "verified"), key=order)
    if review:
        out.append(("Needs review: not fully verified", review))
    for sig in SIGNIFICANCE_ORDER:
        group = sorted((f for f in data.findings if f.status == "verified" and f.significance == sig), key=order)
        if group:
            out.append((SIGNIFICANCE_TITLE[sig], group))
    return out


def _span(e: EvidenceRow, data: ReportData) -> str:
    acc = data.old_accession if e.side == "old" else data.new_accession
    return f"{acc} characters {e.start}-{e.end}"


def render_markdown(data: ReportData) -> str:
    c = data.counts
    lines = [
        f"# {data.company}: risk factor changes, period ending {data.old_period} to {data.new_period}",
        "",
        f"{c['modified']} modified, {c['new']} new, {c['removed']} removed, {c['unchanged']} unchanged. "
        f"Analysed with `{data.model}`.",
        "",
        f"> {NOTE}",
        "",
    ]
    for title, group in sections(data):
        lines += [f"## {title} ({len(group)})", ""]
        for f in group:
            tag = f"{f.label.upper()}" + (f", {f.significance}" if f.significance else "") + (f", {f.status}" if f.status != "verified" else "")
            lines += [f"### {f.heading}", f"*{tag}* · {f.category or 'no category'}", ""]
            if f.error:
                lines += [f"**Analysis failed:** {f.error}", ""]
            if f.summary:
                lines += [f.summary, ""]
            for ch in f.changes:
                lines.append(f"- **{ch['type']}**, " + ("confirmed" if ch["status"] == "verified" else f"NOT CONFIRMED ({ch['reason']})") + f": {ch['description']}")
            if f.changes:
                lines.append("")
            for e in f.evidence:
                if e.verified:
                    lines += [f"> {e.quote}", f"> — {e.side} filing, verified, {_span(e, data)}", ""]
                else:
                    lines += [f"> ~~{e.quote}~~", f"> — {e.side}: NOT VERIFIED ({e.reason})", ""]
    lines += [f"## Unchanged ({c['unchanged']})", "", f"{c['unchanged']} risks were at least {UNCHANGED_PCT} identical to last year's text, so the rule treated them as unchanged and did not send them to the model. A short deletion can slip under that rule.", ""]
    return "\n".join(lines)


_CSS = """
:root{--bg:#fbfaf8;--fg:#1d1b19;--muted:#6b665f;--rule:#dcd6cd;--card:#fff;--ok:#1d6b3c;--bad:#a3341f;--warn:#8a5a00;--quote:#f1ede6}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#171614;--fg:#ece8e1;--muted:#a39d93;--rule:#3a3733;--card:#1f1d1b;--ok:#6fcf97;--bad:#ff8a73;--warn:#e5b04a;--quote:#2a2825}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,sans-serif}
main{max-width:46rem;margin:0 auto;padding:2rem 1rem 4rem}
h1{font-size:1.5rem;line-height:1.25;text-wrap:balance}h2{margin-top:2.5rem;font-size:1.15rem;border-bottom:1px solid var(--rule);padding-bottom:.3rem}
.note{color:var(--muted);border-left:3px solid var(--rule);padding-left:.8rem}
article{background:var(--card);border:1px solid var(--rule);border-radius:6px;padding:1rem 1.1rem;margin:1rem 0}
article h3{margin:.1rem 0 .3rem;font-size:1rem}.meta{color:var(--muted);font-size:.85rem;text-transform:uppercase;letter-spacing:.04em}
blockquote{margin:.7rem 0;padding:.5rem .8rem;background:var(--quote);border-radius:4px}
.src{display:block;color:var(--muted);font-size:.8rem;margin-top:.3rem;font-variant-numeric:tabular-nums}
.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}del{color:var(--muted)}
"""


def render_html(data: ReportData) -> str:
    esc = html.escape
    c = data.counts
    parts = [
        "<!doctype html><html lang=en><head><meta charset=utf-8>",
        "<meta name=viewport content='width=device-width,initial-scale=1'>",
        f"<title>{esc(data.company)} risk changes</title><style>{_CSS}</style></head><body><main>",
        f"<h1>{esc(data.company)}: risk factor changes, period ending {esc(data.old_period)} to {esc(data.new_period)}</h1>",
        f"<p>{c['modified']} modified, {c['new']} new, {c['removed']} removed, {c['unchanged']} unchanged. "
        f"Analysed with <code>{esc(data.model)}</code>.</p>",
        f"<p class=note>{esc(NOTE)}</p>",
    ]
    for title, group in sections(data):
        parts.append(f"<h2>{esc(title)} ({len(group)})</h2>")
        for f in group:
            meta = f"{f.label}" + (f" · {f.significance}" if f.significance else "") + (f" · {f.status}" if f.status != "verified" else "")
            parts.append(f"<article><div class=meta>{esc(meta)} · {esc(f.category or 'no category')}</div><h3>{esc(f.heading)}</h3>")
            if f.error:
                parts.append(f"<p class=bad><strong>Analysis failed:</strong> {esc(f.error)}</p>")
            if f.summary:
                parts.append(f"<p>{esc(f.summary)}</p>")
            if f.changes:
                parts.append("<ul>" + "".join(
                    f"<li><strong>{esc(ch['type'])}</strong>, "
                    + ("<span class=ok>confirmed</span>" if ch["status"] == "verified" else f"<span class=bad>not confirmed ({esc(ch['reason'])})</span>")
                    + f": {esc(ch['description'])}</li>" for ch in f.changes) + "</ul>")
            for e in f.evidence:
                if e.verified:
                    parts.append(f"<blockquote>{esc(e.quote)}<span class=src><span class=ok>verified</span> · {esc(e.side)} filing · {esc(_span(e, data))}</span></blockquote>")
                else:
                    parts.append(f"<blockquote><del>{esc(e.quote)}</del><span class=src><span class=bad>not verified</span> · {esc(e.side)} · {esc(e.reason)}</span></blockquote>")
            parts.append("</article>")
    parts.append(f"<h2>Unchanged ({c['unchanged']})</h2><p>{c['unchanged']} risks were at least {UNCHANGED_PCT} identical to last year's text, so the rule treated them as unchanged and did not send them to the model. A short deletion can slip under that rule.</p>")
    parts.append("</main></body></html>")
    return "".join(parts)

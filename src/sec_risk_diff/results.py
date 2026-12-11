"""Store an analysis report in Postgres.

``analyze`` writes a JSON report (slow: one model call per changed risk). This
module imports that report into the database: a run row, an alignment row for
every risk of both filings (recomputed, deterministically, from the risks
already loaded), and a finding with its evidence for every analysed risk.

Importing the same report twice is a no-op. Both filings must already be
loaded (``db load``).
"""

from __future__ import annotations

import hashlib
import json

import psycopg

from .align import align
from .analyze import SYSTEM_PROMPT
from .segment import Risk


class ReportImportError(RuntimeError):
    pass


def _risks(conn: psycopg.Connection, accession: str) -> tuple[list[Risk], dict[int, int]]:
    rows = conn.execute(
        "SELECT idx, category, heading, body, start_offset, end_offset, signature, id"
        " FROM risks WHERE accession = %s ORDER BY idx", (accession,),
    ).fetchall()
    if not rows:
        raise ReportImportError(f"no risks loaded for {accession}; run `db load` first")
    return [Risk(*r[:7]) for r in rows], {r[0]: r[7] for r in rows}


def report_hash(report: dict) -> str:
    return hashlib.sha256(json.dumps(report, sort_keys=True).encode("utf-8")).hexdigest()


def save_report(conn: psycopg.Connection, report: dict) -> tuple[int, bool]:
    """Returns (run id, created). created is False when this exact report was already imported."""
    if report.get("complete") is False:
        raise ReportImportError("this report is partial (the analysis did not finish); re-run analyze, or finish it first")
    digest = report_hash(report)
    old_acc, new_acc = report["old"], report["new"]
    existing = conn.execute(
        "SELECT id FROM analysis_runs WHERE old_accession = %s AND new_accession = %s AND params->>'report_sha256' = %s",
        (old_acc, new_acc, digest),
    ).fetchone()
    if existing:
        return existing[0], False

    old_risks, old_ids = _risks(conn, old_acc)
    new_risks, new_ids = _risks(conn, new_acc)
    matches = align(old_risks, new_risks)

    conn.commit()  # end the reads' transaction; everything below commits as one unit
    with conn.transaction():
        run_id = conn.execute(
            "INSERT INTO analysis_runs (old_accession, new_accession, model, prompt_sha256, params)"
            " VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (old_acc, new_acc, report["model"], hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
             json.dumps({"report_sha256": digest, "findings": len(report["findings"])})),
        ).fetchone()[0]
        alignment_id: dict[tuple[int | None, int | None], int] = {}
        for m in matches:
            key = (m.old.index if m.old else None, m.new.index if m.new else None)
            alignment_id[key] = conn.execute(
                "INSERT INTO alignments (run_id, label, old_risk_id, new_risk_id, score, ratio)"
                " VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                (run_id, m.label, old_ids.get(key[0]), new_ids.get(key[1]), m.score, m.ratio),
            ).fetchone()[0]
        for f in report["findings"]:
            key = (f["old_index"], f["new_index"])
            if key not in alignment_id:
                raise ReportImportError(f"finding for risks {key} matches no alignment; was the filing re-parsed since the analysis?")
            finding_id = conn.execute(
                "INSERT INTO findings (alignment_id, status, summary, significance, error, changes) VALUES (%s,%s,%s,%s,%s,%s::jsonb) RETURNING id",
                (alignment_id[key], f["status"], f["summary"], f["significance"], f["error"], json.dumps(f.get("changes", []))),
            ).fetchone()[0]
            for e in f["evidence"]:
                conn.execute(
                    "INSERT INTO evidence (finding_id, side, quote, verified, start_offset, end_offset, reason)"
                    " VALUES (%s,%s,%s,%s,%s,%s,%s)",
                    (finding_id, e["side"], e["quote"], e["verified"], e["start"], e["end"], e["reason"]),
                )
    return run_id, True

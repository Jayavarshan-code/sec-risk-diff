"""Copy parsed filings from files into Postgres.

The files under data/raw and data/processed stay the source of truth for bytes
and text. This module reads them and writes the structured part (company,
filing, risks) to the database, so it can be queried, joined and searched.

Loading is idempotent: a filing whose text hash and parser version are already
in the database is left alone; one whose text changed has its risks (and
everything built on them: chunks, embeddings) replaced. If analysis results
already point at the old risks the reload is refused instead of orphaning or
deleting them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import psycopg

INSERTED = "inserted"
UPDATED = "updated"
UNCHANGED = "unchanged"


class LoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class LoadResult:
    accession: str
    action: str
    risks: int


def discover(processed_dir: Path) -> list[Path]:
    """Per-filing output folders that have been parsed (contain item1a.json)."""
    return sorted(p.parent for p in processed_dir.glob("*/*/item1a.json"))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _raw_meta(raw_dir: Path, cik: str, accession: str) -> dict:
    metas = sorted((raw_dir / cik / accession).glob("*.meta.json"))
    if not metas:
        raise LoadError(f"no raw metadata for {accession}; the raw download is missing")
    return _read_json(metas[0])


def _upsert_company(conn: psycopg.Connection, raw_dir: Path, cik: str) -> None:
    info_path = raw_dir / cik / "company.json"
    info = _read_json(info_path) if info_path.exists() else {}
    tickers = info.get("tickers") or []
    conn.execute(
        "INSERT INTO companies (cik, ticker, name) VALUES (%s, %s, %s)"
        " ON CONFLICT (cik) DO UPDATE SET"
        "  ticker = COALESCE(EXCLUDED.ticker, companies.ticker),"
        "  name = COALESCE(EXCLUDED.name, companies.name)",
        (cik, tickers[0] if tickers else None, info.get("name")),
    )


def load_filing(conn: psycopg.Connection, filing_dir: Path, raw_dir: Path) -> LoadResult:
    cik, accession = filing_dir.parent.name, filing_dir.name
    parsed = _read_json(filing_dir / "item1a.json")
    risks_path = filing_dir / "risks.json"
    risks = _read_json(risks_path)["risks"] if risks_path.exists() else []
    meta = _raw_meta(raw_dir, cik, accession)

    existing = conn.execute(
        "SELECT text_sha256, parser_version, (SELECT count(*) FROM risks WHERE accession = f.accession)"
        " FROM filings f WHERE accession = %s",
        (accession,),
    ).fetchone()
    if existing == (parsed["text_sha256"], parsed["parser_version"], len(risks)):
        return LoadResult(accession, UNCHANGED, len(risks))
    if existing and existing[0] == parsed["text_sha256"] and existing[2] == len(risks):
        # Same text and same number of risks: if every risk is identical, only the parser version
        # (or flags) moved. Update the filing row in place so analysis results keep pointing at it.
        stored = conn.execute(
            "SELECT idx, heading, start_offset, end_offset, signature FROM risks WHERE accession = %s ORDER BY idx",
            (accession,),
        ).fetchall()
        fresh = [(r["index"], r["heading"], r["start"], r["end"], r["signature"]) for r in sorted(risks, key=lambda r: r["index"])]
        if stored == fresh:
            conn.commit()
            with conn.transaction():
                conn.execute(
                    "UPDATE filings SET parser_version = %s, item1a_status = %s, item1a_start = %s,"
                    " item1a_end = %s, quality_flags = %s, loaded_at = now() WHERE accession = %s",
                    (parsed["parser_version"], parsed["status"], parsed.get("start"), parsed.get("end"),
                     json.dumps(parsed.get("quality_flags", [])), accession),
                )
            return LoadResult(accession, UPDATED, len(risks))
    conn.commit()  # end the read's transaction so the write below is one real, committed transaction

    try:
        with conn.transaction():
            _upsert_company(conn, raw_dir, cik)
            conn.execute("DELETE FROM risks WHERE accession = %s", (accession,))
            conn.execute(
                "INSERT INTO filings (accession, cik, form, filing_date, report_date, source_url, raw_sha256,"
                " raw_path, text_sha256, parser_version, item1a_status, item1a_start, item1a_end, quality_flags)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
                " ON CONFLICT (accession) DO UPDATE SET"
                "  form = EXCLUDED.form, filing_date = EXCLUDED.filing_date, report_date = EXCLUDED.report_date,"
                "  source_url = EXCLUDED.source_url, raw_sha256 = EXCLUDED.raw_sha256, raw_path = EXCLUDED.raw_path,"
                "  text_sha256 = EXCLUDED.text_sha256, parser_version = EXCLUDED.parser_version,"
                "  item1a_status = EXCLUDED.item1a_status, item1a_start = EXCLUDED.item1a_start,"
                "  item1a_end = EXCLUDED.item1a_end, quality_flags = EXCLUDED.quality_flags, loaded_at = now()",
                (
                    accession, cik, meta.get("form") or "10-K", meta.get("filing_date") or None,
                    meta.get("report_date") or None, meta.get("url"), parsed["raw_sha256"],
                    str(next((raw_dir / cik / accession).glob("*.htm*"), "")), parsed["text_sha256"],
                    parsed["parser_version"], parsed["status"], parsed.get("start"), parsed.get("end"),
                    json.dumps(parsed.get("quality_flags", [])),
                ),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO risks (accession, idx, category, heading, body, start_offset, end_offset, signature)"
                    " VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                    [
                        (accession, r["index"], r["category"], r["heading"], r["body"], r["start"], r["end"], r["signature"])
                        for r in risks
                    ],
                )
    except psycopg.errors.ForeignKeyViolation as exc:
        raise LoadError(
            f"{accession} changed but analysis results already refer to its risks; "
            "delete those analysis runs first, then reload"
        ) from exc
    return LoadResult(accession, UPDATED if existing else INSERTED, len(risks))


def load_all(conn: psycopg.Connection, processed_dir: Path, raw_dir: Path) -> list[LoadResult]:
    return [load_filing(conn, d, raw_dir) for d in discover(processed_dir)]

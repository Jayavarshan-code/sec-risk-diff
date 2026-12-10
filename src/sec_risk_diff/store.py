"""The manifest: one SQLite file that records what was ingested, what was
derived from it, and what was embedded, so every run is explainable and
re-runnable.

Why it exists: files on disk say *what* is there, not *where it came from*,
*which parser produced it* or *whether it is up to date*. The manifest is
the lineage record that answers those, and it is what makes the expensive
steps (embedding) safe to re-run: unchanged input is skipped.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS filings (
    accession        TEXT PRIMARY KEY,
    cik              TEXT NOT NULL,
    form             TEXT,
    filing_date      TEXT,
    report_date      TEXT,
    source_url       TEXT,
    sha256           TEXT NOT NULL,
    raw_path         TEXT NOT NULL,
    recorded_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS parses (
    accession        TEXT PRIMARY KEY,
    parser_version   TEXT NOT NULL,
    raw_sha256       TEXT NOT NULL,
    text_sha256      TEXT NOT NULL,
    text_chars       INTEGER NOT NULL,
    item1a_status    TEXT NOT NULL,
    item1a_start     INTEGER,
    item1a_end       INTEGER,
    quality_flags    TEXT NOT NULL,
    parsed_at        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS segmentations (
    accession        TEXT PRIMARY KEY,
    parser_version   TEXT NOT NULL,
    risk_count       INTEGER NOT NULL,
    category_count   INTEGER NOT NULL,
    notes            TEXT NOT NULL,
    segmented_at     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS indexed (
    accession        TEXT PRIMARY KEY,
    embedder         TEXT NOT NULL,
    chunk_count      INTEGER NOT NULL,
    text_sha256      TEXT NOT NULL,
    indexed_at       TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Manifest:
    def __init__(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        self._conn.close()

    # -- filings -----------------------------------------------------------

    def record_filing(
        self, *, accession: str, cik: str, form: str | None, filing_date: str | None,
        report_date: str | None, source_url: str | None, sha256: str, raw_path: Path,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """INSERT INTO filings VALUES (?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(accession) DO UPDATE SET
                     cik=excluded.cik, form=excluded.form, filing_date=excluded.filing_date,
                     report_date=excluded.report_date, source_url=excluded.source_url,
                     sha256=excluded.sha256, raw_path=excluded.raw_path""",
                (accession, cik, form, filing_date, report_date, source_url, sha256, str(raw_path), _now()),
            )

    def ensure_filing(self, *, accession: str, cik: str, sha256: str, raw_path: Path) -> None:
        """For a raw file placed by hand: record it without clobbering richer
        metadata that a `fetch` may already have stored."""
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO filings (accession, cik, sha256, raw_path, recorded_at) VALUES (?,?,?,?,?)",
                (accession, cik, sha256, str(raw_path), _now()),
            )

    # -- parses ------------------------------------------------------------

    def record_parse(
        self, *, accession: str, parser_version: str, raw_sha256: str, text_sha256: str,
        text_chars: int, item1a_status: str, item1a_start: int, item1a_end: int, flags: list[dict],
    ) -> None:
        with self._conn:
            self._conn.execute(
                """INSERT OR REPLACE INTO parses VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (accession, parser_version, raw_sha256, text_sha256, text_chars, item1a_status,
                 item1a_start, item1a_end, json.dumps(flags), _now()),
            )

    def get_parse(self, accession: str) -> dict | None:
        row = self._conn.execute("SELECT * FROM parses WHERE accession = ?", (accession,)).fetchone()
        return dict(row) if row else None

    # -- segmentation ------------------------------------------------------

    def record_segmentation(
        self, *, accession: str, parser_version: str, risk_count: int, category_count: int, notes: list[str],
    ) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO segmentations VALUES (?,?,?,?,?,?)",
                (accession, parser_version, risk_count, category_count, json.dumps(notes), _now()),
            )

    def clear_segmentation(self, accession: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM segmentations WHERE accession = ?", (accession,))

    # -- indexing ----------------------------------------------------------

    def needs_index(self, accession: str, text_sha256: str, embedder: str) -> bool:
        """True unless this exact text was already embedded with this embedder."""
        row = self._conn.execute("SELECT * FROM indexed WHERE accession = ?", (accession,)).fetchone()
        return not (row and row["text_sha256"] == text_sha256 and row["embedder"] == embedder)

    def record_index(self, *, accession: str, embedder: str, chunk_count: int, text_sha256: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO indexed VALUES (?,?,?,?,?)",
                (accession, embedder, chunk_count, text_sha256, _now()),
            )

    # -- reporting ---------------------------------------------------------

    def list_filings(self) -> list[dict]:
        rows = self._conn.execute(
            """SELECT f.accession, f.cik, f.form, f.report_date, f.filing_date, f.sha256,
                      p.item1a_status, p.quality_flags, p.parser_version,
                      s.risk_count, s.category_count,
                      i.embedder, i.chunk_count
               FROM filings f
               LEFT JOIN parses p ON p.accession = f.accession
               LEFT JOIN segmentations s ON s.accession = f.accession
               LEFT JOIN indexed i ON i.accession = f.accession
               ORDER BY f.cik, f.report_date DESC, f.accession"""
        ).fetchall()
        return [dict(r) for r in rows]

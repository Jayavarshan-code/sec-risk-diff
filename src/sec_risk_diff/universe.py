"""Many companies at once: pick a universe, fetch and parse each company's latest 10-Ks, resume after a stop.

* Politeness: every request goes through EdgarClient, which identifies us, keeps under 5 requests per
  second and backs off on 429/5xx. A batch also stops by itself after several failures in a row, since that
  usually means we are being blocked, and keeping going would only make it worse.
* Resumable: each company's outcome is appended to a progress file. A rerun skips companies that finished
  (ok, or no 10-K on file) and retries the ones that failed.
* One bad company never stops the batch: its error is recorded and the next one starts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .ingest.edgar import UnknownTickerError, resolve_cik

DONE = ("ok", "no_10k")
MAX_CONSECUTIVE_ERRORS = 5


@dataclass(frozen=True)
class Company:
    cik: str
    ticker: str | None
    name: str | None


def select_universe(tickers_json: dict, tickers: Iterable[str] | None = None, *, limit: int | None = None,
                    offset: int = 0) -> list[Company]:
    """Companies to ingest, one per CIK. With `tickers`, exactly those (in the order given); without,
    everything EDGAR lists, in EDGAR's own order (roughly largest companies first).
    Share classes of one company (GOOG and GOOGL) are one CIK and appear once."""
    by_cik: dict[str, Company] = {}
    if tickers is not None:
        for t in tickers:
            cik = resolve_cik(tickers_json, t)  # raises UnknownTickerError: a typo should not pass silently
            entry = next(e for e in tickers_json.values() if str(e["cik_str"]).zfill(10) == cik and e["ticker"].upper() == t.strip().upper())
            by_cik.setdefault(cik, Company(cik, entry["ticker"].upper(), entry.get("title")))
    else:
        for entry in tickers_json.values():
            cik = str(entry["cik_str"]).zfill(10)
            by_cik.setdefault(cik, Company(cik, str(entry["ticker"]).upper(), entry.get("title")))
    companies = list(by_cik.values())[offset:]
    return companies[:limit] if limit is not None else companies


def read_ticker_file(text: str) -> list[str]:
    """Tickers separated by spaces or lines; anything after a # on a line is a comment."""
    return [t for line in text.splitlines() for t in line.split("#", 1)[0].split()]


def read_progress(path: Path) -> dict[str, dict]:
    """Latest outcome per CIK from the progress file (a later line replaces an earlier one)."""
    latest: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                latest[row["cik"]] = row
    return latest


def append_progress(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


@dataclass
class CompanyResult:
    cik: str
    ticker: str | None
    name: str | None
    status: str  # ok | no_10k | error
    detail: str = ""
    filings: list[dict] = field(default_factory=list)


def ingest_company(client, manifest, company: Company, *, n: int, raw_dir: Path, processed_dir: Path,
                   process: Callable, on_processed: Callable | None = None) -> CompanyResult:
    """Fetch, store and parse a company's latest `n` 10-Ks. `on_processed(filing, processed)` lets a
    caller print details; `process` is pipeline.process_filing (injected so it can be tested)."""
    filings = client.latest_10ks(cik=company.cik, n=n)
    if not filings:
        return CompanyResult(company.cik, company.ticker, company.name, "no_10k", "no 10-K filings on EDGAR for this CIK")
    info = client.company_info(company.cik)
    path = Path(raw_dir) / info["cik"] / "company.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    result = CompanyResult(company.cik, (info["tickers"] or [company.ticker])[0], info["name"] or company.name, "ok")
    for filing in filings:
        raw_path = client.download(filing)
        manifest.record_filing(
            accession=filing.accession, cik=filing.cik, form=filing.form, filing_date=filing.filing_date,
            report_date=filing.report_date, source_url=filing.url,
            sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(), raw_path=raw_path)
        processed = process(raw_path, processed_dir, manifest=manifest)
        seg = processed.segmentation
        result.filings.append({
            "accession": filing.accession, "report_date": filing.report_date, "item1a": processed.item1a.status,
            "risks": len(seg.risks) if seg else 0, "flags": [f"{f.severity}:{f.code}" for f in processed.flags],
        })
        if on_processed:
            on_processed(filing, processed)
    return result


def run_batch(companies: list[Company], *, client, manifest, n: int, raw_dir: Path, processed_dir: Path,
              progress_path: Path, process: Callable, say: Callable[[str], None] = print,
              max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS) -> dict[str, int]:
    done = read_progress(progress_path)
    counts = {"ok": 0, "no_10k": 0, "error": 0, "skipped": 0}
    streak = 0
    for position, company in enumerate(companies, start=1):
        if done.get(company.cik, {}).get("status") in DONE:
            counts["skipped"] += 1
            continue
        try:
            result = ingest_company(client, manifest, company, n=n, raw_dir=raw_dir, processed_dir=processed_dir, process=process)
            streak = 0
        except Exception as exc:  # one company must not stop the batch; the reason is kept for the rerun
            result = CompanyResult(company.cik, company.ticker, company.name, "error", f"{exc.__class__.__name__}: {str(exc)[:200]}")
            streak += 1
        counts[result.status] += 1
        append_progress(progress_path, asdict(result))
        found = ", ".join(f"{f['item1a']}/{f['risks']} risks" for f in result.filings)
        say(f"[{position}/{len(companies)}] {result.ticker or result.cik:8} {result.status:7} {found or result.detail}")
        if streak >= max_consecutive_errors:
            say(f"stopping: {streak} companies in a row failed (last: {result.detail}). "
                "This usually means EDGAR is refusing us; wait, then rerun to resume.")
            break
    return counts


_SUFFIX_WORDS = {"inc", "corp", "corporation", "co", "company", "holdings", "holding", "group", "ltd", "plc", "the"}


def name_key(name: str | None) -> str:
    """'Exxon Mobil Corp' and 'ExxonMobil Holdings Corp' both become 'exxonmobil'."""
    words = [w for w in "".join(ch if ch.isalnum() else " " for ch in (name or "").lower()).split() if w not in _SUFFIX_WORDS]
    return "".join(words)


def _ticker_from_list(client, cik: str, name: str | None = None) -> str | None:
    """A company's own record sometimes lists no ticker (Exxon's did). EDGAR's ticker list is tried by
    CIK first; after a holding-company reorganisation the ticker sits under a new CIK, so the same
    company name is tried next. A name match is only used to fill a gap, never to overwrite."""
    entries = list(client.tickers_json().values())
    for entry in entries:
        if str(entry["cik_str"]).zfill(10) == cik:
            return str(entry["ticker"]).upper()
    key = name_key(name)
    if key:
        for entry in entries:
            if name_key(entry.get("title")) == key:
                return str(entry["ticker"]).upper()
    return None


def raw_filings(raw_dir: Path) -> list[Path]:
    """Every downloaded primary document: raw/<cik>/<accession>/<document>, not its .meta.json sidecar."""
    return sorted(p for p in Path(raw_dir).glob("*/*/*") if p.is_file() and not p.name.endswith(".meta.json"))


def reparse_all(raw_dir: Path, processed_dir: Path, *, manifest, process: Callable, say: Callable[[str], None] = print) -> dict[str, int]:
    """Parse every downloaded filing again with the current parser; no network. Run after a parser change."""
    counts = {"found": 0, "not_required": 0, "not_found": 0, "error": 0}
    for path in raw_filings(raw_dir):
        try:
            processed = process(path, processed_dir, manifest=manifest)
            status = processed.item1a.status
            risks = len(processed.segmentation.risks) if processed.segmentation else 0
            say(f"{path.parent.parent.name}/{path.parent.name}: {status}, {risks} risks")
        except Exception as exc:  # a broken file must not stop the rest
            status = "error"
            say(f"{path.parent.parent.name}/{path.parent.name}: error {exc.__class__.__name__}: {str(exc)[:120]}")
        counts[status] = counts.get(status, 0) + 1
    return counts


def filings_pointing_to_exhibits(processed_dir: Path) -> list[tuple[str, str]]:
    """(cik, accession) of every filing whose Item 1A was not found because it points to another document."""
    out = []
    for path in sorted(Path(processed_dir).glob("*/*/item1a.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("status") == "not_found" and "points to another document" in meta.get("detail", ""):
            out.append((path.parent.parent.name, path.parent.name))
    return out


def fetch_exhibits(client, raw_dir: Path, processed_dir: Path, *, manifest, process: Callable,
                   say: Callable[[str], None] = print) -> dict[str, int]:
    """For each filing that only points to an exhibit: download the exhibit, then parse the filing again.
    Needs the network for the download only; the parse reads the stored exhibit."""
    counts = {"found": 0, "not_found": 0, "no_exhibit": 0, "error": 0}
    for cik, accession in filings_pointing_to_exhibits(processed_dir):
        try:
            if not client.download_exhibits(cik, accession):
                counts["no_exhibit"] += 1
                say(f"{cik}/{accession}: no annual-report exhibit listed")
                continue
            main = next(p for p in raw_filings(raw_dir) if p.parent.name == accession)
            status = process(main, processed_dir, manifest=manifest).item1a.status
            say(f"{cik}/{accession}: {status}")
        except Exception as exc:
            status = "error"
            say(f"{cik}/{accession}: error {exc.__class__.__name__}: {str(exc)[:120]}")
        counts[status] = counts.get(status, 0) + 1
    return counts


def backfill_companies(conn, client, raw_dir: Path) -> list[Company]:
    """Fill in name and ticker for companies in the database that lack them (they were fetched
    before company.json was always written). One EDGAR request per company; returns what was set."""
    rows = conn.execute("SELECT cik FROM companies WHERE name IS NULL OR ticker IS NULL ORDER BY cik").fetchall()
    fixed = []
    for (cik,) in rows:
        info = client.company_info(cik)
        path = Path(raw_dir) / cik / "company.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        ticker = (info.get("tickers") or [None])[0] or _ticker_from_list(client, cik, info.get("name"))
        conn.execute("UPDATE companies SET name = COALESCE(name, %s), ticker = COALESCE(ticker, %s) WHERE cik = %s",
                     (info.get("name"), ticker, cik))
        fixed.append(Company(cik, ticker, info.get("name")))
    conn.commit()
    return fixed

"""The agent's tools: thin, typed wrappers over code that already exists.

`Toolbox` is the interface the graph needs; `DbToolbox` implements it over Postgres. Tests
use a fake toolbox, so the graph can be checked without a database or a model.
`langchain_tools` exposes the same functions as LangChain tools for use in other agents.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..align import NEW, REMOVED, MODIFIED, UNCHANGED, align as align_risks, summarize
from ..retrieve import Hit
from ..segment import Risk
from ..verify import verify_quote
from .excerpt import changed_windows

MAX_PASSAGE_CHARS = 2500


@dataclass(frozen=True)
class ChangeItem:
    label: str
    old_index: int | None
    new_index: int | None
    heading: str
    ratio: float


@dataclass(frozen=True)
class ChangeSet:
    cik: str
    company: str
    ticker: str | None
    old_accession: str
    new_accession: str
    old_date: str | None
    new_date: str | None
    counts: dict[str, int]
    items: tuple[ChangeItem, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class FilingInfo:
    ticker: str | None
    company: str | None
    accession: str
    report_date: str | None
    status: str
    risks: int


class Toolbox(Protocol):
    def companies(self) -> list[tuple]: ...  # (cik, ticker, name)
    def search(self, question: str, k: int, ticker: str | None = None) -> list[Hit]: ...
    def search_in(self, question: str, k: int, accessions: list[str]) -> list[Hit]: ...
    def list_filings(self, cik: str | None = None) -> list[FilingInfo]: ...
    def compare_years(self, cik: str) -> ChangeSet | None: ...  # None when fewer than two parsed filings
    def risk_hit(self, accession: str, risk_index: int) -> Hit | None: ...
    def changed_passages(self, old_accession: str, old_index: int, new_accession: str, new_index: int,
                         max_chars: int) -> list[Hit]: ...  # [new excerpt, old excerpt] around the changed wording
    def scope(self) -> str: ...


def summary_text(change: ChangeSet, limit: int = 8) -> str:
    """The code-made summary of what changed, given to the model as background (never as a quotable passage)."""
    c = change.counts
    lines = [f"{change.company or change.ticker}: 10-K for the period ending {change.old_date} compared with {change.new_date}, "
             f"matched by code (no model): {c.get(MODIFIED, 0)} modified, {c.get(UNCHANGED, 0)} unchanged, "
             f"{c.get(NEW, 0)} new, {c.get(REMOVED, 0)} removed."]
    small = sorted((i for i in change.items if i.label == UNCHANGED and i.ratio < 1.0), key=lambda i: i.ratio)
    if small:
        lines.append(f"{len(small)} of the {c.get(UNCHANGED, 0)} unchanged risks still have small wording edits (the 98.5% rule counts a short added or removed phrase in a long risk as unchanged). Most edited first:")
        lines += [f"- {i.heading[:140]} (text similarity {i.ratio:.3f})" for i in small[:3]]
    for label, title in ((NEW, "New risks"), (REMOVED, "Removed risks"), (MODIFIED, "Modified risks, most changed first")):
        items = [i for i in change.items if i.label == label]
        if label == MODIFIED:
            items.sort(key=lambda i: i.ratio)
        if items:
            lines.append(f"{title}:")
            lines += [f"- {i.heading[:140]}" + (f" (text similarity {i.ratio:.2f})" if label == MODIFIED else "") for i in items[:limit]]
            if len(items) > limit:
                lines.append(f"- ... and {len(items) - limit} more")
    return "\n".join(lines)


class DbToolbox:
    """The toolbox over Postgres, a Searcher and the processed filing texts."""

    def __init__(self, conn, searcher, processed_dir: Path):
        self.conn, self.searcher, self.processed_dir = conn, searcher, processed_dir
        self._texts: dict[str, str | None] = {}

    def _read(self, sql: str, params=()):
        try:
            return self.conn.execute(sql, params).fetchall()
        finally:
            self.conn.commit()  # a read opens a transaction; never sit in it while a model thinks

    def companies(self) -> list[tuple]:
        return self._read("SELECT cik, ticker, name FROM companies WHERE ticker IS NOT NULL ORDER BY ticker")

    def search(self, question: str, k: int, ticker: str | None = None) -> list[Hit]:
        return self.searcher(question, k, ticker)

    def search_in(self, question: str, k: int, accessions: list[str]) -> list[Hit]:
        return self.searcher.in_filings(question, k, accessions)

    def scope(self) -> str:
        return getattr(self.searcher, "last_scope", "")

    def list_filings(self, cik: str | None = None) -> list[FilingInfo]:
        rows = self._read(
            "SELECT co.ticker, co.name, f.accession, f.report_date::text, f.item1a_status,"
            " (SELECT count(*) FROM risks r WHERE r.accession = f.accession)"
            " FROM filings f JOIN companies co ON co.cik = f.cik"
            " WHERE (%(c)s::text IS NULL OR f.cik = %(c)s) ORDER BY co.ticker NULLS LAST, f.report_date", {"c": cik})
        return [FilingInfo(*r) for r in rows]

    def _risks(self, accession: str) -> list[Risk]:
        rows = self._read("SELECT idx, category, heading, body, start_offset, end_offset, signature"
                          " FROM risks WHERE accession = %s ORDER BY idx", (accession,))
        return [Risk(*r) for r in rows]

    def compare_years(self, cik: str) -> ChangeSet | None:
        filings = self._read(
            "SELECT f.accession, f.report_date::text, co.name, co.ticker FROM filings f JOIN companies co ON co.cik = f.cik"
            " WHERE f.cik = %s AND EXISTS (SELECT 1 FROM risks r WHERE r.accession = f.accession)"
            " ORDER BY f.report_date DESC LIMIT 2", (cik,))
        if len(filings) < 2:
            return None
        (new_acc, new_date, name, ticker), (old_acc, old_date, _, _) = filings
        matches = align_risks(self._risks(old_acc), self._risks(new_acc))
        items = tuple(ChangeItem(m.label, m.old.index if m.old else None, m.new.index if m.new else None,
                                 (m.new or m.old).heading, m.ratio) for m in matches)
        return ChangeSet(cik, name, ticker, old_acc, new_acc, old_date, new_date, summarize(matches), items)

    def _risk_row(self, accession: str, risk_index: int):
        rows = self._read(
            "SELECT f.cik, f.report_date::text, co.name, co.ticker, r.idx, r.category, r.heading, r.start_offset, r.end_offset"
            " FROM risks r JOIN filings f ON f.accession = r.accession JOIN companies co ON co.cik = f.cik"
            " WHERE r.accession = %s AND r.idx = %s", (accession, risk_index))
        return rows[0] if rows else None

    def _full(self, accession: str) -> str | None:
        if accession not in self._texts:
            path = next(iter(self.processed_dir.glob(f"*/{accession}/full.txt")), None)
            self._texts[accession] = path.read_text(encoding="utf-8") if path else None
        return self._texts[accession]

    def risk_hit(self, accession: str, risk_index: int) -> Hit | None:
        row = self._risk_row(accession, risk_index)
        full = self._full(accession)
        if row is None or full is None:
            return None
        cik, date, company, ticker, idx, category, heading, start, end = row
        end = min(end, start + MAX_PASSAGE_CHARS)  # an exact slice, cut to a size the prompt can carry
        return Hit(0, accession, cik, date, company, ticker, idx, category, heading, start, end, full[start:end], 1.0, "change", risk_start=start)

    def changed_passages(self, old_accession: str, old_index: int, new_accession: str, new_index: int, max_chars: int) -> list[Hit]:
        """The new risk's stretch with the most changed wording, then the matching stretch of the old risk."""
        old_row, new_row = self._risk_row(old_accession, old_index), self._risk_row(new_accession, new_index)
        old_full, new_full = self._full(old_accession), self._full(new_accession)
        if None in (old_row, new_row, old_full, new_full):
            return []
        o_start, o_end, n_start, n_end = old_row[7], old_row[8], new_row[7], new_row[8]
        (ns, ne), (os_, oe) = changed_windows(old_full[o_start:o_end], new_full[n_start:n_end], max_chars)
        out = []
        for row, accession, full, base, a, b in ((new_row, new_accession, new_full, n_start, ns, ne), (old_row, old_accession, old_full, o_start, os_, oe)):
            cik, date, company, ticker, idx, category, heading = row[:7]
            out.append(Hit(0, accession, cik, date, company, ticker, idx, category, heading, base + a, base + b,
                           full[base + a:base + b], 1.0, "change", risk_start=row[7]))
        return out


def langchain_tools(toolbox: Toolbox):
    """The same functions as LangChain tools (typed arguments, JSON-text results)."""
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    class SearchArgs(BaseModel):
        question: str = Field(description="what to look for in the risk factors")
        ticker: str | None = Field(default=None, description="limit to one company, e.g. AAPL")
        k: int = Field(default=4, ge=1, le=10)

    class ListArgs(BaseModel):
        ticker: str | None = Field(default=None, description="limit to one company")

    class CompareArgs(BaseModel):
        ticker: str = Field(description="the company's ticker")

    class VerifyArgs(BaseModel):
        quote: str
        accession: str
        risk_index: int

    def search_filings(question: str, ticker: str | None = None, k: int = 4) -> str:
        return json.dumps([{"accession": h.accession, "company": h.company, "date": h.report_date, "risk_index": h.risk_idx,
                            "heading": h.heading, "text": h.text[:1200]} for h in toolbox.search(question, k, ticker)])

    def list_filings(ticker: str | None = None) -> str:
        cik = next((c for c, t, _ in toolbox.companies() if ticker and t and t.upper() == ticker.upper()), None)
        if ticker and cik is None:
            return json.dumps([])
        return json.dumps([f.__dict__ for f in toolbox.list_filings(cik)])

    def compare_years(ticker: str) -> str:
        cik = next((c for c, t, _ in toolbox.companies() if t and t.upper() == ticker.upper()), None)
        change = toolbox.compare_years(cik) if cik else None
        return summary_text(change) if change else f"No two parsed filings for {ticker}."

    def check_quote(quote: str, accession: str, risk_index: int) -> str:
        hit = toolbox.risk_hit(accession, risk_index)
        if hit is None:
            return json.dumps({"verified": False, "reason": "no such risk"})
        result = verify_quote(quote, hit.text, 0, len(hit.text))
        return json.dumps({"verified": result.verified, "reason": result.reason})

    return [
        StructuredTool.from_function(search_filings, name="search_filings", args_schema=SearchArgs,
                                     description="Find passages in the 10-K risk factors that answer a question."),
        StructuredTool.from_function(list_filings, name="list_filings", args_schema=ListArgs,
                                     description="List the filings loaded, optionally for one company."),
        StructuredTool.from_function(compare_years, name="compare_years", args_schema=CompareArgs,
                                     description="What changed between a company's two latest 10-Ks (matched by code)."),
        StructuredTool.from_function(check_quote, name="verify_quote", args_schema=VerifyArgs,
                                     description="Check that a quote appears word for word in a risk."),
    ]

"""How a question becomes a list of passages: the choices that sit in front of retrieve.py.

* mode      auto (default: chosen per question), vector, keyword, or hybrid (reciprocal rank fusion).
            auto sends a question phrased as a question to vector and anything else (a pasted sentence,
            a few keywords) to hybrid; with no embedder it falls back to keyword. See choose_mode.
* filing    all filings, the latest per company, the one before it, or one year. A question can ask
            for it in words ("in the latest 10-K"), and the --filing option overrides the words.
* companies a question that names two or three companies gets passages from each, so one company's
            text cannot crowd the others out.
* rerank    optional maximal-marginal-relevance pass that drops near-duplicate passages.
            Off by default: on our question set it did not help (see docs/RAG_QUALITY.md).
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

import numpy as np
from pgvector.psycopg import register_vector

from . import retrieve
from .embed import EmbeddingError
from .retrieve import Hit

MODES = ("auto", "vector", "keyword", "hybrid")
_QUESTION_START = re.compile(
    r"(what|how|why|could|can|does|do|is|are|will|which|who|when|where|compare|if|should|would|might)\b", re.I)


def choose_mode(question: str) -> str:
    """vector for a question asked as a question, hybrid for a statement or keywords.

    Measured on two question sets (docs/RAG_QUALITY.md): questions put in plain words were found best
    by vector search (hit@1 0.83 vs 0.72 hybrid, 0.55 keyword); sentences and phrases lifted from a
    filing were found best by keyword-aware search (hybrid 0.65, keyword 0.66, vector 0.59)."""
    q = question.strip()
    return "vector" if q.endswith("?") or _QUESTION_START.match(q) else "hybrid"
_YEAR = re.compile(r"\b(20\d\d)\b")
_LATEST = re.compile(r"\b(latest|most recent|newest|current|this year'?s?|this year)\b", re.I)
_PREVIOUS = re.compile(r"\b(previous|prior|earlier|last year'?s?|last year)\b", re.I)
_LEGAL_SUFFIX = {"inc", "corp", "corporation", "co", "company", "ltd", "plc", "the", "group", "holdings"}


def company_words(ticker: str | None, name: str | None) -> list[str]:
    """Words that identify a company in a question: its ticker and the first word of its name."""
    words = []
    if ticker:
        words.append(ticker.lower())
    if name:
        first = [w for w in re.findall(r"[a-z0-9]+", name.lower()) if w not in _LEGAL_SUFFIX]
        if first and len(first[0]) >= 4:
            words.append(first[0])
    return words


def mentioned_companies(question: str, companies: Sequence[tuple]) -> list[str]:
    """CIKs of the companies a question names, in order of first mention. `companies` is
    (cik, ticker, name). A ticker only counts when written in capitals, so "msft" in lower
    case still works through the name but a word like "all" is never mistaken for a ticker."""
    found: list[tuple[int, str]] = []
    lowered = question.lower()
    for cik, ticker, name in companies:
        positions = []
        if ticker and (m := re.search(rf"\b{re.escape(ticker)}\b", question)):
            positions.append(m.start())
        for word in company_words(None, name):
            if m := re.search(rf"\b{re.escape(word)}\b", lowered):
                positions.append(m.start())
        if positions:
            found.append((min(positions), cik))
    return [cik for _, cik in sorted(found)]


_SUBJECT_VERBS = (r"say|said|says|disclose\w*|report\w*|mention\w*|state\w*|describe\w*|warn\w*|discuss\w*|identify|identif\w+|cite\w*|note\w*|"
                  r"flag\w*|highlight\w*|acknowledge\w*|list\w*")
_SUBJECT = re.compile(
    rf"\b(?:does|did|do|has|have|will|would)\s+((?:[A-Z][\w&.-]*)(?:\s+[A-Z][\w&.-]*){{0,2}})\s+(?:{_SUBJECT_VERBS})\b"
    r"|\b([A-Z][\w&.-]*(?:\s+[A-Z][\w&.-]*){0,2})['\u2019]s\s+(?:10-?K|risk|filing|annual)")
_NOT_A_COMPANY = {"the", "this", "that", "these", "those", "management", "company", "companies", "its", "their", "item", "sec",
                  "form", "filing", "filings", "it", "they", "he", "she", "we", "you", "i", "any", "each", "every", "all", "anyone", "who"}


def unknown_subject(question: str, companies: Sequence[tuple]) -> str | None:
    """The company a question asks about ("What does Peloton say ...") when we hold none of that name.

    Without this, a question about a company we do not have is answered from other companies' filings:
    the quotes are real, and the answer is still about the wrong company. Only a capitalised subject of
    a verb like say/disclose/report counts, and only when no loaded company is named, so a topic such as
    "the Federal Reserve" or "GDPR" is never taken for a missing company."""
    if mentioned_companies(question, companies):
        return None
    for match in _SUBJECT.finditer(question):
        name = next(g for g in match.groups() if g)
        if name.split()[0].lower() in _NOT_A_COMPANY or mentioned_companies(name, companies):
            continue
        return name
    return None


def parse_filing_hint(question: str) -> str | None:
    """'latest', 'previous', a year such as '2025', or None. A question that mentions both a new
    and an old period ("what changed this year versus last year") is a comparison: no hint."""
    years = set(_YEAR.findall(question))
    latest, previous = bool(_LATEST.search(question)), bool(_PREVIOUS.search(question))
    if len(years) == 1 and not (latest or previous):
        return years.pop()
    if len(years) > 1 or (latest and previous):
        return None
    return "latest" if latest else "previous" if previous else None


def select_accessions(conn, ciks: list[str] | None, spec: str) -> list[str] | None:
    """Accessions to search, or None for all. Per company: 'latest' is its newest filing and
    'previous' the one before; a year matches the report date's year."""
    if spec in ("", "all", None):
        return None
    rows = conn.execute(
        "SELECT cik, accession, report_date FROM filings WHERE (%(c)s::text[] IS NULL OR cik = ANY(%(c)s)) "
        "ORDER BY cik, report_date DESC", {"c": ciks}).fetchall()
    by_cik: dict[str, list[tuple]] = {}
    for cik, accession, report_date in rows:
        by_cik.setdefault(cik, []).append((accession, report_date))
    chosen: list[str] = []
    for filings in by_cik.values():
        if spec == "latest":
            chosen += [filings[0][0]]
        elif spec == "previous":
            chosen += [filings[1][0]] if len(filings) > 1 else []
        else:
            chosen += [a for a, d in filings if str(d.year) == spec]
    return chosen


def balance(per_company: list[list[Hit]], k: int) -> list[Hit]:
    """Take hits from each company's list in turn until k are chosen, so every named company is
    represented and the strongest passages of each come first."""
    out: list[Hit] = []
    depth = 0
    while len(out) < k and any(depth < len(lst) for lst in per_company):
        for lst in per_company:
            if depth < len(lst) and len(out) < k:
                out.append(lst[depth])
        depth += 1
    return out


def mmr(hits: Sequence[Hit], vectors: dict[int, np.ndarray], query: np.ndarray, k: int, lam: float = 0.7) -> list[Hit]:
    """Maximal marginal relevance: repeatedly take the passage that is relevant to the question
    and least similar to what is already chosen. lam=1 is plain relevance order."""
    def cos(a, b):
        d = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(a @ b) / d if d else 0.0

    remaining = [h for h in hits if h.chunk_id in vectors]
    skipped = [h for h in hits if h.chunk_id not in vectors]
    chosen: list[Hit] = []
    while remaining and len(chosen) < k:
        def value(h):
            rel = cos(vectors[h.chunk_id], query)
            red = max((cos(vectors[h.chunk_id], vectors[c.chunk_id]) for c in chosen), default=0.0)
            return lam * rel - (1 - lam) * red
        best = max(remaining, key=value)
        chosen.append(best)
        remaining.remove(best)
    return (chosen + skipped)[:k]


def fetch_vectors(conn, chunk_ids: list[int], recipe: str) -> dict[int, np.ndarray]:
    register_vector(conn)
    rows = conn.execute("SELECT chunk_id, embedding FROM embeddings WHERE embedder = %s AND chunk_id = ANY(%s)",
                        (recipe, chunk_ids)).fetchall()
    return {cid: np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v, dtype=np.float32) for cid, v in rows}


def expand_hits(conn, hits: Sequence[Hit], processed_dir, *, max_chars: int = 6000) -> list[Hit]:
    """Give the model more of the risk a chunk came from.

    A long risk is stored as several chunks, so a retrieved chunk can start or end in the
    middle of an argument. Each hit is widened to its whole risk when that fits in `max_chars`;
    for longer risks, to a window of `max_chars` that contains the hit. The result is an exact
    slice of the filing (so quotes still verify), and hits that now cover the same text are
    merged into the best-ranked one.
    """
    from dataclasses import replace

    spans: dict[tuple[str, int], tuple[int, int] | None] = {}
    texts: dict[str, str | None] = {}
    out: list[Hit] = []
    seen: list[tuple[str, int, int]] = []
    for h in hits:
        key = (h.accession, h.risk_idx)
        if key not in spans:
            row = conn.execute("SELECT start_offset, end_offset FROM risks WHERE accession = %s AND idx = %s", key).fetchone()
            spans[key] = (row[0], row[1]) if row else None
        span = spans[key]
        if span is None:
            out.append(h)
            continue
        if h.accession not in texts:
            path = next(iter(processed_dir.glob(f"*/{h.accession}/full.txt")), None)
            texts[h.accession] = path.read_text(encoding="utf-8") if path else None
        full = texts[h.accession]
        if full is None:
            out.append(h)
            continue
        start, end = span
        if end - start > max_chars:
            start = max(start, min(h.start - (max_chars - (h.end - h.start)) // 2, end - max_chars))
            end = min(end, start + max_chars)
            start = min(start, h.start)
            end = max(end, h.end)
        if any(a == h.accession and s < end and start < e for a, s, e in seen):
            continue  # an earlier, better-ranked hit already covers this text
        seen.append((h.accession, start, end))
        out.append(replace(h, start=start, end=end, text=full[start:end]))
    return out


class Searcher:
    """Callable `(question, k, ticker=None) -> hits` used by ask and chat."""

    def __init__(self, conn, embedder, recipe: str, *, mode: str = "auto", filing: str = "all",
                 rerank: bool = False, lam: float = 0.7, pool_factor: int = 3,
                 embed: Callable[[str], np.ndarray] | None = None, expand: int = 0, processed_dir=None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        self.conn, self.embedder, self.recipe = conn, embedder, recipe
        self.mode, self.filing, self.rerank, self.lam, self.pool_factor = mode, filing, rerank, lam, pool_factor
        self._embed = embed or (lambda q: embedder.embed_queries([q])[0])
        self.last_scope = ""  # what the last search did, for the user to see
        self.expand, self.processed_dir = expand, processed_dir  # expand > 0: widen each hit toward its whole risk, up to that many characters

    def _ciks_for_ticker(self, ticker):
        return [r[0] for r in self.conn.execute(
            "SELECT cik FROM companies WHERE upper(ticker) = upper(%s)", (ticker,))]

    def _query_vector(self, question):
        """(mode to use, query vector or None). In auto mode, an unreachable embedder means keyword search."""
        mode = choose_mode(question) if self.mode == "auto" else self.mode
        if mode == "keyword" and not self.rerank:
            return mode, None
        try:
            return mode, np.asarray(self._embed(question), dtype=np.float32)
        except EmbeddingError:
            if self.mode != "auto":
                raise
            return "keyword", None

    def _run(self, question, qv, k, ciks, accessions, mode=None):
        mode = mode or self.mode
        if mode == "keyword":
            return retrieve.keyword_search(self.conn, question, k=k, ciks=ciks, accessions=accessions)
        if mode == "hybrid":
            return retrieve.hybrid_search(self.conn, question, qv, self.recipe, k=k, ciks=ciks, accessions=accessions)
        return retrieve.vector_search(self.conn, qv, self.recipe, k=k, ciks=ciks, accessions=accessions)

    def in_filings(self, question: str, k: int, accessions: list[str]) -> list[Hit]:
        """The best passages inside the given filings only (no company or filing detection)."""
        mode, qv = self._query_vector(question)
        try:
            return self._run(question, qv, k, None, list(accessions), mode)[:k]
        finally:
            self.conn.commit()

    def __call__(self, question: str, k: int, ticker: str | None = None) -> list[Hit]:
        mode, qv = self._query_vector(question)
        scope = [f"{mode} search"] if self.mode == "auto" else []
        try:
            ciks = None
            if not ticker:
                missing = unknown_subject(question, self.conn.execute("SELECT cik, ticker, name FROM companies WHERE ticker IS NOT NULL").fetchall())
                if missing:
                    self.last_scope = f"no filings loaded for {missing}"
                    return []
            if ticker:
                ciks = self._ciks_for_ticker(ticker)
                scope.append(ticker.upper())
            companies = self.conn.execute("SELECT cik, ticker, name FROM companies WHERE ticker IS NOT NULL").fetchall()
            named = [] if ciks else mentioned_companies(question, companies)
            spec = self.filing if self.filing not in ("", "all") else (parse_filing_hint(question) or "all")
            if spec != "all":
                scope.append(f"{spec} filing")
            fetch = k * self.pool_factor if self.rerank else k
            if len(named) >= 2:
                scope.append("balanced across " + ", ".join(
                    next(t for c, t, _ in companies if c == cik) for cik in named))
                lists = [self._run(question, qv, fetch, [cik], select_accessions(self.conn, [cik], spec), mode) for cik in named]
                hits = balance(lists, fetch)
            else:
                use = named or ciks
                if named:
                    scope.append(next(t for c, t, _ in companies if c == named[0]))
                hits = self._run(question, qv, fetch, use, select_accessions(self.conn, use, spec), mode)
            if self.rerank and hits:
                hits = mmr(hits, fetch_vectors(self.conn, [h.chunk_id for h in hits], self.recipe), qv, k, self.lam)
            self.last_scope = ", ".join(scope)
            hits = hits[:k]
            if self.expand and hits:
                from . import config
                hits = expand_hits(self.conn, hits, self.processed_dir or config.PROCESSED_DIR, max_chars=self.expand)
            return hits
        finally:
            self.conn.commit()  # a read opens a transaction; never sit in it while a model thinks

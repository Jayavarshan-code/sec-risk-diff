"""Find the chunks that answer a question.

Three ways, all returning ranked ``Hit`` lists:

- ``vector_search``: nearest chunks by meaning (cosine distance over embeddings).
- ``keyword_search``: chunks containing the question's words (Postgres full text,
  stemmed, any word may match, ranked by how many and how often).
- ``hybrid_search``: both, merged by reciprocal rank fusion, so a chunk ranked
  well by either method rises and one ranked well by both rises most.

Every method takes the same filters: companies (CIKs) and/or filings
(accessions), so a question can be limited to one company or one year.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

RRF_K = 60  # standard reciprocal-rank-fusion constant

_SELECT = (
    "SELECT c.id, c.accession, f.cik, f.report_date::text, co.name, co.ticker, r.idx, r.category, r.heading,"
    " c.start_offset, c.end_offset, c.text, r.start_offset"
)
_FROM = (
    " FROM chunks c JOIN risks r ON r.id = c.risk_id JOIN filings f ON f.accession = c.accession"
    " JOIN companies co ON co.cik = f.cik"
)
_FILTER = " AND (%(ciks)s::text[] IS NULL OR f.cik = ANY(%(ciks)s)) AND (%(accs)s::text[] IS NULL OR c.accession = ANY(%(accs)s))"


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    accession: str
    cik: str
    report_date: str | None
    company: str | None
    ticker: str | None
    risk_idx: int
    category: str | None
    heading: str
    start: int
    end: int
    text: str
    score: float
    method: str  # vector | keyword | hybrid
    risk_start: int | None = None  # where the risk (and so its heading) begins in the filing text


def _hit(row, score: float, method: str) -> Hit:
    return Hit(*row[:12], score=float(score), method=method, risk_start=row[12] if len(row) > 12 else None)


def vector_search(
    conn: psycopg.Connection, query_vector, recipe: str, *, k: int = 5,
    ciks: list[str] | None = None, accessions: list[str] | None = None,
) -> list[Hit]:
    register_vector(conn)
    vec = np.asarray(query_vector, dtype=np.float32)
    rows = conn.execute(
        _SELECT + ", 1 - (e.embedding <=> %(q)s) AS score" + _FROM
        + " JOIN embeddings e ON e.chunk_id = c.id AND e.embedder = %(recipe)s"
        + " WHERE true" + _FILTER + " ORDER BY e.embedding <=> %(q)s, c.id LIMIT %(k)s",
        {"q": vec, "recipe": recipe, "k": k, "ciks": ciks, "accs": accessions},
    ).fetchall()
    return [_hit(r[:-1], r[-1], "vector") for r in rows]


def or_query(text: str) -> str | None:
    """'what does Apple say about tariffs?' -> 'what | does | Apple | say | about | tariffs'.
    Postgres drops the stop words itself. Only letters and digits are kept, so
    the result is always a safe tsquery."""
    words = re.findall(r"[A-Za-z0-9]+", text)
    return " | ".join(words) if words else None


def keyword_search(
    conn: psycopg.Connection, query: str, *, k: int = 5,
    ciks: list[str] | None = None, accessions: list[str] | None = None,
) -> list[Hit]:
    q = or_query(query)
    if q is None:
        return []
    rows = conn.execute(
        _SELECT + ", ts_rank_cd(c.tsv, to_tsquery('english', %(q)s)) AS score" + _FROM
        + " WHERE c.tsv @@ to_tsquery('english', %(q)s)" + _FILTER
        + " ORDER BY score DESC, c.id LIMIT %(k)s",
        {"q": q, "k": k, "ciks": ciks, "accs": accessions},
    ).fetchall()
    return [_hit(r[:-1], r[-1], "keyword") for r in rows]


def hybrid_search(
    conn: psycopg.Connection, query: str, query_vector, recipe: str, *, k: int = 5, pool: int = 30,
    ciks: list[str] | None = None, accessions: list[str] | None = None,
) -> list[Hit]:
    lists = [
        vector_search(conn, query_vector, recipe, k=pool, ciks=ciks, accessions=accessions),
        keyword_search(conn, query, k=pool, ciks=ciks, accessions=accessions),
    ]
    return reciprocal_rank_fusion(lists, k)


def reciprocal_rank_fusion(lists: list[list[Hit]], k: int) -> list[Hit]:
    """Merge ranked lists: each appearance adds 1/(RRF_K + rank). A chunk near
    the top of any list rises; one near the top of several rises most. Ties
    break by chunk id so results are deterministic."""
    fused: dict[int, float] = {}
    first: dict[int, Hit] = {}
    for hits in lists:
        for rank, hit in enumerate(hits, start=1):
            fused[hit.chunk_id] = fused.get(hit.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
            first.setdefault(hit.chunk_id, hit)
    ranked = sorted(fused, key=lambda cid: (-fused[cid], cid))[:k]
    return [Hit(**{**first[cid].__dict__, "score": fused[cid], "method": "hybrid"}) for cid in ranked]

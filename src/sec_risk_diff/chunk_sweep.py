"""Does the chunk size matter? Re-chunk the filings in memory, embed, and score the same questions.

Nothing is written to the database: the live chunks and vectors stay as they are. Each setting
is (max_chars, overlap_chars); the production one is (2400, 200).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from . import rag_eval
from .chunk import risk_chunks
from .rag_index import context_header
from .retrieve import Hit


@dataclass(frozen=True)
class SweepRow:
    max_chars: int
    overlap_chars: int
    chunks: int
    metrics: rag_eval.Metrics


class _Risk:
    def __init__(self, index, start, end):
        self.index, self.start, self.end = index, start, end


def _hit(accession: str, cik: str, risk_idx: int, text: str, score: float) -> Hit:
    return Hit(0, accession, cik, None, None, None, risk_idx, None, "", 0, len(text), text, score, "vector")


def sweep(conn, questions: Sequence[dict], embedder, settings: Sequence[tuple[int, int]], processed_dir: Path,
          *, header: bool = True, k: int = 10) -> list[SweepRow]:
    ciks = sorted({q["cik"] for q in questions})
    filings = conn.execute(
        "SELECT f.accession, f.cik, f.report_date, co.name, co.ticker FROM filings f JOIN companies co ON co.cik = f.cik "
        "WHERE f.cik = ANY(%s) ORDER BY f.accession", (ciks,)).fetchall()
    risks = {}
    for accession, *_ in filings:
        risks[accession] = conn.execute(
            "SELECT idx, category, heading, start_offset, end_offset FROM risks WHERE accession = %s ORDER BY idx", (accession,)).fetchall()
    texts = {}
    for accession, *_ in filings:
        path = next(iter(processed_dir.glob(f"*/{accession}/full.txt")), None)
        if path is None:
            raise FileNotFoundError(f"filing {accession} is not processed")
        texts[accession] = path.read_text(encoding="utf-8")

    qvecs = np.asarray(embedder.embed_queries([q["question"] for q in questions]), dtype=np.float32)
    qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True)
    rows = []
    for max_chars, overlap in settings:
        items = []  # (accession, cik, risk_idx, text, embed_text)
        for accession, cik, report_date, name, ticker in filings:
            by_idx = {r[0]: r for r in risks[accession]}
            chunks = risk_chunks([_Risk(i, s, e) for i, _, _, s, e in risks[accession]], texts[accession],
                                 max_chars=max_chars, overlap_chars=overlap)
            for c in chunks:
                _, category, heading, _, _ = by_idx[c.risk_idx]
                body = (context_header(name, ticker, report_date, category, heading) + "\n" + c.text) if header else c.text
                items.append((accession, cik, c.risk_idx, c.text, body))
        vecs = np.asarray(embedder.embed_documents([i[4] for i in items]), dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        by_id = {q["id"]: n for n, q in enumerate(questions)}

        def search(q):
            sims = vecs @ qvecs[by_id[q["id"]]]
            order = [i for i in np.argsort(-sims) if items[i][1] == q["cik"]][:k]
            return [_hit(items[i][0], items[i][1], items[i][2], items[i][3], float(sims[i])) for i in order]

        rows.append(SweepRow(max_chars, overlap, len(items), rag_eval.evaluate_retrieval(questions, search)))
    return rows

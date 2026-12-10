"""Score retrieval against questions with known answers.

For each question the key lists the risks that should be found, as
(accession, risk index) pairs. A search returns ranked chunks; a chunk counts
as correct when its risk is one of the gold risks. Reported:

- hit@k:    share of questions with at least one gold risk in the top k chunks.
- recall@5: average share of a question's gold risks found in the top 5 chunks.
- MRR:      mean of 1/rank of the first correct chunk (0 if none in the results).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from .retrieve import Hit

KS = (1, 3, 5)


@dataclass(frozen=True)
class QuestionResult:
    id: str
    rank: int | None  # 1-based rank of the first correct chunk, None if absent
    found: int  # gold risks present in the top 5 chunks
    gold: int


@dataclass(frozen=True)
class Metrics:
    n: int
    hit: dict[int, float]
    recall_at_5: float
    mrr: float
    misses: list[str]  # ids of questions with no correct chunk in the results


def score_question(question: dict, hits: Sequence[Hit]) -> QuestionResult:
    gold = {(g["accession"], g["idx"]) for g in question["gold"]}
    rank = next((i for i, h in enumerate(hits, start=1) if (h.accession, h.risk_idx) in gold), None)
    top5 = {(h.accession, h.risk_idx) for h in hits[:5]}
    return QuestionResult(question["id"], rank, len(gold & top5), len(gold))


def evaluate_retrieval(questions: Sequence[dict], search: Callable[[dict], Sequence[Hit]]) -> Metrics:
    results = [score_question(q, search(q)) for q in questions]
    n = len(results)
    if n == 0:
        raise ValueError("no questions to evaluate")
    return Metrics(
        n=n,
        hit={k: sum(r.rank is not None and r.rank <= k for r in results) / n for k in KS},
        recall_at_5=sum(r.found / r.gold for r in results) / n,
        mrr=sum(1 / r.rank for r in results if r.rank) / n,
        misses=[r.id for r in results if r.rank is None],
    )

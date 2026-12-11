"""Score retrieval against questions with known answers.

For each question the key lists the risks that should be found, as
(accession, risk index) pairs. A search returns ranked chunks, and several
chunks can belong to one long risk. Scoring is at the **risk** level: the
ranked chunks are first collapsed to distinct risks (a risk sits where its
best chunk sat), so splitting a risk into more chunks cannot push other risks
out of the top k, and a size comparison is fair. Reported:

- hit@k:    share of questions with at least one gold risk in the top k risks.
- recall@5: average share of a question's gold risks found in the top 5 risks.
- MRR:      mean of 1/rank of the first correct risk (0 if none in the results).

`compare` puts two runs side by side question by question, because two averages
on a small question set can differ by chance: it counts the questions each run
wins alone, runs an exact sign test on those, and bootstraps an interval for the
difference.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Sequence

from .retrieve import Hit

KS = (1, 3, 5)
CONTEXT_K = 4  # passages the model reads by default (ask / chat use k = 4)


def _squash(text: str) -> str:
    return " ".join(text.split()).lower()


@dataclass(frozen=True)
class QuestionResult:
    id: str
    rank: int | None  # 1-based rank of the first correct risk, None if absent
    found: int  # gold risks present in the top 5 risks
    gold: int
    group: str = ""  # optional label such as "early" / "late", for breakdowns
    covered: bool | None = None  # is the exact answer sentence inside the passages the model would read? None if unknown


@dataclass(frozen=True)
class Metrics:
    n: int
    hit: dict[int, float]
    recall_at_5: float
    mrr: float
    misses: list[str]  # ids of questions with no correct risk in the results
    results: tuple[QuestionResult, ...] = ()
    covered: float | None = None  # share of questions whose answer sentence is in the top CONTEXT_K passages


def collapse_to_risks(hits: Sequence[Hit]) -> list[tuple[str, int]]:
    """Distinct (accession, risk index) in rank order; a risk ranks where its best chunk did."""
    seen: set[tuple[str, int]] = set()
    out: list[tuple[str, int]] = []
    for h in hits:
        key = (h.accession, h.risk_idx)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def score_question(question: dict, hits: Sequence[Hit], *, by_risk: bool = True) -> QuestionResult:
    gold = {(g["accession"], g["idx"]) for g in question["gold"]}
    ranked = collapse_to_risks(hits) if by_risk else [(h.accession, h.risk_idx) for h in hits]
    rank = next((i for i, key in enumerate(ranked, start=1) if key in gold), None)
    answer = question.get("answer_text")
    covered = None if not answer else any(_squash(answer) in _squash(h.text) for h in hits[:CONTEXT_K])
    return QuestionResult(question["id"], rank, len(gold & set(ranked[:5])), len(gold), question.get("group", ""), covered)


def summarise(results: Sequence[QuestionResult]) -> Metrics:
    n = len(results)
    if n == 0:
        raise ValueError("no questions to evaluate")
    return Metrics(
        n=n,
        hit={k: sum(r.rank is not None and r.rank <= k for r in results) / n for k in KS},
        recall_at_5=sum(r.found / r.gold for r in results) / n,
        mrr=sum(1 / r.rank for r in results if r.rank) / n,
        misses=[r.id for r in results if r.rank is None],
        results=tuple(results),
        covered=(sum(r.covered for r in known) / len(known)) if (known := [r for r in results if r.covered is not None]) else None,
    )


def evaluate_retrieval(
    questions: Sequence[dict], search: Callable[[dict], Sequence[Hit]], *, by_risk: bool = True
) -> Metrics:
    return summarise([score_question(q, search(q), by_risk=by_risk) for q in questions])


def by_group(metrics: Metrics) -> dict[str, Metrics]:
    """Metrics per question group (e.g. where in the risk the answer sits)."""
    groups: dict[str, list[QuestionResult]] = {}
    for r in metrics.results:
        groups.setdefault(r.group or "all", []).append(r)
    return {g: summarise(rs) for g, rs in sorted(groups.items())}


@dataclass(frozen=True)
class Comparison:
    n: int
    a_only: int  # questions a hit at rank 1 and b did not
    b_only: int
    p_value: float  # exact two-sided sign test on the a_only / b_only counts
    diff: float  # mean(a hit@1) - mean(b hit@1)
    diff_low: float  # bootstrap 95% interval for diff
    diff_high: float
    mrr_diff: float
    mrr_low: float
    mrr_high: float


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial test of wins vs losses with p = 0.5 (ties are left out)."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _percentile(sorted_values: list[float], q: float) -> float:
    return sorted_values[min(len(sorted_values) - 1, max(0, int(q * len(sorted_values))))]


def compare(a: Metrics, b: Metrics, *, resamples: int = 2000, seed: int = 0) -> Comparison:
    """Paired comparison of two runs over the same questions (matched by id)."""
    by_id = {r.id: r for r in b.results}
    pairs = [(r, by_id[r.id]) for r in a.results if r.id in by_id]
    if not pairs:
        raise ValueError("the two runs share no questions")
    hit1 = [(1.0 if x.rank == 1 else 0.0, 1.0 if y.rank == 1 else 0.0) for x, y in pairs]
    rr = [((1 / x.rank) if x.rank else 0.0, (1 / y.rank) if y.rank else 0.0) for x, y in pairs]
    a_only = sum(1 for p, q in hit1 if p > q)
    b_only = sum(1 for p, q in hit1 if q > p)
    rng = random.Random(seed)
    n = len(pairs)
    hit_diffs: list[float] = []
    mrr_diffs: list[float] = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        hit_diffs.append(sum(hit1[i][0] - hit1[i][1] for i in idx) / n)
        mrr_diffs.append(sum(rr[i][0] - rr[i][1] for i in idx) / n)
    hit_diffs.sort()
    mrr_diffs.sort()
    return Comparison(
        n=n, a_only=a_only, b_only=b_only, p_value=sign_test(a_only, b_only),
        diff=sum(p - q for p, q in hit1) / n,
        diff_low=_percentile(hit_diffs, 0.025), diff_high=_percentile(hit_diffs, 0.975),
        mrr_diff=sum(p - q for p, q in rr) / n,
        mrr_low=_percentile(mrr_diffs, 0.025), mrr_high=_percentile(mrr_diffs, 0.975),
    )


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion such as hit@1 on n questions."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def format_report(rows: Sequence[tuple[str, Metrics]], *, baseline: str | None = None) -> str:
    """A table of every run, each run's difference from the baseline with its interval, and a breakdown by group."""
    show_cover = any(m.covered is not None for _, m in rows)
    lines = [f"{'setup':34} {'hit@1':>6} {'95% range':>13} {'hit@3':>6} {'hit@5':>6} {'recall@5':>9} {'MRR':>6}"
             + (f" {'in-ctx@4':>8}" if show_cover else "") + "  misses"]
    for label, m in rows:
        low, high = wilson_interval(round(m.hit[1] * m.n), m.n)
        cover = (f" {m.covered:8.2f}" if m.covered is not None else f" {'-':>8}") if show_cover else ""
        lines.append(
            f"{label:34} {m.hit[1]:6.2f} {low:6.2f}-{high:4.2f} {m.hit[3]:6.2f} {m.hit[5]:6.2f} {m.recall_at_5:9.2f} {m.mrr:6.2f}{cover}  {len(m.misses)}"
        )
    base = next((m for label, m in rows if label == baseline), rows[0][1] if rows else None)
    base_label = baseline if baseline and any(label == baseline for label, _ in rows) else (rows[0][0] if rows else "")
    if base is not None and len(rows) > 1:
        lines += ["", f"against '{base_label}' (same questions, paired; hit@1 difference with a bootstrap 95% range;",
                  "'wins' = questions only that setup got right at rank 1; p is an exact sign test):"]
        for label, m in rows:
            if label == base_label:
                continue
            c = compare(m, base)
            lines.append(
                f"  {label:32} {c.diff:+.3f} ({c.diff_low:+.3f} to {c.diff_high:+.3f})  wins {c.a_only} vs {c.b_only}  p={c.p_value:.3f}"
                f"  MRR {c.mrr_diff:+.3f}"
            )
    groups = {label: by_group(m) for label, m in rows}
    names = sorted({g for gs in groups.values() for g in gs})
    if len(names) > 1:
        lines += ["", "by question group (hit@1 / recall@5 / questions):"]
        for label, gs in groups.items():
            parts = [f"{g} {gs[g].hit[1]:.2f}/{gs[g].recall_at_5:.2f}/{gs[g].n}"
                     + (f" ctx {gs[g].covered:.2f}" if gs[g].covered is not None else "") for g in names if g in gs]
            lines.append(f"  {label:32} " + "   ".join(parts))
    return "\n".join(lines)

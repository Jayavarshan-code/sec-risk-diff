"""Score whole answers: not just "was the right passage retrieved" but "did the system answer
correctly, with verified quotes, and decline what it cannot answer?"

A case passes on facts the code can check:
* answer    not refused, at least one verified quote, and a must_mention phrase inside a verified quote.
* multi     verified quotes from at least `min_companies` different companies.
* refuse    the system declined, or produced no verified claim. A confident verified claim here would
            be a fabrication, so it fails.
* sequence  every turn is scored like an answer; turns marked expect_rewrite must have been rewritten.

What it cannot check is whether an answer is a *good summary*; the quote check only proves the
quotes are real. That part still needs a person.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Callable

from . import ask as asking


@dataclass
class CaseResult:
    id: str
    kind: str
    passed: bool
    status: str
    claims: int = 0
    verified: int = 0
    seconds: float = 0.0
    detail: str = ""
    turns: list["CaseResult"] = field(default_factory=list)


def _verified_quotes(answer: asking.Answer) -> list[str]:
    return [c.quote for c in answer.claims if c.verified]


def _has_phrase(texts: list[str], phrases: list[str]) -> bool:
    low = [" ".join(t.lower().split()) for t in texts]
    return any(" ".join(p.lower().split()) in t for p in phrases for t in low)


def score_answer(case: dict, answer: asking.Answer, seconds: float, *, rewritten: bool = False,
                 ciks_of: Callable[[asking.Answer], set[str]] | None = None) -> CaseResult:
    claims = len(answer.claims)
    verified = sum(c.verified for c in answer.claims)
    base = dict(id=case["id"], kind=case["kind"], status=answer.status, claims=claims, verified=verified, seconds=seconds)
    kind = case["kind"]
    if answer.status == asking.ERROR:
        return CaseResult(passed=False, detail=f"error: {answer.error}", **base)
    if kind == "refuse":
        declined = answer.status == asking.REFUSED or verified == 0
        return CaseResult(passed=declined, detail="" if declined else "gave a verified-looking answer to an unanswerable question", **base)
    if answer.status == asking.REFUSED:
        return CaseResult(passed=False, detail="refused a question the filings answer", **base)
    if verified == 0:
        return CaseResult(passed=False, detail="no quote could be verified", **base)
    if kind == "multi":
        ciks = ciks_of(answer) if ciks_of else set()
        need = case.get("min_companies", 2)
        ok = len(ciks) >= need
        return CaseResult(passed=ok, detail="" if ok else f"verified quotes from {len(ciks)} company, needed {need}", **base)
    phrases = case.get("must_mention") or []
    if phrases and not _has_phrase(_verified_quotes(answer), phrases):
        return CaseResult(passed=False, detail=f"no verified quote mentions {' / '.join(phrases)}", **base)
    if case.get("expect_rewrite") and not rewritten:
        return CaseResult(passed=False, detail="follow-up was not rewritten into a standalone question", **base)
    return CaseResult(passed=True, **base)


@dataclass
class Summary:
    cases: int
    passed: int
    claims: int
    verified: int
    median_seconds: float
    by_kind: dict[str, tuple[int, int]]


def summarise(results: list[CaseResult]) -> Summary:
    flat: list[CaseResult] = []
    for r in results:
        flat.extend(r.turns if r.kind == "sequence" else [r])
    by_kind: dict[str, list[int]] = {}
    for r in results:
        passed, total = by_kind.setdefault(r.kind, [0, 0])[0:2]
        by_kind[r.kind] = [passed + r.passed, total + 1]
    return Summary(
        cases=len(results), passed=sum(r.passed for r in results),
        claims=sum(r.claims for r in flat), verified=sum(r.verified for r in flat),
        median_seconds=statistics.median(r.seconds for r in flat) if flat else 0.0,
        by_kind={k: (v[0], v[1]) for k, v in by_kind.items()},
    )


def format_results(results: list[CaseResult]) -> str:
    lines = []
    for r in results:
        lines.append(f"{'PASS' if r.passed else 'FAIL'}  {r.id:18} {r.kind:9} {r.status:10} {r.verified}/{r.claims} quotes verified  {r.seconds:5.1f}s"
                     + (f"  - {r.detail}" if r.detail else ""))
        for i, t in enumerate(r.turns, start=1):
            lines.append(f"        turn {i}: {'PASS' if t.passed else 'FAIL'} {t.status:10} {t.verified}/{t.claims} verified  {t.seconds:5.1f}s"
                         + (f"  - {t.detail}" if t.detail else ""))
    s = summarise(results)
    lines.append("")
    lines.append(f"{s.passed}/{s.cases} cases passed; {s.verified}/{s.claims} quotes verified; median {s.median_seconds:.1f}s per answer")
    lines.append("by kind: " + ", ".join(f"{k} {p}/{n}" for k, (p, n) in s.by_kind.items()))
    return "\n".join(lines)


def verified_companies(answer: asking.Answer) -> set[str]:
    """CIKs of the companies whose passages hold a verified quote."""
    cik = {h.accession: h.cik for h in answer.sources}
    return {cik[c.accession] for c in answer.claims if c.verified and c.accession in cik}


def run_cases(cases: list[dict], new_session: Callable[[str | None], object], clock: Callable[[], float]) -> list[CaseResult]:
    """`new_session(ticker)` returns a fresh ChatSession; each case starts from an empty conversation."""
    results = []
    for case in cases:
        session = new_session(case.get("ticker"))
        if case["kind"] != "sequence":
            started = clock()
            turn = session.ask(case["question"])
            results.append(score_answer(case, turn.answer, clock() - started, rewritten=turn.rewritten, ciks_of=verified_companies))
            continue
        turns = []
        for t in case["turns"]:
            started = clock()
            turn = session.ask(t["question"])
            turns.append(score_answer({"id": case["id"], "kind": "answer", **t}, turn.answer, clock() - started, rewritten=turn.rewritten))
        failed = [i for i, t in enumerate(turns, start=1) if not t.passed]
        results.append(CaseResult(id=case["id"], kind="sequence", passed=not failed,
                                  status=turns[-1].status if turns else "", claims=sum(t.claims for t in turns),
                                  verified=sum(t.verified for t in turns), seconds=sum(t.seconds for t in turns),
                                  detail=f"turn(s) {', '.join(map(str, failed))} failed" if failed else "", turns=turns))
    return results

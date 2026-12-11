"""Align the risks of two filings of the same company.

Given last year's risks and this year's, decide for every risk whether it is
unchanged, modified, new or removed. This stage is pure code: no LLM. The LLM
only gets to look at what this stage labels modified/new/removed.

Method:
1. Normalise text (quotes, dashes, whitespace, case).
2. Score every old/new pair with TF-IDF cosine over heading + body words.
   IDF is fit on both filings together so boilerplate words weigh little.
3. Match one-to-one, best score first, keeping only pairs at or above
   ``match_min``. Greedy is enough here: risks rarely compete for a partner.
4. A matched pair is ``unchanged`` if its normalised text is identical or
   nearly so, else ``modified``. Unmatched new risks are ``new``; unmatched
   old risks are ``removed``.

Similarity here is lexical. It cannot see that two differently worded risks
mean the same thing; that is what the embedding stage can add later. The
scorer is a plain function so it can be swapped without touching the matcher.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Callable, Sequence

from .segment import Risk

MATCH_MIN = 0.35
# Chosen from a sweep over the 91 hand-labelled pairs (Apple, Microsoft, JPMorgan): 0.98 got 84 right,
# 0.985 got 87 (and 86 when each company was held out in turn). Only 14 of the 91 are "unchanged", so
# treat it as a small improvement, not a tuned constant. A single added word in a long risk still slips under it.
UNCHANGED_MIN_RATIO = 0.985

_QUOTES = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        " ": " ",
    }
)
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

UNCHANGED = "unchanged"
MODIFIED = "modified"
NEW = "new"
REMOVED = "removed"


def normalize(text: str) -> str:
    """Lower-case, straighten quotes/dashes, collapse whitespace."""
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).strip().lower()


def risk_text(risk: Risk) -> str:
    return normalize(f"{risk.heading} {risk.body}")


@dataclass(frozen=True)
class Match:
    label: str  # unchanged | modified | new | removed
    old: Risk | None
    new: Risk | None
    score: float  # similarity of the pair; 0.0 for new/removed
    ratio: float  # exact text similarity of the pair; 0.0 for new/removed


Scorer = Callable[[Sequence[str], Sequence[str]], list[list[float]]]


def tfidf_scores(old: Sequence[str], new: Sequence[str]) -> list[list[float]]:
    """Cosine similarity matrix (rows = old, cols = new) over TF-IDF vectors."""
    docs = [_WORD.findall(t) for t in [*old, *new]]
    n = len(docs)
    df: Counter[str] = Counter()
    for words in docs:
        df.update(set(words))
    idf = {w: math.log((1 + n) / (1 + c)) + 1.0 for w, c in df.items()}

    def vec(words: list[str]) -> tuple[dict[str, float], float]:
        tf = Counter(words)
        v = {w: (1 + math.log(c)) * idf[w] for w, c in tf.items()}
        return v, math.sqrt(sum(x * x for x in v.values()))

    vecs = [vec(w) for w in docs]
    ov, nv = vecs[: len(old)], vecs[len(old) :]
    out: list[list[float]] = []
    for a, an in ov:
        row = []
        for b, bn in nv:
            if an == 0 or bn == 0:
                row.append(0.0)
                continue
            small, large = (a, b) if len(a) <= len(b) else (b, a)
            dot = sum(x * large[w] for w, x in small.items() if w in large)
            row.append(dot / (an * bn))
        out.append(row)
    return out


def align(
    old_risks: Sequence[Risk],
    new_risks: Sequence[Risk],
    *,
    scorer: Scorer = tfidf_scores,
    match_min: float = MATCH_MIN,
    unchanged_min_ratio: float = UNCHANGED_MIN_RATIO,
) -> list[Match]:
    """Label every risk of both filings. Each risk appears in exactly one Match.

    Result order: pairs and new risks in the new filing's order, then removed
    risks in the old filing's order.
    """
    old_t = [risk_text(r) for r in old_risks]
    new_t = [risk_text(r) for r in new_risks]
    scores = scorer(old_t, new_t) if old_t and new_t else []

    candidates = sorted(
        (
            (scores[i][j], i, j)
            for i in range(len(old_t))
            for j in range(len(new_t))
            if scores[i][j] >= match_min
        ),
        key=lambda c: (-c[0], c[1], c[2]),
    )
    new_to_old: dict[int, int] = {}
    used_old: set[int] = set()
    for _, i, j in candidates:
        if i in used_old or j in new_to_old:
            continue
        new_to_old[j] = i
        used_old.add(i)

    matches: list[Match] = []
    for j, risk in enumerate(new_risks):
        if j not in new_to_old:
            matches.append(Match(NEW, None, risk, 0.0, 0.0))
            continue
        i = new_to_old[j]
        ratio = SequenceMatcher(None, old_t[i], new_t[j], autojunk=False).ratio()
        label = UNCHANGED if ratio >= unchanged_min_ratio else MODIFIED
        matches.append(Match(label, old_risks[i], risk, scores[i][j], ratio))
    for i, risk in enumerate(old_risks):
        if i not in used_old:
            matches.append(Match(REMOVED, risk, None, 0.0, 0.0))
    return matches


def summarize(matches: Sequence[Match]) -> dict[str, int]:
    counts = Counter(m.label for m in matches)
    return {k: counts.get(k, 0) for k in (UNCHANGED, MODIFIED, NEW, REMOVED)}

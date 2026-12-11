"""Choose which part of a long risk the model reads, and how many passages fit.

Two problems, both about the prompt having a size limit:

- A modified risk may be 4,000+ characters of which a sentence changed. Cutting its first
  2,500 characters can drop the change. `changed_windows` finds the stretch of the new text
  (and the matching stretch of the old text) that holds the most changed wording.
- A fixed number of passages wastes room on short ones and overflows on long ones.
  `fit_passages` fills a size budget instead.

Every result is an exact slice of the filing text, so quotes still verify and keep their offsets.
"""

from __future__ import annotations

from dataclasses import replace
from difflib import SequenceMatcher
from typing import Sequence

from ..retrieve import Hit

MARGIN = 220  # characters of context kept either side of changed wording
SNAP = 160  # how far to look for a sentence or word edge when trimming
MERGE_GAP = 2 * MARGIN  # changes closer than this are one stretch
CHARS_PER_TOKEN = 4
PASSAGE_OVERHEAD_TOKENS = 25  # the "[n] Company, 10-K for the period ending ... Risk: ..." line


def _snap_start(text: str, pos: int) -> int:
    pos = max(0, pos)
    if pos == 0:
        return 0
    window = text[max(0, pos - SNAP):pos]
    for mark in ("\n", ". "):
        i = window.rfind(mark)
        if i >= 0:
            return pos - len(window) + i + len(mark)
    i = window.rfind(" ")
    return pos - len(window) + i + 1 if i >= 0 else pos


def _snap_end(text: str, pos: int) -> int:
    pos = min(len(text), pos)
    if pos >= len(text):
        return len(text)
    window = text[pos:pos + SNAP]
    j = len(window)
    for mark, keep in (("\n", 0), (". ", 1)):
        i = window.find(mark)
        if i >= 0:
            j = min(j, i + keep)
    if j == len(window):
        i = window.find(" ")
        j = i if i >= 0 else len(window)
    return pos + j


def changed_windows(old: str, new: str, max_chars: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """((start, end) in `new`, (start, end) in `old`): the stretch with the most changed wording, <= max_chars."""
    ops = [op for op in SequenceMatcher(None, old, new, autojunk=False).get_opcodes() if op[0] != "equal"]
    if not ops:
        return (0, min(len(new), max_chars)), (0, min(len(old), max_chars))
    clusters: list[list[int]] = []  # [i1, i2, j1, j2, changed_chars]
    for _, i1, i2, j1, j2 in ops:
        size = max(i2 - i1, j2 - j1)
        if clusters and j1 - clusters[-1][3] <= MERGE_GAP and i1 - clusters[-1][1] <= MERGE_GAP:
            c = clusters[-1]
            c[1], c[3], c[4] = i2, j2, c[4] + size
        else:
            clusters.append([i1, i2, j1, j2, size])
    best, best_score = (0, 0), -1  # the run of consecutive clusters covering the most change within max_chars
    for a in range(len(clusters)):
        for b in range(a, len(clusters)):
            span = max(clusters[b][3] - clusters[a][2], clusters[b][1] - clusters[a][0]) + 2 * MARGIN
            if span > max_chars and b > a:
                break
            score = sum(c[4] for c in clusters[a:b + 1])
            if score > best_score:
                best, best_score = (a, b), score
    first, last = clusters[best[0]], clusters[best[1]]
    ns = _snap_start(new, first[2] - MARGIN)
    ne = min(_snap_end(new, last[3] + MARGIN), ns + max_chars)
    os_ = _snap_start(old, first[0] - MARGIN)
    oe = min(_snap_end(old, last[1] + MARGIN), os_ + max_chars)
    return (ns, ne), (os_, oe)


def passage_tokens(hit: Hit) -> int:
    return len(hit.text) // CHARS_PER_TOKEN + PASSAGE_OVERHEAD_TOKENS


def fit_passages(hits: Sequence[Hit], max_tokens: int) -> list[Hit]:
    """Keep passages in order until the budget is used. The one that crosses the limit is cut to fit
    (still an exact slice) when at least 200 tokens remain; otherwise the list ends there."""
    out: list[Hit] = []
    used = 0
    for h in hits:
        cost = passage_tokens(h)
        if used + cost <= max_tokens:
            out.append(h)
            used += cost
            continue
        room = (max_tokens - used - PASSAGE_OVERHEAD_TOKENS) * CHARS_PER_TOKEN
        if room >= 200 * CHARS_PER_TOKEN:
            out.append(replace(h, end=h.start + room, text=h.text[:room]))
        break
    return out


def overlaps(a: Hit, b: Hit) -> bool:
    return a.accession == b.accession and a.start <= b.end and b.start <= a.end


def merge_hits(a: Hit, b: Hit) -> Hit:
    """One passage covering two overlapping or touching slices of the same filing (still an exact slice)."""
    first, second = (a, b) if a.start <= b.start else (b, a)
    if second.end <= first.end:
        return first
    text = first.text[:second.start - first.start] + second.text
    return replace(first, end=second.end, text=text)

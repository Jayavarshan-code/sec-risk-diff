"""Generate retrieval questions from the filings themselves, with exact gold answers.

Known-item questions: pick a sentence from inside a risk, remove the words that
also appear in the risk's heading (so the heading cannot carry the match), and
ask for it. The gold answer is every risk of that company whose text contains
the sentence, found by exact string match, so no labeller is involved and the
key cannot be wrong about which risk holds the sentence.

What this does and does not test:
- It tests whether retrieval finds the right risk (and so the right chunk) from
  a passage buried inside it. It is the right tool for chunk-size questions,
  because it can aim at the part of a long risk that lies beyond the first chunk
  (group "late") and compare it with the start of a risk (group "early").
- It favours word overlap: the question is the filing's own wording. A reworded,
  human-style question is harder for keyword search than these. Such questions
  need a language model or a person; the hand-written set covers that side.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Sequence

SENTENCE_GAP = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
LATE_FROM = 2400  # characters into a risk; past this a long risk is in its second chunk
MIN_WORDS, MAX_WORDS = 14, 40
MAX_GOLD_PER_FILING = 2  # a sentence found in more risks than this of one filing is boilerplate
FURNITURE = re.compile(r"table of contents|form 10-k|page \d+|\d{4} form", re.I)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def candidate_sentences(body: str) -> list[tuple[int, str]]:
    """(start offset in body, sentence) for sentences of a useful length."""
    out = []
    position = 0
    for piece in SENTENCE_GAP.split(body):
        start = body.find(piece, position)
        position = start + len(piece) if start >= 0 else position
        words = piece.split()
        if MIN_WORDS <= len(words) <= MAX_WORDS and not FURNITURE.search(piece) and start >= 0:
            out.append((start, piece.strip()))
    return out


def strip_heading_words(sentence: str, heading: str) -> str:
    banned = {w.lower() for w in WORD.findall(heading) if len(w) > 3}
    kept = [w for w in sentence.split() if re.sub(r"[^A-Za-z'-]", "", w).lower() not in banned]
    return " ".join(kept)


def make_questions(rows: Sequence[dict], *, early: int = 4, late: int = 2, seed: int = 7) -> list[dict]:
    """rows: one dict per risk with cik, accession, idx, heading, body, newest (True for the newest filing).

    Per company: `early` questions from sentences in the first part of a risk and `late`
    from sentences far into long risks, all taken from the newest filing.
    """
    rng = random.Random(seed)
    by_company: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_company[row["cik"]].append(row)

    questions: list[dict] = []
    for cik in sorted(by_company):
        risks = by_company[cik]
        texts = [(r, _norm(r["body"])) for r in risks]
        newest = [r for r in risks if r["newest"]]
        pools = {"early": [], "late": []}
        for r in newest:
            for start, sentence in candidate_sentences(r["body"]):
                pools["late" if start >= LATE_FROM else "early"].append((r, start, sentence))
        for group, count in (("late", late), ("early", early)):
            pool = pools[group]
            rng.shuffle(pool)
            taken = 0
            used_risks: set[tuple[str, int]] = set()
            for r, start, sentence in pool:
                if taken >= count:
                    break
                if (r["accession"], r["idx"]) in used_risks:
                    continue
                needle = _norm(sentence)
                gold = [(o["accession"], o["idx"]) for o, text in texts if needle in text]
                per_filing: dict[str, int] = defaultdict(int)
                for accession, _ in gold:
                    per_filing[accession] += 1
                if not gold or max(per_filing.values()) > MAX_GOLD_PER_FILING:
                    continue
                question = strip_heading_words(sentence, r["heading"])
                if len(question.split()) < MIN_WORDS // 2:
                    continue
                used_risks.add((r["accession"], r["idx"]))
                taken += 1
                questions.append({
                    "id": f"{cik}-{r['accession'][-6:]}-{r['idx']}-{start}",
                    "question": question,
                    "answer_text": sentence,
                    "cik": cik,
                    "gold": [{"accession": a, "idx": i} for a, i in sorted(gold)],
                    "group": group,
                    "source": "synthetic-sentence",
                    "risk_chars": len(r["body"]),
                })
    return questions

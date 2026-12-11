"""Score an analysis report against a hand review.

Three questions, each answered by counting, never by opinion:

* **Quote validity**: of all quotes the model gave, how many are really in the filing?
* **Claim confirmation**: of all changes the model claimed, how many did code confirm
  (quote exists, and an "added" claim is absent from the old text, etc.)? Reports made before
  structured changes existed have none, and are scored on quotes only.
* **Key-change recall**: a reviewer lists phrases from the filing that a good finding for a
  given risk must mention. A phrase counts as found if it appears in one of that finding's quotes
  (``quote_hits``) or anywhere in its summary or change descriptions (``mention_hits``).

It also counts how often a statement the reviewer judged false was repeated.
"""

from __future__ import annotations

import re


class ReviewKeyError(ValueError):
    pass


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')).lower()


def _found(phrase: str, text: str) -> bool:
    """True if any alternative in ``a|b|c`` is in ``text``; very short ones must be whole words."""
    for alt in phrase.split("|"):
        alt = _norm(alt).strip()
        if not alt:
            continue
        pattern = r"\b" + re.escape(alt) + (r"\b" if len(alt) <= 3 else "")
        if re.search(pattern, text):
            return True
    return False


def evaluate_analysis(report: dict, key: dict, new_filing_text: str) -> dict:
    findings = report["findings"]
    by_new = {f["new_index"]: f for f in findings if f.get("new_index") is not None}
    filing = _norm(new_filing_text)
    items = key["items"]

    for item in items:  # a review phrase that is not in the filing would make recall meaningless
        for phrase in item["must_mention"]:
            if not _found(phrase, filing):
                raise ReviewKeyError(f"review phrase {phrase!r} (risk {item['new_index']}) is not in the filing")

    quotes = [e for f in findings for e in f.get("evidence", [])]
    changes = [c for f in findings for c in f.get("changes", [])]
    status: dict[str, int] = {}
    for f in findings:
        status[f["status"]] = status.get(f["status"], 0) + 1

    quote_hits = mention_hits = total = 0
    misses = []
    for item in items:
        f = by_new.get(item["new_index"])
        for phrase in item["must_mention"]:
            total += 1
            if f is None:
                misses.append((item["new_index"], phrase, "no finding"))
                continue
            in_quote = any(_found(phrase, _norm(e["quote"])) for e in f.get("evidence", []) if e["verified"])
            prose = " ".join([f.get("summary", "")] + [c.get("description", "") for c in f.get("changes", [])])
            in_prose = _found(phrase, _norm(prose))
            quote_hits += in_quote
            mention_hits += in_quote or in_prose
            if not (in_quote or in_prose):
                misses.append((item["new_index"], phrase, "not mentioned"))

    false_total = false_repeated = 0
    for item in items:
        for claim in item.get("false_claims", []):
            false_total += 1
            f = by_new.get(item["new_index"])
            if f is None:
                continue
            prose = " ".join([f.get("summary", "")] + [c.get("description", "") for c in f.get("changes", [])])
            false_repeated += _norm(claim) in _norm(prose)

    mislabelled = sum(
        1 for f in findings if f.get("label") == "modified"
        and re.search(r"\bnew risks?\b", _norm(" ".join([f.get("summary", "")] + [c.get("description", "") for c in f.get("changes", [])])))
    )
    return {
        "mislabelled_new_risk": mislabelled,
        "modified": sum(f.get("label") == "modified" for f in findings),
        "findings": len(findings),
        "status": status,
        "quotes": len(quotes),
        "quotes_verified": sum(e["verified"] for e in quotes),
        "claims": len(changes),
        "claims_confirmed": sum(c["status"] == "verified" for c in changes),
        "key_phrases": total,
        "quote_hits": quote_hits,
        "mention_hits": mention_hits,
        "false_claims_checked": false_total,
        "false_claims_repeated": false_repeated,
        "misses": misses,
    }


def candidate_ranks(key: dict, candidates_by_new_index: dict[int, list], filing_text: str) -> dict:
    """Where, among the candidates shown to the model, does each reviewed key change rank?

    No model is involved: this tests the code's ranking alone. A phrase is "present" at rank r if
    candidate r's sentences contain it. Rank 1 is the first candidate the model sees.
    """
    filing = _norm(filing_text)
    rows = []
    for item in key["items"]:
        for phrase in item["must_mention"]:
            if not _found(phrase, filing):
                raise ReviewKeyError(f"review phrase {phrase!r} (risk {item['new_index']}) is not in the filing")
            cands = candidates_by_new_index.get(item["new_index"], [])
            rank = next((i for i, c in enumerate(cands, 1) if _found(phrase, _norm(c.old_sentence + " " + c.new_sentence))), None)
            rows.append({"new_index": item["new_index"], "phrase": phrase, "rank": rank, "candidates": len(cands)})
    ranked = [r["rank"] for r in rows if r["rank"] is not None]
    return {
        "rows": rows,
        "total": len(rows),
        "absent": sum(r["rank"] is None for r in rows),
        "top1": sum(1 for r in ranked if r <= 1),
        "top3": sum(1 for r in ranked if r <= 3),
        "top5": sum(1 for r in ranked if r <= 5),
        "mean_rank": sum(ranked) / len(ranked) if ranked else None,
    }


def format_ranks(r: dict) -> str:
    lines = [f"key changes: {r['total']}  in top 1: {r['top1']}  top 3: {r['top3']}  top 5: {r['top5']}  "
             f"never a candidate: {r['absent']}  mean rank: " + (f"{r['mean_rank']:.1f}" if r["mean_rank"] is not None else "n/a")]
    for row in r["rows"]:
        lines.append(f"  risk {row['new_index']:>2}  {row['phrase'][:28]!r:<32} rank {row['rank'] or '-'} of {row['candidates']}")
    return "\n".join(lines)


def format_result(r: dict) -> str:
    def pct(a, b):
        return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "n/a (none)"

    lines = [
        f"findings: {r['findings']}  " + ", ".join(f"{n} {k}" for k, n in sorted(r["status"].items())),
        f"quote validity       {pct(r['quotes_verified'], r['quotes'])}",
        f"claims confirmed     {pct(r['claims_confirmed'], r['claims'])}",
        f"key changes, quoted  {pct(r['quote_hits'], r['key_phrases'])}",
        f"key changes, any     {pct(r['mention_hits'], r['key_phrases'])}",
        f"known false claims repeated: {r['false_claims_repeated']} of {r['false_claims_checked']}",
        f"modified risks described as a 'new risk': {r['mislabelled_new_risk']} of {r['modified']}",
    ]
    for idx, phrase, why in r["misses"]:
        lines.append(f"  missed: risk {idx}: {phrase!r} ({why})")
    return "\n".join(lines)

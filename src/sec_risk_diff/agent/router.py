"""Decide what kind of question this is, with plain rules.

Rules, not a model: they cost nothing, never fail to answer, and their decision is
easy to read in the trace. A model fallback can be added if the evaluation shows
questions the rules route badly.

Intents:
- smalltalk:      thanks, hello (a fixed reply)
- filings_info:   what is loaded (answered from the database)
- compare_years:  what changed for ONE company between its two latest filings
- compare_multi: what changed, with two or more companies named
- cross_company:  two or more companies named, no change words
- clarify:        a question about change with no company named and no topic: ask which company
- lookup:         everything else about the filings
- unknown_company: asks what a company we do not hold says (refused, never answered from others)
- refuse:         empty, or too long to be a question
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..chat import MAX_QUESTION_CHARS, SMALLTALK
from ..search import mentioned_companies, unknown_subject

SMALLTALK_INTENT, FILINGS_INFO, COMPARE_YEARS, COMPARE_MULTI, CROSS_COMPANY, CLARIFY, LOOKUP, REFUSE, UNKNOWN_COMPANY = (
    "smalltalk", "filings_info", "compare_years", "compare_multi", "cross_company", "clarify", "lookup", "refuse", "unknown_company")

_INFO = re.compile(
    r"\b(?:which|what)\s+(?:filings?|companies|10-?ks?|years|tickers)\b|\bdo you have\b|\bhow many\s+(?:filings?|companies)\b"
    r"|\blist\s+(?:the\s+|all\s+)?(?:filings?|companies)\b|\bwhat(?:'s| is)\s+(?:loaded|available|covered)\b", re.I)
_CHANGE = re.compile(
    r"\b(?:chang\w*|new risks?|newly|added|adds?|removed|dropped|differ\w*|year[- ]over[- ]year|since last year|"
    r"(?:compared|compare)\s+(?:to|with)\s+(?:last|the previous|the prior|previous|prior)|(?:vs\.?|versus)\s+last year|"
    r"what(?:'s| is) new|evolv\w*|updated?)\b", re.I)


_FILLER = {
    "what", "which", "how", "did", "does", "do", "has", "have", "had", "in", "the", "this", "last", "year", "years", "risk", "risks",
    "factor", "factors", "overall", "anything", "over", "since", "any", "are", "there", "were", "was", "is", "a", "an", "of", "to", "from",
    "and", "for", "filing", "filings", "k", "company", "companies", "their", "its", "it", "they", "about", "between", "year-over-year",
    "latest", "recent", "recently", "previous", "prior", "compared", "with", "all", "me", "tell", "show", "new", "newest", "annual", "report",
}


def is_generic_change(question: str) -> bool:
    """True when the question is only about change in general ("what changed overall"), with no topic to search for."""
    rest = _CHANGE.sub(" ", question.lower())
    words = [w for w in re.findall(r"[a-z][a-z'-]*", rest) if w not in _FILLER]
    return len(words) == 0


@dataclass(frozen=True)
class Route:
    intent: str
    ciks: tuple[str, ...] = ()
    reason: str = ""


def route(question: str, companies: list[tuple], default_cik: str | None = None) -> Route:
    """`companies` is (cik, ticker, name) rows; `default_cik` is the company the session is limited to."""
    q = " ".join(question.split())
    if not q:
        return Route(REFUSE, reason="the question is empty")
    if len(q) > MAX_QUESTION_CHARS:
        return Route(REFUSE, reason=f"the question is longer than {MAX_QUESTION_CHARS} characters")
    if q.lower().strip(" .!?") in SMALLTALK:
        return Route(SMALLTALK_INTENT, reason="small talk")
    if _INFO.search(q):
        return Route(FILINGS_INFO, reason="asks what is loaded")
    named = tuple(mentioned_companies(q, companies))
    if not named and not default_cik and (missing := unknown_subject(q, companies)):
        return Route(UNKNOWN_COMPANY, reason=missing)
    ciks = named or ((default_cik,) if default_cik else ())
    if len(named) >= 2 and _CHANGE.search(q):
        return Route(COMPARE_MULTI, named, f"asks what changed, {len(named)} companies named")
    if len(named) >= 2:
        return Route(CROSS_COMPANY, named, f"{len(named)} companies named")
    if _CHANGE.search(q) and len(ciks) == 1:
        return Route(COMPARE_YEARS, ciks, "asks what changed, one company")
    if _CHANGE.search(q) and not ciks and is_generic_change(q):
        return Route(CLARIFY, reason="asks what changed but names no company and no topic")
    if _CHANGE.search(q):
        return Route(LOOKUP, ciks, "asks about change on a topic with no single company; answered from search")
    return Route(LOOKUP, ciks, "a question about the filings")

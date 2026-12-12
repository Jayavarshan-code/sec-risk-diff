"""Second look at risks labelled "unchanged" although their text is not identical.

`align` calls a pair unchanged when its text is at least 98.5% alike. In a long risk that
lets a short real addition through ("... and in the Middle East"). A word-count rule did not help
(see docs/ANALYSIS_QUALITY.md), so a model may judge these pairs, under the project's rule:

  code    finds every edit exactly (word-level), and verifies the model's evidence;
  model   only says whether an edit changes the meaning, and quotes the words that do.

A pair is relabelled "modified" only when the model calls an edit substantive AND its quote is
found word for word in the new text AND the quote overlaps a real edit. Anything else leaves the
label as it was, so a model that is wrong, silent or inventive can never create a change.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Sequence

from .align import MODIFIED, UNCHANGED, Match
from .llm import LLM, LLMError
from .verify import verify_quote

CONTEXT_WORDS = 8
MAX_EDITS = 12  # edits shown to the model; beyond this the pair is plainly different anyway

SYSTEM = (
    "You compare two versions of one risk factor from a company's annual report. You are given the edits only. "
    "An edit is SUBSTANTIVE if it adds, removes or changes a fact, a scope, a condition, a number, a party or a "
    "consequence. It is COSMETIC if it is punctuation, formatting, spelling, a number format, or a change of wording "
    "with the same meaning. Reply with JSON only: "
    '{"substantive": true or false, "quote": "the changed or added words, copied exactly from the NEW text with a few '
    'neighbouring words (empty if cosmetic)", "reason": "one sentence"}. Never invent words that are not in the NEW text.'
)


@dataclass(frozen=True)
class Edit:
    kind: str  # insert | delete | replace
    old: str
    new: str
    new_start: int  # offset of the edit in the new risk text (where the new words begin, or would begin)
    new_end: int
    before: str  # a few words of context
    after: str


@dataclass(frozen=True)
class Verdict:
    label: str  # the label to use: unchanged (kept) or modified
    substantive: bool | None  # what the model said; None if it gave no usable answer
    quote: str
    reason: str
    verified: bool  # the quote was found in the new text at a real edit


def _raw(risk) -> str:
    """The risk's real text (heading and body, original case): quotes are verified against this, never a normalised copy."""
    return f"{risk.heading}\n{risk.body}"


def _tokens(text: str) -> list[re.Match]:
    return list(re.finditer(r"\S+", text))


def _key(word: str) -> str:
    return re.sub(r"[^\w$%.-]", "", word.lower())


def word_edits(old: str, new: str) -> list[Edit]:
    """Every word-level difference between two texts, with offsets in `new`."""
    a, b = _tokens(old), _tokens(new)
    ops = SequenceMatcher(None, [_key(t.group()) for t in a], [_key(t.group()) for t in b], autojunk=False).get_opcodes()
    edits = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        start = b[j1].start() if j1 < len(b) else len(new)
        end = b[j2 - 1].end() if j2 > j1 else start
        edits.append(Edit(
            {"insert": "insert", "delete": "delete"}.get(tag, "replace"),
            " ".join(t.group() for t in a[i1:i2]), " ".join(t.group() for t in b[j1:j2]), start, end,
            " ".join(t.group() for t in b[max(0, j1 - CONTEXT_WORDS):j1]),
            " ".join(t.group() for t in b[j2:j2 + CONTEXT_WORDS])))
    return edits


def candidates(matches: Sequence[Match]) -> list[Match]:
    """Pairs called unchanged whose text is not identical: the only ones worth a second look."""
    return [m for m in matches if m.label == UNCHANGED and m.old and m.new and m.ratio < 1.0]


def build_prompt(edits: Sequence[Edit]) -> str:
    lines = []
    for n, e in enumerate(edits[:MAX_EDITS], start=1):
        lines.append(f"Edit {n} ({e.kind}): ...{e.before} [OLD: {e.old or '(nothing)'}] [NEW: {e.new or '(nothing)'}] {e.after}...")
    return "\n".join(lines)


def judge_pair(match: Match, llm: LLM) -> Verdict:
    """The label for one pair after the model's second look (see the module docstring)."""
    old, new = _raw(match.old), _raw(match.new)
    edits = word_edits(old, new)
    if not edits:
        return Verdict(UNCHANGED, None, "", "no word-level difference", False)
    try:
        raw = llm.complete(SYSTEM, build_prompt(edits))
        data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        substantive, quote, reason = data.get("substantive"), str(data.get("quote") or ""), str(data.get("reason") or "")
    except (LLMError, ValueError, AttributeError):
        return Verdict(UNCHANGED, None, "", "no usable answer from the model", False)
    if substantive is not True:
        return Verdict(UNCHANGED, False if substantive is False else None, quote, reason, False)
    check = verify_quote(quote, new, 0, len(new), min_chars=1)
    at_edit = check.verified and any(check.start < e.new_end + 1 and e.new_start - 1 < check.end for e in edits)
    return Verdict(MODIFIED if at_edit else UNCHANGED, True, quote, reason, bool(at_edit))

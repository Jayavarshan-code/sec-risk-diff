"""Explain each changed risk, and keep only what can be checked.

For every risk that alignment labelled modified, new or removed, one model
call produces a summary, a significance rating and quoted evidence. Code then
verifies every quote against the filing (see verify.py). A finding is only
``verified`` if each of its quotes was found, word for word, inside the risk
it is attributed to, and every finding records which model produced it.

Division of labour: code decides *what changed* (alignment, and the exact
inserted/deleted passages, which are handed to the model); the model only
judges *why it matters*; code decides whether the model's evidence is real.
Unchanged risks never reach the model.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

from .align import MODIFIED, NEW, REMOVED, Match
from .llm import LLM, LLMError
from .verify import verify_quote

MAX_RISK_CHARS = 12000  # per side, to stay inside the model's context window
MAX_DIFF_SPANS = 12
MAX_SPAN_CHARS = 300
SIGNIFICANCE = ("low", "medium", "high")

VERIFIED = "verified"  # at least one quote, and every quote checked out
PARTIAL = "partial"  # some quotes checked out, some did not
UNVERIFIED = "unverified"  # no quote checked out (or none were given)
ERROR = "error"  # the model failed or its reply was unusable

SYSTEM_PROMPT = """You compare how a company describes one risk in two consecutive annual reports (10-K Item 1A).
You are told whether the risk is MODIFIED, NEW or REMOVED. Explain what changed and whether an investor should care.

Reply with one JSON object and nothing else:
{"summary": "<one or two plain sentences on what changed>",
 "significance": "low" | "medium" | "high",
 "evidence": [{"side": "old" | "new", "quote": "<exact words copied from that report>"}]}

Rules:
- Every quote must be copied exactly, character for character, from the text of the side you name. Never paraphrase, never shorten with "...", never combine two passages.
- Each quote should be a complete clause or sentence of at least 8 words.
- For MODIFIED give at least one quote from the new text showing what is new or different, and one from the old text if wording was removed or replaced.
- For NEW quote only from the new text. For REMOVED quote only from the old text.
- Rate significance "high" only for a new exposure, a removed protection, or a change that alters the size or likelihood of harm. Rewording and trimming is "low".
- Say only what the text supports. If the change is only wording, say so."""


@dataclass
class Evidence:
    side: str
    quote: str
    verified: bool
    start: int | None = None  # span in the filing's canonical text, when verified
    end: int | None = None
    reason: str = ""


@dataclass
class Finding:
    label: str
    old_index: int | None
    new_index: int | None
    heading: str
    status: str
    model: str
    summary: str = ""
    significance: str | None = None
    evidence: list[Evidence] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def changed_passages(old_text: str, new_text: str) -> list[tuple[str, str]]:
    """Word-level edits between two texts as (removed, added) passages."""
    a, b = old_text.split(), new_text.split()
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    spans = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        spans.append((" ".join(a[i1:i2])[:MAX_SPAN_CHARS], " ".join(b[j1:j2])[:MAX_SPAN_CHARS]))
    return spans


def build_prompt(match: Match, old_text: str, new_text: str) -> str:
    parts = [f"Label: {match.label.upper()}"]
    risk = match.new or match.old
    parts.append(f"Risk heading: {risk.heading}")
    if match.label == MODIFIED:
        spans = changed_passages(old_text, new_text)
        # Longest edits first: tiny word swaps rarely carry the story.
        spans = sorted(spans, key=lambda s: -(len(s[0]) + len(s[1])))[:MAX_DIFF_SPANS]
        lines = []
        for removed, added in spans:
            if removed and added:
                lines.append(f'- replaced "{removed}" with "{added}"')
            elif added:
                lines.append(f'- added "{added}"')
            else:
                lines.append(f'- removed "{removed}"')
        parts.append("Edits found by a program (largest first):\n" + "\n".join(lines))
    if match.label in (MODIFIED, REMOVED):
        parts.append("OLD REPORT TEXT:\n" + old_text[:MAX_RISK_CHARS])
    if match.label in (MODIFIED, NEW):
        parts.append("NEW REPORT TEXT:\n" + new_text[:MAX_RISK_CHARS])
    return "\n\n".join(parts)


def _parse_reply(reply: str) -> dict:
    text = reply.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    if not isinstance(data.get("summary"), str) or not data["summary"].strip():
        raise ValueError("reply has no summary")
    evidence = data.get("evidence", [])
    if not isinstance(evidence, list):
        raise ValueError("evidence is not a list")
    return data


def analyze_match(
    match: Match,
    *,
    old_filing_text: str | None,
    new_filing_text: str | None,
    llm: LLM,
) -> Finding:
    """Explain one changed risk. Raises ValueError for an unchanged risk."""
    if match.label not in (MODIFIED, NEW, REMOVED):
        raise ValueError(f"only changed risks are analysed, not '{match.label}'")
    risk = match.new or match.old
    base = dict(
        label=match.label,
        old_index=match.old.index if match.old else None,
        new_index=match.new.index if match.new else None,
        heading=risk.heading,
        model=llm.name,
    )
    old_text = old_filing_text[match.old.start:match.old.end] if match.old else ""
    new_text = new_filing_text[match.new.start:match.new.end] if match.new else ""

    try:
        reply = llm.complete(SYSTEM_PROMPT, build_prompt(match, old_text, new_text))
        data = _parse_reply(reply)
    except LLMError as exc:
        return Finding(status=ERROR, error=str(exc), **base)
    except (ValueError, json.JSONDecodeError) as exc:
        return Finding(status=ERROR, error=f"unusable model reply: {exc}", **base)

    significance = data.get("significance")
    significance = significance.lower().strip() if isinstance(significance, str) else None
    if significance not in SIGNIFICANCE:
        significance = None

    allowed_sides = {MODIFIED: {"old", "new"}, NEW: {"new"}, REMOVED: {"old"}}[match.label]
    evidence: list[Evidence] = []
    for item in data["evidence"]:
        side = item.get("side") if isinstance(item, dict) else None
        quote = item.get("quote") if isinstance(item, dict) else None
        if not isinstance(quote, str) or side not in ("old", "new"):
            evidence.append(Evidence(str(side), str(quote), False, reason="malformed evidence item"))
            continue
        if side not in allowed_sides:
            evidence.append(Evidence(side, quote, False, reason=f"a {match.label} risk has no '{side}' text"))
            continue
        filing_text, span = (old_filing_text, match.old) if side == "old" else (new_filing_text, match.new)
        check = verify_quote(quote, filing_text, span.start, span.end)
        evidence.append(Evidence(side, quote, check.verified, check.start, check.end, check.reason))

    ok = sum(e.verified for e in evidence)
    status = VERIFIED if evidence and ok == len(evidence) else PARTIAL if ok else UNVERIFIED
    return Finding(
        status=status,
        summary=data["summary"].strip(),
        significance=significance,
        evidence=evidence,
        **base,
    )


def analyze(
    matches: Sequence[Match],
    *,
    old_filing_text: str,
    new_filing_text: str,
    llm: LLM,
    limit: int | None = None,
    on_finding: Callable[[Finding, int, int], None] | None = None,
) -> list[Finding]:
    """Analyse every changed match, in order; unchanged ones are skipped.

    ``on_finding(finding, done, total)`` is called after each risk, so a caller
    can show progress and save partial results: one slow or failed model call
    must never cost the work already done.
    """
    changed = [m for m in matches if m.label in (MODIFIED, NEW, REMOVED)]
    if limit is not None:
        changed = changed[:limit]
    findings: list[Finding] = []
    for m in changed:
        finding = analyze_match(m, old_filing_text=old_filing_text, new_filing_text=new_filing_text, llm=llm)
        findings.append(finding)
        if on_finding:
            on_finding(finding, len(findings), len(changed))
    return findings

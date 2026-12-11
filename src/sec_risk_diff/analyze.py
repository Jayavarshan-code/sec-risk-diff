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

import bisect
import difflib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

from .align import MODIFIED, NEW, REMOVED, Match
from .llm import LLM, LLMError
from .verify import verify_quote

MAX_RISK_CHARS = 12000  # per side, to stay inside the model's context window
MAX_DIFF_SPANS = 15
MAX_SPAN_CHARS = 300
SIGNIFICANCE = ("low", "medium", "high")

VERIFIED = "verified"  # at least one quote, and every quote and claim checked out
PARTIAL = "partial"  # some checked out, some did not
UNVERIFIED = "unverified"  # nothing checked out (or nothing was given)
ERROR = "error"  # the model failed or its reply was unusable

# Which quotes each kind of change must carry (the side of the filing it is taken from).
CHANGE_NEEDS = {
    "changed": ("old", "new"),  # only the program uses this: a rewrite whose meaning it has not judged
    "added": ("new",),
    "removed": ("old",),
    "expanded": ("new",),
    "narrowed": ("old",),
    "strengthened": ("old", "new"),
    "softened": ("old", "new"),
    "reworded": ("old", "new"),
}

MODEL_TYPES = frozenset(CHANGE_NEEDS) - {"changed"}  # what the model may say

ONLY_WORDING_SUMMARY = ("Only standard adverse-effect wording, plurals or punctuation differ; a program found no substantive "
                        "change, so no model was asked.")

SYSTEM_PROMPT = """You compare how a company describes one risk in two consecutive annual reports (10-K Item 1A).
A program has already found the candidate changes and numbered them E1, E2, ... Each shows the exact old and/or new sentence.
Choose the (at most 3) candidates an investor most needs to know about, say what kind of change each is, and rate how much it matters.

Reply with one JSON object and nothing else:
{"summary": "<one or two plain sentences>",
 "significance": "low" | "medium" | "high",
 "changes": [{"id": "E1", "type": "<see below>", "description": "<one plain sentence about this change>"}]}

The type must fit the candidate:
- a candidate marked [new sentence]: type "added" (new content) or "expanded" (the same point, extended)
- a candidate marked [dropped sentence]: type "removed" (content gone) or "narrowed" (the same point, cut back)
- a candidate marked [rewritten sentence]: type "strengthened" (more certain, broader or more serious), "softened" (less so), "expanded", "narrowed", or "reworded" (same meaning, different words)
The type is always one of: added, removed, expanded, narrowed, strengthened, softened, reworded. Never write the marker itself as the type.

Rules:
- Use only the ids you are given. Copy nothing: the program supplies the quotes.
- Put the most important change first. Prefer new exposures, removed protections, possibility turning into fact ("can" to "have led"), new numbers, names, laws, countries and products, and new obligations.
- Do not choose a candidate just to describe rewording, and never describe the standard "materially adversely affect the Company's business" wording.
- In a MODIFIED risk the risk itself already existed. Never call a change "a new risk"; say "a new sentence" or "a new passage". Only a NEW risk is new.
- Use the lengths you are given. Never say a risk was shortened if the new text is longer, or the reverse.
- Rate significance "high" only for a new exposure, a removed protection, or a change that alters the size or likelihood of harm. Rewording and trimming is "low".
- The summary leads with your first change and mentions nothing that is not in your list. For a NEW risk say what it warns about; for a REMOVED risk say what is no longer warned about."""


@dataclass
class Evidence:
    side: str
    quote: str
    verified: bool
    start: int | None = None  # span in the filing's canonical text, when verified
    end: int | None = None
    reason: str = ""


@dataclass
class Change:
    """One claimed change, with whether code could confirm it."""

    type: str
    description: str
    old_quote: str
    new_quote: str
    status: str  # verified | unverified
    reason: str = ""
    candidate: str = ""  # which program candidate (E1...) this change is about
    source: str = "model"  # model | program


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
    changes: list[Change] = field(default_factory=list)
    error: str = ""
    attempts: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


# Words that make up the standard "this could hurt the business" sentence. An edit made only of
# these is boilerplate being trimmed or restored, not a change in what the risk says.
BOILERPLATE_WORDS = frozenset(
    "materially adversely affect affects impact impacts business reputation results operations financial "
    "condition stock price and the of company companys all which can could may would a material negative "
    "on to in or including as well".split()
)
# Short words that change what a sentence claims (possibility vs fact, scope, obligation).
SIGNAL_WORDS = frozenset(
    "can could may might will would have has had led expected continue continues no not never any must "
    "required require requires unable cannot increasingly significantly".split()
)
_NON_WORD = re.compile(r"\W+")
# A figure such as "150 days" or "2026", but not the 19 in "COVID-19" or a part number.
_STANDALONE_NUMBER = re.compile(r"(?<![\w-])\d[\d,.]*%?(?![\w-])")


def _norm_word(word: str) -> str:
    return _NON_WORD.sub("", word.lower())


def is_boilerplate_edit(removed: str, added: str) -> bool:
    """True when an edit consists only of the standard adverse-effect wording (or modal swaps)."""
    words = [_norm_word(w) for w in (removed + " " + added).split()]
    words = [w for w in words if w]
    return bool(words) and all(w in BOILERPLATE_WORDS for w in words)


def _edit_priority(removed: str, added: str) -> int:
    text = removed + " " + added
    if _STANDALONE_NUMBER.search(text):
        return 3
    words = {_norm_word(w) for w in text.split()}
    # A flip is a short swap ("can" -> "have led ..."), or a lone word added or dropped ("not").
    # A whole sentence added or dropped always contains words like "may", so it does not count.
    limit = 12 if removed and added else 3
    shrinks = bool(removed and added and len(added) < len(removed))  # "which can create" -> "creating"
    if words & SIGNAL_WORDS and len(text.split()) <= limit and not shrinks:
        return 2
    return 0


def changed_passages(old_text: str, new_text: str) -> list[tuple[str, str]]:
    """Word-level edits between two texts as (removed, added) passages.

    Words are compared without case or punctuation, so a comma that became a full stop is not an
    edit; the passages returned keep the original spelling.
    """
    a, b = old_text.split(), new_text.split()
    an, bn = [_norm_word(w) for w in a], [_norm_word(w) for w in b]
    sm = difflib.SequenceMatcher(None, an, bn, autojunk=False)
    spans = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        spans.append((" ".join(a[i1:i2])[:MAX_SPAN_CHARS], " ".join(b[j1:j2])[:MAX_SPAN_CHARS]))
    return spans


def select_edits(old_text: str, new_text: str) -> list[tuple[str, str]]:
    """The edits worth showing the model: boilerplate dropped, important short edits first."""
    spans = [s for s in changed_passages(old_text, new_text) if not is_boilerplate_edit(*s)]
    # Priority first (numbers, then possibility-to-fact words), then the biggest edits.
    spans.sort(key=lambda s: (-_edit_priority(*s), -(len(s[0]) + len(s[1]))))
    return spans[:MAX_DIFF_SPANS]


def build_prompt(match: Match, old_text: str, new_text: str) -> str:
    parts = [f"Label: {match.label.upper()}"]
    risk = match.new or match.old
    parts.append(f"Risk heading: {risk.heading}")
    if match.label == MODIFIED:
        direction = "longer" if len(new_text) > len(old_text) else "shorter" if len(new_text) < len(old_text) else "the same length"
        parts.append(f"Length: old text {len(old_text)} characters, new text {len(new_text)} characters (the new text is {direction}).")
        spans = select_edits(old_text, new_text)
        lines = []
        for removed, added in spans:
            if removed and added:
                lines.append(f'- replaced "{removed}" with "{added}"')
            elif added:
                lines.append(f'- added "{added}"')
            else:
                lines.append(f'- removed "{removed}"')
        if lines:
            parts.append("Edits found by a program (most important first; standard adverse-effect wording already filtered out):\n" + "\n".join(lines))
        else:
            parts.append("A program found no edits other than the standard adverse-effect wording and punctuation.")
    if match.label in (MODIFIED, REMOVED):
        parts.append("OLD REPORT TEXT:\n" + old_text[:MAX_RISK_CHARS])
    if match.label in (MODIFIED, NEW):
        parts.append("NEW REPORT TEXT:\n" + new_text[:MAX_RISK_CHARS])
    return "\n\n".join(parts)


# ---- code-chosen candidate changes ------------------------------------------------------------
#
# The model used to find the changes itself from two long texts, and a 4B model does that badly: it
# lists rewordings, leads with boilerplate and misquotes. Instead code finds every real edit, turns
# each into a candidate carrying the exact sentences involved, and the model only chooses which
# matter and says what kind of change each is. Quotes then come from code, so they cannot be wrong.

MAX_CANDIDATES = 8
SUBSTANTIAL_ADDITION = 60  # net characters of new text inside a rewritten sentence
MAX_CHANGES = 5
MAX_SENTENCE_CHARS = 500
MIN_QUOTE_CHARS = 25  # verify.py rejects shorter quotes
_WORD = re.compile(r"\S+")
_BOUNDARY = re.compile(r"(?<=[.;?!])\s+|\n+")

# Which kinds of change fit each kind of candidate edit.
KIND_TYPES = {
    "added": {"added", "expanded"},
    "removed": {"removed", "narrowed"},
    "replaced": {"strengthened", "softened", "reworded", "expanded", "narrowed"},
}


# How a candidate is labelled for the model. Deliberately not the words used for change types,
# so the model cannot copy a label into the "type" field.
KIND_LABEL = {"added": "new sentence", "removed": "dropped sentence", "replaced": "rewritten sentence"}


@dataclass
class Candidate:
    id: str
    kind: str  # added | removed | replaced
    old_sentence: str  # exact text from the old risk ("" when there is none)
    new_sentence: str
    changed: str  # the changed words, for the model's attention
    priority: int
    size: int


def _stem(word: str) -> str:
    w = _norm_word(word)
    for suffix, repl in (("ies", "y"), ("es", ""), ("s", "")):
        if w.endswith(suffix) and len(w) > len(suffix) + 2:
            return w[: -len(suffix)] + repl
    return w


_PAGE_FOOTER = re.compile(r"\b\d{1,3}\s+PART\s+I\s+Item\s+1A\b", re.IGNORECASE)
_BARE_INT = re.compile(r"\d{1,3}")


def is_page_furniture(removed: str, added: str) -> bool:
    """A page footer ("22 PART I Item 1A") or page number that moved when the pagination changed."""
    r, a = _PAGE_FOOTER.sub(" ", removed).split(), _PAGE_FOOTER.sub(" ", added).split()
    if (r, a) == (removed.split(), added.split()):  # no footer inside: only a bare page-number swap counts
        # Pagination shifts a page number by a page or two; a bigger jump ("90" -> "150") is a real figure.
        return (len(r) == 1 and len(a) == 1 and all(_BARE_INT.fullmatch(w) for w in r + a)
                and abs(int(r[0]) - int(a[0])) <= 3)
    return not r and not a


def is_trivial_edit(removed: str, added: str) -> bool:
    """Plural/singular swaps, page furniture, and a single added or dropped word with no signal in it."""
    if is_page_furniture(removed, added):
        return True
    r, a = removed.split(), added.split()
    if r and a and len(r) == len(a) and all(_stem(x) == _stem(y) for x, y in zip(r, a)):
        return True
    words = r + a
    if len(words) == 1:
        w = words[0]
        return not (_norm_word(w) in SIGNAL_WORDS or re.search(r"\d", w) or w[:1].isupper())
    return False


def _sentence_table(text: str) -> tuple[list[int], list[int]]:
    starts, ends, pos = [], [], 0
    for m in _BOUNDARY.finditer(text):
        if m.start() > pos:
            starts.append(pos)
            ends.append(m.start())
        pos = m.end()
    if pos < len(text):
        starts.append(pos)
        ends.append(len(text))
    return starts, ends


def _sentence_span(table: tuple[list[int], list[int]], text: str, a: int, b: int) -> tuple[int, int]:
    """Smallest run of whole sentences covering characters [a, b); widened until quotable."""
    starts, ends = table
    if not starts:
        return 0, len(text)
    i = max(bisect.bisect_right(starts, a) - 1, 0)
    j = max(bisect.bisect_right(starts, max(b - 1, a)) - 1, i)
    while ends[j] - starts[i] < MIN_QUOTE_CHARS and (i > 0 or j < len(starts) - 1):
        if i > 0:
            i -= 1
        else:
            j += 1
    return starts[i], min(ends[j], starts[i] + MAX_SENTENCE_CHARS)


def build_candidates(match: Match, old_text: str, new_text: str) -> list[Candidate]:
    """Every substantive edit of a modified risk (or the opening sentences of a new/removed one)."""
    if match.label != MODIFIED:
        text, kind = (new_text, "added") if match.label == NEW else (old_text, "removed")
        table = _sentence_table(text)
        out = []
        for s, e in zip(*table):
            if e - s >= 60 and len(out) < 10:
                sentence = text[s:min(e, s + MAX_SENTENCE_CHARS)]
                out.append(Candidate(f"E{len(out) + 1}", kind, sentence if kind == "removed" else "",
                                     sentence if kind == "added" else "", "", 0, len(sentence)))
        return out

    aw = [(m.start(), m.end()) for m in _WORD.finditer(old_text)]
    bw = [(m.start(), m.end()) for m in _WORD.finditer(new_text)]
    an = [_norm_word(old_text[s:e]) for s, e in aw]
    bn = [_norm_word(new_text[s:e]) for s, e in bw]
    old_table, new_table = _sentence_table(old_text), _sentence_table(new_text)
    merged: dict[tuple, Candidate] = {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, an, bn, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        removed = old_text[aw[i1][0]:aw[i2 - 1][1]] if i1 < i2 else ""
        added = new_text[bw[j1][0]:bw[j2 - 1][1]] if j1 < j2 else ""
        if is_boilerplate_edit(removed, added) or is_trivial_edit(removed, added):
            continue
        o_span = n_span = None
        if i1 < i2:
            o_span = _sentence_span(old_table, old_text, aw[i1][0], aw[i2 - 1][1])
        if j1 < j2:
            n_span = _sentence_span(new_table, new_text, bw[j1][0], bw[j2 - 1][1])
        # A one-sided edit inside a sentence that exists on both sides is a change to that sentence.
        if o_span and not n_span and j1 > 0 and bw:
            anchor = bw[min(max(j1 - 1, 0), len(bw) - 1)]
            n_ctx = _sentence_span(new_table, new_text, anchor[0], anchor[1])
            if not (o_span[1] - o_span[0] <= len(removed) + 2):  # deletion is part of a longer sentence
                n_span = n_ctx
        if n_span and not o_span and i1 > 0 and aw:
            anchor = aw[min(max(i1 - 1, 0), len(aw) - 1)]
            o_ctx = _sentence_span(old_table, old_text, anchor[0], anchor[1])
            if not (n_span[1] - n_span[0] <= len(added) + 2):  # insertion is part of a longer sentence
                o_span = o_ctx
        old_s = old_text[o_span[0]:o_span[1]] if o_span else ""
        new_s = new_text[n_span[0]:n_span[1]] if n_span else ""
        if not old_s and not new_s:
            continue
        kind = "replaced" if old_s and new_s else "added" if new_s else "removed"
        key = (o_span, n_span)
        pr, sz = _edit_priority(removed, added), len(removed) + len(added)
        if kind in ("added", "removed"):
            pr = max(pr, 1)  # a whole new or dropped sentence outranks routine rewording
        elif len(added) - len(removed) >= SUBSTANTIAL_ADDITION:
            pr = max(pr, 1)  # a rewrite that brings in a lot of net new text is closer to an addition than to rewording
        if key in merged:
            c = merged[key]
            c.priority, c.size = max(c.priority, pr), c.size + sz
            c.changed += f"; {_changed_text(removed, added)}"
        else:
            merged[key] = Candidate("", kind, old_s, new_s, _changed_text(removed, added), pr, sz)
    ranked = sorted(merged.values(), key=lambda c: (-c.priority, -c.size))[:MAX_CANDIDATES]
    for i, c in enumerate(ranked, 1):
        c.id = f"E{i}"
        c.changed = c.changed[:300]
    return ranked


def _changed_text(removed: str, added: str) -> str:
    parts = []
    if removed:
        parts.append(f'dropped "{removed[:150]}"')
    if added:
        parts.append(f'added "{added[:150]}"')
    return " and ".join(parts)


def build_candidate_prompt(match: Match, old_text: str, new_text: str, candidates: list[Candidate]) -> str:
    risk = match.new or match.old
    parts = [f"Label: {match.label.upper()}", f"Risk heading: {risk.heading}"]
    if match.label == MODIFIED:
        direction = "longer" if len(new_text) > len(old_text) else "shorter" if len(new_text) < len(old_text) else "the same length"
        parts.append(f"Length: old text {len(old_text)} characters, new text {len(new_text)} characters (the new text is {direction}).")
    lines = []
    for c in candidates:
        lines.append(f"{c.id} [{KIND_LABEL[c.kind]}]" + (f" {c.changed}" if c.changed else ""))
        if c.old_sentence:
            lines.append(f'    OLD: "{c.old_sentence}"')
        if c.new_sentence:
            lines.append(f'    NEW: "{c.new_sentence}"')
    parts.append("Candidate changes found by a program (the only changes you may report; standard adverse-effect wording, plurals and punctuation are already filtered out):\n" + "\n".join(lines))
    return "\n\n".join(parts)


def _candidate_items(items: list, candidates: list[Candidate]) -> tuple[list, dict[int, str]]:
    """Turn {id, type, description} items into quote items, using the candidate's exact sentences."""
    by_id = {c.id: c for c in candidates}
    converted: list = []
    early: dict[int, str] = {}
    for i, item in enumerate(items[:MAX_CHANGES]):
        if isinstance(item, dict) and "id" in item:
            cand = by_id.get(str(item.get("id")).strip())
            ctype = str(item.get("type", "")).lower().strip()
            if cand is None:
                converted.append({"id": "", "type": ctype, "description": item.get("description", ""), "old_quote": "", "new_quote": ""})
                early[i] = f"unknown candidate id '{item.get('id')}'"
                continue
            converted.append({"id": cand.id, "type": ctype, "description": item.get("description", ""),
                              "old_quote": cand.old_sentence if ctype in ("removed", "narrowed", "strengthened", "softened", "reworded") else "",
                              "new_quote": cand.new_sentence if ctype in ("added", "expanded", "strengthened", "softened", "reworded") else ""})
            allowed = ", ".join(sorted(KIND_TYPES[cand.kind]))
            if ctype not in MODEL_TYPES:
                early[i] = f"'{ctype}' is not a change type; for {cand.id} use one of: {allowed}"
            elif ctype not in KIND_TYPES[cand.kind]:
                early[i] = f"type '{ctype}' does not fit {cand.id}, which {'added' if cand.kind == 'added' else 'dropped' if cand.kind == 'removed' else 'rewrote'} text; use one of: {allowed}"
        else:
            converted.append(item)  # older shape: the model supplied its own quotes
    return converted, early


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
    for key in ("evidence", "changes"):
        if not isinstance(data.get(key, []), list):
            raise ValueError(f"{key} is not a list")
    return data


def _check_changes(match: Match, items: list, old_filing_text, new_filing_text) -> tuple[list[Change], list[Evidence]]:
    """Check each claimed change: its quotes exist, and an 'added'/'removed' claim is really true.

    Evidence is verbatim presence. The claim check goes further: a quote offered as *added* must
    be absent from the old risk, and one offered as *removed* must be absent from the new risk.
    """
    side_ok = {"old": match.old is not None, "new": match.new is not None}
    changes: list[Change] = []
    evidence: list[Evidence] = []

    def present(side: str, quote: str) -> bool:
        filing, span = (old_filing_text, match.old) if side == "old" else (new_filing_text, match.new)
        return span is not None and verify_quote(quote, filing, span.start, span.end).verified

    for item in items:
        if not isinstance(item, dict):
            changes.append(Change("?", "", "", "", UNVERIFIED, "malformed change item"))
            continue
        ctype = str(item.get("type", "")).lower().strip()
        desc = item.get("description") if isinstance(item.get("description"), str) else ""
        quotes = {s: (item.get(f"{s}_quote") if isinstance(item.get(f"{s}_quote"), str) else "").strip() for s in ("old", "new")}
        change = Change(ctype, desc.strip(), quotes["old"], quotes["new"], VERIFIED, candidate=str(item.get("id", "") or ""))
        problems: list[str] = []
        if ctype not in CHANGE_NEEDS:
            problems.append(f"unknown change type '{ctype}'")
        else:
            for side in CHANGE_NEEDS[ctype]:
                if not quotes[side]:
                    problems.append(f"a '{ctype}' change needs the {side}_quote")
        for side in ("old", "new"):
            quote = quotes[side]
            if not quote:
                continue
            if not side_ok[side]:
                evidence.append(Evidence(side, quote, False, reason=f"a {match.label} risk has no '{side}' text"))
                problems.append(f"{side}_quote given but this risk has no {side} text")
                continue
            filing, span = (old_filing_text, match.old) if side == "old" else (new_filing_text, match.new)
            check = verify_quote(quote, filing, span.start, span.end)
            evidence.append(Evidence(side, quote, check.verified, check.start, check.end, check.reason))
            if not check.verified:
                problems.append(f"{side}_quote: {check.reason}")
        if not problems:
            if ctype == "added" and match.old is not None and present("old", quotes["new"]):
                problems.append("claimed as added, but the same words are already in the old risk")
            elif ctype == "removed" and match.new is not None and present("new", quotes["old"]):
                problems.append("claimed as removed, but the same words are still in the new risk")
            elif ctype in ("strengthened", "softened", "reworded") and " ".join(quotes["old"].split()).lower() == " ".join(quotes["new"].split()).lower():
                problems.append("old and new quotes are identical, so nothing changed")
        if problems:
            change.status = UNVERIFIED
            change.reason = "; ".join(problems)
        changes.append(change)
    return changes, evidence


def add_program_pick(match: Match, finding: Finding, candidates: list[Candidate], old_filing_text, new_filing_text) -> Finding:
    """Make sure the program's top-ranked candidate is in the finding, even if the model skipped it.

    The model picks what looks interesting; the ranking picks what the edits say matters (new
    sentences, numbers, possibility turning into fact). Where they disagree the finding shows both,
    and the program's pick is labelled so nobody mistakes it for the model's judgement.
    """
    if match.label != MODIFIED or not candidates or finding.status == ERROR:
        return finding
    top = candidates[0]
    if any(c.candidate == top.id for c in finding.changes):
        return finding
    ctype = {"added": "added", "removed": "removed"}.get(top.kind, "changed")
    desc = "Selected by the program as the most significant edit: " + (top.changed or "a substantive edit")
    changes, evidence = _check_changes(
        match, [{"id": top.id, "type": ctype, "description": desc, "old_quote": top.old_sentence, "new_quote": top.new_sentence}],
        old_filing_text, new_filing_text)
    changes[0].source = "program"
    finding.changes.extend(changes)
    finding.evidence.extend(evidence)
    return finding


def _score(finding: Finding) -> int:
    return sum(c.status == VERIFIED for c in finding.changes) - 2 * sum(c.status != VERIFIED for c in finding.changes)


def _problem_lines(finding: Finding) -> list[str]:
    return [f"- {c.type or '?'}: {c.reason}" for c in finding.changes if c.status != VERIFIED and c.reason]


def _attempt(match, old_filing_text, new_filing_text, llm, prompt, candidates, base):
    """One model call, checked. Returns (finding, raw_reply); the reply is None when none was usable."""
    try:
        reply = llm.complete(SYSTEM_PROMPT, prompt)
        data = _parse_reply(reply)
    except LLMError as exc:
        return Finding(status=ERROR, error=str(exc), **base), None
    except (ValueError, json.JSONDecodeError) as exc:
        return Finding(status=ERROR, error=f"unusable model reply: {exc}", **base), None

    significance = data.get("significance")
    significance = significance.lower().strip() if isinstance(significance, str) else None
    if significance not in SIGNIFICANCE:
        significance = None

    items, early = _candidate_items(data.get("changes", []), candidates)
    changes, evidence = _check_changes(match, items, old_filing_text, new_filing_text)
    for i, reason in early.items():
        if i < len(changes):
            changes[i].status = UNVERIFIED
            changes[i].reason = (changes[i].reason + "; " if changes[i].reason else "") + reason

    # Older reply shape: a flat list of quotes, with no claim about what kind of change each is.
    allowed_sides = {MODIFIED: {"old", "new"}, NEW: {"new"}, REMOVED: {"old"}}[match.label]
    for item in data.get("evidence", []):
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

    checks = [e.verified for e in evidence] + [c.status == VERIFIED for c in changes]
    ok = sum(checks)
    status = VERIFIED if checks and ok == len(checks) else PARTIAL if ok else UNVERIFIED
    return Finding(status=status, summary=data["summary"].strip(), significance=significance,
                   evidence=evidence, changes=changes, **base), reply


def analyze_match(
    match: Match,
    *,
    old_filing_text: str | None,
    new_filing_text: str | None,
    llm: LLM,
    retry: bool = True,
    program_pick: bool = True,
) -> Finding:
    """Explain one changed risk. Raises ValueError for an unchanged risk.

    Code finds the candidate changes; the model picks and labels them; code checks every pick. If
    some picks fail the checks, the model gets one more try with the problems spelled out, and the
    better of the two answers is kept.
    """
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
    candidates = build_candidates(match, old_text, new_text)

    if match.label == MODIFIED and not candidates:
        # Nothing but boilerplate, plurals and punctuation differs: nothing for a model to judge.
        return Finding(status=VERIFIED, significance="low", summary=ONLY_WORDING_SUMMARY, **base)

    prompt = build_candidate_prompt(match, old_text, new_text, candidates)
    finding, reply = _attempt(match, old_filing_text, new_filing_text, llm, prompt, candidates, base)
    problems = _problem_lines(finding) if reply is not None else ["- your reply could not be read as the required JSON"]
    if retry and finding.status != VERIFIED and problems and not (finding.status == ERROR and reply is None and "unusable" not in finding.error):
        again = (prompt + "\n\nYour previous reply was:\n" + (reply or "(unreadable)")
                 + "\n\nA program checked it and found these problems:\n" + "\n".join(problems)
                 + "\n\nAnswer again as the same JSON object. Report only changes that fit the rules above; drop any you cannot support.")
        second, _ = _attempt(match, old_filing_text, new_filing_text, llm, again, candidates, base)
        second.attempts = 2
        finding.attempts = 2
        if second.status != ERROR and (finding.status == ERROR or _score(second) > _score(finding)):
            finding = second
    if program_pick:
        finding = add_program_pick(match, finding, candidates, old_filing_text, new_filing_text)
    return finding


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

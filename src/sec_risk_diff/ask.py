"""Answer a question from the filings, with citations that are checked.

Retrieval-augmented generation in four steps:

1. retrieve: the passages most relevant to the question (see retrieve.py);
2. generate: the model answers using only those passages, and for every claim
   names the passage and quotes it;
3. verify: code checks each quote word for word inside the passage it cites
   (see verify.py) and records its exact span in the filing;
4. decide: an answer is ``answered`` only if every claim verified. If the
   model says the passages do not contain the answer, or nothing relevant was
   retrieved, the result is ``refused``, and no answer is invented.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .llm import LLM, LLMError
from .retrieve import Hit
from .verify import verify_quote

NOT_FOUND = "quote not found in the risk text"

ANSWERED = "answered"
PARTIAL = "partial"
UNVERIFIED = "unverified"
REFUSED = "refused"
ERROR = "error"

SYSTEM_PROMPT = """You answer questions about companies' annual reports (10-K risk factors) using only the numbered passages you are given.

Reply with one JSON object and nothing else:
{"answerable": true | false,
 "answer": "<a short answer in at most four sentences; cite passages like [1] or [2]>",
 "claims": [{"text": "<one factual statement from your answer>", "passage": <number>, "quote": "<exact words copied from that passage>"}]}

Rules:
- Use only the passages. If they do not contain the answer, set "answerable" to false, leave "claims" empty, and say so in "answer".
- Every claim needs a quote copied exactly, character for character, from the passage you name. Never paraphrase a quote, never use "...", never join two passages.
- Each quote should be a complete clause or sentence of at least 8 words.
- Check the passage number: cite the passage the quote was copied from, not another one.
- Never add or change punctuation at the end of a quote. If the sentence continues, stop the quote at a word in the middle of it; do not close it with a full stop of your own.
- Do not add facts that are not in the passages."""


def _clip(text: str, limit: int) -> str:
    """Shorten for display, and say so: a cut-off line without a marker looks like a bug."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def format_quote(quote: str, limit: int = 160) -> str:
    return _clip(quote, limit)


def format_sources(hits, limit: int = 200) -> list[str]:
    """One line per distinct risk. A risk that was retrieved from two years, or in two chunks, is
    listed once with all its passage numbers and dates instead of as several identical lines."""
    groups: dict[tuple, list] = {}
    for number, h in enumerate(hits, start=1):
        groups.setdefault((h.ticker or h.cik, " ".join(h.heading.split())), []).append((number, h.report_date))
    lines = []
    for (who, heading), items in groups.items():
        numbers = ",".join(str(n) for n, _ in items)
        years = ", ".join(sorted({str(d) for _, d in items if d}))
        lines.append(f"  [{numbers}] {who} {years}  {_clip(heading, limit)}")
    return lines


@dataclass
class Claim:
    text: str
    passage: int
    quote: str
    verified: bool
    start: int | None = None  # span in the filing's canonical text, when verified
    end: int | None = None
    accession: str | None = None
    reason: str = ""


@dataclass
class Answer:
    question: str
    status: str
    answer: str = ""
    claims: list[Claim] = field(default_factory=list)
    sources: list[Hit] = field(default_factory=list)
    model: str = ""
    error: str = ""
    intent: str = ""  # set by the agent: which route handled the question
    trace: list[str] = field(default_factory=list)  # set by the agent: the steps it took


def build_prompt(question: str, hits: list[Hit], *, context: str = "", feedback: str = "") -> str:
    """`context` is background that may not be quoted (e.g. a summary of which risks changed);
    `feedback` tells the model what was wrong with its previous attempt."""
    blocks = []
    for i, h in enumerate(hits, start=1):
        who = h.company or h.cik
        blocks.append(f"[{i}] {who}, 10-K for the period ending {h.report_date}. Risk: {h.heading}\n{h.text}")
    prompt = ("Background (not a passage; do not quote it):\n" + context + "\n\n" if context else "")
    prompt += "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    if feedback:
        prompt += "\n\n" + feedback
    return prompt


def _parse(reply: str) -> dict:
    text = reply.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("answerable"), bool) or not isinstance(data.get("answer"), str):
        raise ValueError("reply must have a boolean 'answerable' and a string 'answer'")
    if not isinstance(data.get("claims", []), list):
        raise ValueError("'claims' is not a list")
    return data


def generate(question: str, hits: list[Hit], llm: LLM, *, context: str = "", feedback: str = "") -> dict:
    """One model call; the parsed reply. Raises LLMError, ValueError or json.JSONDecodeError."""
    return _parse(llm.complete(SYSTEM_PROMPT, build_prompt(question, hits, context=context, feedback=feedback)))


def check_claims(data: dict, hits: list[Hit]) -> list[Claim]:
    """Verify every claim's quote in the passage it cites, re-attributing a mis-numbered citation."""
    claims: list[Claim] = []
    for raw in data.get("claims", []):
        text = raw.get("text") if isinstance(raw, dict) else None
        passage = raw.get("passage") if isinstance(raw, dict) else None
        quote = raw.get("quote") if isinstance(raw, dict) else None
        if not isinstance(text, str) or not isinstance(quote, str) or not isinstance(passage, int) or isinstance(passage, bool):
            claims.append(Claim(str(text), -1, str(quote), False, reason="malformed claim"))
            continue
        if not 1 <= passage <= len(hits):
            claims.append(Claim(text, passage, quote, False, reason=f"there is no passage [{passage}]"))
            continue
        hit = hits[passage - 1]
        check = verify_quote(quote, hit.text, 0, len(hit.text))
        note = check.reason
        if not check.verified and check.reason == NOT_FOUND:
            # A slip in the passage number is not an invented quote: if the exact words sit in
            # another passage we were given, verify them there and say the model mis-cited.
            for number, other in enumerate(hits, start=1):
                if number == passage:
                    continue
                again = verify_quote(quote, other.text, 0, len(other.text))
                if again.verified:
                    hit, check, note = other, again, f"cited [{passage}] but the quote is in [{number}]"
                    passage = number
                    break
        base = hit.start
        if not check.verified and check.reason == NOT_FOUND and hit.risk_start is not None:
            # The prompt shows each risk's title above its passage. A quote from that title is real
            # filing text: the title sits at the risk's start, so check it there, at its own offset.
            title = verify_quote(quote, hit.heading, 0, len(hit.heading))
            if title.verified:
                check, base, note = title, hit.risk_start, "quoted from the risk's title"
        start = base + check.start if check.verified else None
        end = base + check.end if check.verified else None
        claims.append(Claim(text, passage, quote, check.verified, start, end, hit.accession, note))
    return claims


def status_of(claims: list[Claim]) -> str:
    ok = sum(c.verified for c in claims)
    return ANSWERED if claims and ok == len(claims) else PARTIAL if ok else UNVERIFIED


def answer_question(question: str, hits: list[Hit], llm: LLM) -> Answer:
    if not hits:
        return Answer(question, REFUSED, "No passages in the filings matched this question.", model=llm.name)
    try:
        data = generate(question, hits, llm)
    except LLMError as exc:
        return Answer(question, ERROR, sources=hits, model=llm.name, error=str(exc))
    except (ValueError, json.JSONDecodeError) as exc:
        return Answer(question, ERROR, sources=hits, model=llm.name, error=f"unusable model reply: {exc}")

    if not data["answerable"]:
        return Answer(question, REFUSED, data["answer"].strip(), sources=hits, model=llm.name)

    claims = check_claims(data, hits)
    return Answer(question, status_of(claims), data["answer"].strip(), claims, hits, llm.name)

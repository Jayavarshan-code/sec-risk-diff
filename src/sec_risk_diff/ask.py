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
- Do not add facts that are not in the passages."""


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


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        who = h.company or h.cik
        blocks.append(f"[{i}] {who}, 10-K for the period ending {h.report_date}. Risk: {h.heading}\n{h.text}")
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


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


def answer_question(question: str, hits: list[Hit], llm: LLM) -> Answer:
    if not hits:
        return Answer(question, REFUSED, "No passages in the filings matched this question.", model=llm.name)
    try:
        data = _parse(llm.complete(SYSTEM_PROMPT, build_prompt(question, hits)))
    except LLMError as exc:
        return Answer(question, ERROR, sources=hits, model=llm.name, error=str(exc))
    except (ValueError, json.JSONDecodeError) as exc:
        return Answer(question, ERROR, sources=hits, model=llm.name, error=f"unusable model reply: {exc}")

    if not data["answerable"]:
        return Answer(question, REFUSED, data["answer"].strip(), sources=hits, model=llm.name)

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
        start = hit.start + check.start if check.verified else None
        end = hit.start + check.end if check.verified else None
        claims.append(Claim(text, passage, quote, check.verified, start, end, hit.accession, check.reason))

    ok = sum(c.verified for c in claims)
    status = ANSWERED if claims and ok == len(claims) else PARTIAL if ok else UNVERIFIED
    return Answer(question, status, data["answer"].strip(), claims, hits, llm.name)

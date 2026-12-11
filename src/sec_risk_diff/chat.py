"""A conversation over the filings: ask, follow up, and still get checked answers.

Each turn is the same pipeline as ``ask`` (retrieve, answer from passages, verify every quote),
plus one extra step so follow-ups work: when there is earlier conversation, the model first
rewrites the new question so it stands alone ("what about Microsoft?" becomes "What cybersecurity
risks does Microsoft describe?"). That is the only thing conversation history is used for.

Two rules keep this trustworthy:

* History is never evidence. The answer is written from passages retrieved *this turn*, and its
  quotes are verified against those passages, so the model cannot cite its own earlier answers.
* The rewritten question is shown to the user and falls back to the original on any doubt, so a
  bad rewrite is visible and cannot silently change what is asked.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from . import ask as asking
from .ask import format_quote, format_sources
from .llm import LLM, LLMError
from .search import MODES
from .retrieve import Hit

Search = Callable[[str, int], "list[Hit]"]  # (standalone question, k) -> passages

REWRITE_PROMPT = """You rewrite a follow-up question so it can be understood on its own.
You are given the recent conversation and a new question.

Reply with one JSON object and nothing else: {"question": "<the standalone question>"}

Rules:
- Keep the meaning. Replace pronouns and vague references (it, that, they, the company, last year, the same) with the specific names, topics and years from the conversation.
- Do not answer the question. Do not add facts. Do not add anything the user did not ask about.
- If the new question already stands on its own, return it unchanged.
- At most 40 words."""

SMALLTALK = {
    "thanks": "You're welcome.", "thank you": "You're welcome.", "thx": "You're welcome.",
    "ok": "OK. Ask me another question about the filings whenever you like.",
    "okay": "OK. Ask me another question about the filings whenever you like.",
    "hi": "Hello. Ask me about the risk factors in the 10-Ks I have.", "hello": "Hello. Ask me about the risk factors in the 10-Ks I have.",
    "bye": "Goodbye.",
}
MAX_QUESTION_CHARS = 600


class Quit(Exception):
    pass


@dataclass
class Turn:
    question: str  # exactly what the user typed
    standalone: str  # what was searched for (equal to question when no rewrite was needed)
    answer: asking.Answer | None = None
    note: str = ""  # e.g. why a rewrite was not used, or the reply to small talk
    rewritten: bool = False
    scope: str = ""  # what was searched, e.g. "latest filing, balanced across AAPL, MSFT"


def _first_sentences(text: str, limit: int = 300) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def rewrite_question(question: str, history: list[Turn], llm: LLM, ticker: str | None = None) -> tuple[str, str]:
    """(standalone question, note). The note is non-empty only when the rewrite was rejected."""
    if not history:
        return question, ""
    lines = []
    for t in history:
        lines.append(f"Q: {t.standalone}")
        if t.answer and t.answer.answer:
            lines.append(f"A: {_first_sentences(t.answer.answer)}")
    scope = f"\nThe conversation is about the company with ticker {ticker}." if ticker else ""
    prompt = "Conversation so far:\n" + "\n".join(lines) + scope + f"\n\nNew question: {question}"
    try:
        reply = llm.complete(REWRITE_PROMPT, prompt).strip()
        fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", reply, re.DOTALL)
        data = json.loads(fenced.group(1) if fenced else reply)
        rewritten = data.get("question") if isinstance(data, dict) else None
    except (LLMError, ValueError):
        return question, "could not rewrite the question; used it as typed"
    if not isinstance(rewritten, str) or not (3 <= len(rewritten.strip()) <= MAX_QUESTION_CHARS):
        return question, "the rewrite was unusable; used the question as typed"
    rewritten = " ".join(rewritten.split())
    if len(rewritten) > 3 * len(question) + 120:  # it answered, or rambled, instead of rewriting
        return question, "the rewrite was much longer than the question; used it as typed"
    return rewritten, ""


@dataclass
class ChatSession:
    llm: LLM
    search: Search
    k: int = 4
    history_turns: int = 3
    ticker: str | None = None
    turns: list[Turn] = field(default_factory=list)
    searcher: object | None = None  # a search.Searcher; /mode, /filing and /rerank change it

    def ask(self, question: str) -> Turn:
        question = " ".join(question.split())
        if not question:
            raise ValueError("empty question")
        small = SMALLTALK.get(question.lower().strip(" .!?"))
        if small:
            return self._record(Turn(question, question, None, note=small))
        # Turns that failed carry no usable context, so they are not history.
        usable = [t for t in self.turns if t.answer is not None and t.answer.status != asking.ERROR]
        recent = usable[-self.history_turns:] if self.history_turns else []
        standalone, note = rewrite_question(question, recent, self.llm, self.ticker)
        try:
            hits = self.search(standalone, self.k)
        except Exception as exc:  # the CLI turns this into a message; the session stays usable
            return self._record(Turn(question, standalone, asking.Answer(standalone, asking.ERROR, error=str(exc), model=self.llm.name),
                                     note=note, rewritten=standalone != question))
        answer = asking.answer_question(standalone, hits, self.llm)
        scope = getattr(self.searcher, "last_scope", "") if self.searcher is not None else ""
        return self._record(Turn(question, standalone, answer, note=note, rewritten=standalone != question, scope=scope))

    def _record(self, turn: Turn) -> Turn:
        self.turns.append(turn)
        return turn

    def new(self) -> None:
        self.turns.clear()


def format_turn(turn: Turn) -> str:
    """The text shown to the user for one turn."""
    lines = []
    if turn.rewritten:
        lines.append(f"(searching for: {turn.standalone})")
    if turn.scope:
        lines.append(f"(searched: {turn.scope})")
    if turn.note and turn.answer is not None:
        lines.append(f"(note: {turn.note})")
    if turn.answer is not None and turn.answer.trace:
        lines.append("(steps: " + " | ".join(turn.answer.trace) + ")")
    if turn.answer is None:
        lines.append(turn.note)
        return "\n".join(lines)
    a = turn.answer
    lines.append(f"[{a.status}] {a.answer}" if a.answer else f"[{a.status}]")
    if a.error:
        lines.append(f"error: {a.error}")
    for c in a.claims:
        mark = (f"verified, {c.accession} characters {c.start}-{c.end}" + (f"; {c.reason}" if c.reason not in ("", "ok") else "")
                if c.verified else f"NOT VERIFIED ({c.reason})")
        lines.append(f"  - {c.text}\n    [{c.passage}] \"{format_quote(c.quote)}\" ({mark})")
    if a.sources:
        lines.append("sources (type /sources for the passages):")
        lines.extend(format_sources(a.sources))
    return "\n".join(lines)


HELP = """commands:
  /ticker AAPL   only search one company (/ticker all removes the filter)
  /k 6           how many passages to give the model
  /mode hybrid   search by meaning (vector, the default), by words (keyword) or both (hybrid)
  /filing latest which filings: all, latest, previous, or a year such as 2025
  /rerank on     drop near-duplicate passages (off by default)
  /sources       show the full passages behind the last answer
  /new           forget the conversation and start again
  /help          this list
  /quit          leave
anything else is a question. Follow-ups work: "what about Microsoft?" is rewritten using the last few turns."""


def handle_command(session: ChatSession, line: str, resolve_ticker: Callable[[str], bool] | None = None) -> str:
    """Run a slash command and return what to print. Raises Quit for /quit."""
    parts = line.strip().split()
    cmd, args = parts[0].lower(), parts[1:]
    if cmd in ("/quit", "/exit", "/q"):
        raise Quit
    if cmd == "/help":
        return HELP
    if cmd == "/new":
        session.new()
        return "Started a new conversation."
    if cmd == "/ticker":
        if not args:
            return f"ticker filter: {session.ticker or 'none (all companies)'}"
        value = args[0]
        if value.lower() == "all":
            session.ticker = None
            return "ticker filter removed."
        if resolve_ticker is not None and not resolve_ticker(value):
            return f"no company with ticker {value.upper()} in the database; filter unchanged."
        session.ticker = value.upper()
        return f"searching only {session.ticker}."
    if cmd == "/k":
        if not args or not args[0].isdigit() or not 1 <= int(args[0]) <= 12:
            return "usage: /k 6  (a number from 1 to 12)"
        session.k = int(args[0])
        return f"giving the model {session.k} passages."
    if cmd in ("/mode", "/filing", "/rerank"):
        s = session.searcher
        if s is None:
            return f"{cmd} is not available in this session."
        if cmd == "/mode":
            if not args or args[0] not in MODES:
                return f"usage: /mode vector|keyword|hybrid   (now: {s.mode})"
            s.mode = args[0]
            return f"search mode: {s.mode}."
        if cmd == "/filing":
            if not args or not (args[0] in ("all", "latest", "previous") or re.fullmatch(r"20\d\d", args[0])):
                return f"usage: /filing all|latest|previous|2025   (now: {s.filing})"
            s.filing = args[0]
            return f"filings searched: {s.filing}."
        if not args or args[0] not in ("on", "off"):
            return f"usage: /rerank on|off   (now: {'on' if s.rerank else 'off'})"
        s.rerank = args[0] == "on"
        return f"rerank {'on' if s.rerank else 'off'}."
    if cmd == "/sources":
        last = next((t for t in reversed(session.turns) if t.answer and t.answer.sources), None)
        if last is None:
            return "no sources yet; ask a question first."
        return "\n\n".join(f"[{i}] {h.ticker or h.cik} {h.report_date}, {h.heading}\n{h.text}" for i, h in enumerate(last.answer.sources, start=1))
    return f"unknown command {cmd}. Type /help."


BANNER = "Ask about the risk factors in the filings. Follow-ups work. Type /help for commands, /quit to leave."


def run_chat(
    session: ChatSession,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
    save: Callable[[int, Turn], None] | None = None,
    resolve_ticker: Callable[[str], bool] | None = None,
) -> int:
    """The interactive loop. ``read``, ``write`` and ``save`` are injected so tests can drive it."""
    write(BANNER)
    saved = 0
    while True:
        try:
            line = read("> ").strip()
        except EOFError:
            write("")
            return 0
        except KeyboardInterrupt:
            write("")
            continue
        if not line:
            continue
        if line.startswith("/"):
            try:
                write(handle_command(session, line, resolve_ticker))
            except Quit:
                return 0
            continue
        try:
            write("(searching and checking quotes; this can take a little while)")
            turn = session.ask(line)
        except KeyboardInterrupt:
            write("(cancelled)")
            continue
        write(format_turn(turn))
        if save is not None:
            try:
                save(saved, turn)
                saved += 1
            except Exception as exc:  # losing the transcript must not end the conversation
                write(f"(could not save this turn: {exc})")

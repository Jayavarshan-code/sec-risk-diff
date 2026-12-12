"""The agent graph.

    route -> smalltalk | filings | refuse                      (answered without a model)
          -> retrieve -> answer -> verify -> respond           (lookup, cross-company)
          -> changes  -> answer -> verify -> respond           (what changed for one company)
                                   verify -> repair -> answer  (at most MAX_RETRIES times)

Why a fixed graph and not a model that picks tools in a loop: the model makes only two
judgements (how to word the answer, and, when it fails, how to fix it); code does the rest.
Every claim reaches the user through `verify`, because no edge leads around it, so the
project's guarantee (a quote is shown as verified only if code found it word for word) holds
by construction, not by instruction. Local 4B/8B models are also unreliable at choosing tools.
"""

from __future__ import annotations

import json
import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from .. import ask as asking
from ..chat import SMALLTALK
from ..llm import LLM, LLMError
from ..retrieve import Hit
from . import router
from .excerpt import fit_passages, merge_hits, overlaps
from .tools import Toolbox, summary_text

MAX_RETRIES = 2
PASSAGE_TOKEN_BUDGET = 9000  # of the 16k-token context; the rest is the instructions, background and the answer
MAX_COMPANIES = 3  # companies compared in one question
CHANGED_PASSAGES = 3  # new and most-changed risks taken from each company's alignment
SMALL_EDIT_PASSAGES = 2  # most-edited risks that the alignment still calls unchanged
EXCERPT_CHARS = 1800  # a changed-wording excerpt of one risk
EXCERPT_NOTE = ("Passages for modified risks are excerpts around the changed wording: the passage from the newer filing comes first, "
                "then the matching passage from the older filing.")


class AgentState(TypedDict, total=False):
    question: str
    ticker: str | None
    k: int
    intent: str
    ciks: tuple[str, ...]
    hits: list[Hit]
    context: str
    draft: dict
    claims: list[asking.Claim]
    feedback: str
    retries: int
    final: asking.Answer
    text: str  # a reply that needs no model (small talk)
    note: str  # added to the end of the answer (e.g. a company that could not be compared)
    trace: Annotated[list[str], operator.add]


@dataclass
class RunResult:
    answer: asking.Answer | None
    text: str  # set instead of `answer` for small talk
    scope: str
    intent: str


def _refuse(state: AgentState, why: str, llm: LLM, hits=None) -> dict:
    return {"final": asking.Answer(state["question"], asking.REFUSED, why, sources=hits or [], model=llm.name, intent=state.get("intent", "")),
            "trace": [f"refuse: {why}"]}


def feedback_for(claims: list[asking.Claim]) -> str:
    bad = [c for c in claims if not c.verified]
    if not claims:
        return "Your previous reply had no claims. Give claims, each with a passage number and a quote copied exactly from that passage."
    lines = [f'- passage [{c.passage}], quote "{c.quote[:160]}": {c.reason}' for c in bad]
    return ("Your previous reply had quotes that code could not find word for word in the passage you named:\n" + "\n".join(lines)
            + "\nReply again. Copy each quote exactly from its passage, or leave that claim out. Do not invent quotes.")


def build_graph(toolbox: Toolbox, llm: LLM, *, k: int = 4, max_retries: int = MAX_RETRIES):
    """Compile the graph. `toolbox` provides data, `llm` the two model steps."""

    def route_node(state: AgentState) -> dict:
        companies = toolbox.companies()
        default = next((c for c, t, _ in companies if state.get("ticker") and t and t.upper() == state["ticker"].upper()), None)
        r = router.route(state["question"], companies, default)
        return {"intent": r.intent, "ciks": r.ciks, "trace": [f"route: {r.intent} ({r.reason})"]}

    def after_route(state: AgentState) -> str:
        return {router.SMALLTALK_INTENT: "smalltalk", router.FILINGS_INFO: "filings", router.REFUSE: "refuse_route", router.UNKNOWN_COMPANY: "unknown_company",
                router.CLARIFY: "clarify", router.COMPARE_YEARS: "changes", router.COMPARE_MULTI: "changes"}.get(state["intent"], "retrieve")

    def clarify_node(state: AgentState) -> dict:
        examples = [t for _, t, _ in toolbox.companies()[:3] if t]
        eg = (", ".join(examples[:-1]) + " or " + examples[-1]) if len(examples) > 1 else "".join(examples)
        text = ("Which company do you mean? Name it, or add a topic. For example: \"What changed in " + (examples[0] if examples else "AAPL")
                + "'s risks this year?\" or \"How did tariff risks change?\" (companies include " + eg + "; ask \"which companies do you have?\" for the list).")
        return {"final": asking.Answer(state["question"], asking.REFUSED, text, model="(no model)", intent=state["intent"]),
                "trace": ["clarify: asked which company"]}

    def smalltalk_node(state: AgentState) -> dict:
        return {"text": SMALLTALK.get(state["question"].lower().strip(" .!?"), "OK."), "trace": ["smalltalk: fixed reply"]}

    def unknown_company_node(state: AgentState) -> dict:
        name = next((t.split("(", 1)[1].rstrip(")") for t in state.get("trace", []) if t.startswith("route: unknown_company")), "that company")
        examples = [t for _, t, _ in toolbox.companies()[:3] if t]
        return _refuse(state, f"I have no filings for {name}, so I cannot say what it reports. Ask \"which companies do you have?\" for the list"
                              + (f" (for example {', '.join(examples)})." if examples else "."), llm)

    def refuse_route_node(state: AgentState) -> dict:
        return _refuse(state, "I can only answer a non-empty question of reasonable length about the filings.", llm)

    def filings_node(state: AgentState) -> dict:
        ciks = state.get("ciks") or ()
        rows = [f for cik in (ciks or (None,)) for f in toolbox.list_filings(cik)]
        if not rows:
            return _refuse(state, "No filings are loaded for that.", llm)
        by_company: dict[str, list[str]] = {}
        for f in rows:
            label = f"{f.ticker or '?'} ({f.company or 'unnamed'})"
            by_company.setdefault(label, []).append(f"{f.report_date}" + ("" if f.status == "found" else f" [{f.status}]"))
        shown = list(by_company.items())[:60]
        text = f"{len(by_company)} companies, {len(rows)} filings loaded:\n" + "\n".join(f"  {c}: {', '.join(d)}" for c, d in shown)
        if len(by_company) > len(shown):
            text += f"\n  ... and {len(by_company) - len(shown)} more companies"
        return {"final": asking.Answer(state["question"], asking.ANSWERED, text, model="(database)", intent="filings_info"),
                "trace": [f"filings: listed {len(rows)} filings from the database"]}

    def retrieve_node(state: AgentState) -> dict:
        kk = max(state.get("k") or k, min(8, 2 * len(state.get("ciks") or ())))
        hits = toolbox.search(state["question"], kk, state.get("ticker"))
        if not hits:
            return {**_refuse(state, "No passages in the filings matched this question.", llm), "trace": ["retrieve: no passages"]}
        fitted = fit_passages(hits, PASSAGE_TOKEN_BUDGET)
        return {"hits": fitted, "trace": [f"retrieve: {len(fitted)} passages" + (f" (of {len(hits)}, to fit the prompt budget)" if len(fitted) < len(hits) else "")]}

    def company_passages(question: str, change) -> list[Hit]:
        """One company's passages, best first: the topic search, new risks, the changed wording of modified risks
        (new excerpt then old excerpt), then removed risks. Overlapping passages are kept once."""
        picked: list[Hit] = []

        def add(hits: list[Hit | None]) -> None:
            for h in hits:
                if h is None:
                    continue
                for n, p in enumerate(picked):
                    if overlaps(p, h):  # the same stretch of the same filing: keep one passage that covers both
                        picked[n] = merge_hits(p, h)
                        break
                else:
                    picked.append(h)

        add(toolbox.search_in(question, 2, [change.old_accession, change.new_accession]))
        news = [i for i in change.items if i.label == "new"]
        mods = sorted((i for i in change.items if i.label == "modified"), key=lambda i: i.ratio)
        removed = [i for i in change.items if i.label == "removed"]
        small = sorted((i for i in change.items if i.label == "unchanged" and i.ratio < 1.0), key=lambda i: i.ratio)
        add([toolbox.risk_hit(change.new_accession, i.new_index) for i in news[:CHANGED_PASSAGES]])
        for i in mods[:CHANGED_PASSAGES]:
            add(toolbox.changed_passages(change.old_accession, i.old_index, change.new_accession, i.new_index, EXCERPT_CHARS))
        for i in small[:SMALL_EDIT_PASSAGES]:
            add(toolbox.changed_passages(change.old_accession, i.old_index, change.new_accession, i.new_index, EXCERPT_CHARS))
        add([toolbox.risk_hit(change.old_accession, i.old_index) for i in removed[:2]])
        return picked

    def changes_node(state: AgentState) -> dict:
        named = list(state["ciks"])
        ciks, notes, skipped = named[:MAX_COMPANIES], [], []
        if len(named) > MAX_COMPANIES:
            notes.append(f"Only the first {MAX_COMPANIES} of the {len(named)} companies named were compared.")
        tickers = {c: t for c, t, _ in toolbox.companies()}
        groups: list[tuple] = []
        for cik in ciks:
            change = toolbox.compare_years(cik)
            if change is None:
                skipped.append(tickers.get(cik, cik))
                continue
            groups.append((change, company_passages(state["question"], change)))
        groups = [(c, ps) for c, ps in groups if ps]
        if skipped:
            notes.append(f"{', '.join(skipped)} not compared: fewer than two parsed filings.")
        if not groups:
            why = (f"I have fewer than two parsed filings for {', '.join(skipped)}, so there is nothing to compare."
                   if len(skipped) == len(ciks) else "No passages in the filings matched this question.")
            return {**_refuse(state, why, llm), "trace": ["changes: nothing to compare"]}
        share = PASSAGE_TOKEN_BUDGET // len(groups)  # each company gets an equal share, so one cannot crowd out the others
        picked = [h for _, ps in groups for h in fit_passages(ps, share)]
        context = "\n\n".join(summary_text(c) for c, _ in groups) + "\n\n" + EXCERPT_NOTE
        counts = "; ".join(f"{c.ticker}: {c.counts}" for c, _ in groups)
        return {"hits": picked, "context": context, "note": " ".join(notes),
                "trace": [f"changes: {counts}; {len(picked)} passages (budget {PASSAGE_TOKEN_BUDGET} tokens, split over {len(groups)} companies)"]}

    def after_prep(state: AgentState) -> str:
        return END if state.get("final") else "answer"

    def answer_node(state: AgentState) -> dict:
        attempt = state.get("retries", 0)
        try:
            data = asking.generate(state["question"], state["hits"], llm, context=state.get("context", ""), feedback=state.get("feedback", ""))
        except LLMError as exc:
            return {"final": asking.Answer(state["question"], asking.ERROR, sources=state["hits"], model=llm.name, error=str(exc), intent=state["intent"]),
                    "trace": [f"answer: model error ({exc})"]}
        except (ValueError, json.JSONDecodeError) as exc:
            return {"final": asking.Answer(state["question"], asking.ERROR, sources=state["hits"], model=llm.name,
                                           error=f"unusable model reply: {exc}", intent=state["intent"]),
                    "trace": [f"answer: unusable reply ({exc})"]}
        if not data["answerable"]:
            return {"final": asking.Answer(state["question"], asking.REFUSED, data["answer"].strip(), sources=state["hits"], model=llm.name,
                                           intent=state["intent"]),
                    "trace": ["answer: the model says the passages do not contain the answer"]}
        return {"draft": data, "trace": [f"answer: attempt {attempt + 1}, {len(data.get('claims', []))} claims"]}

    def after_answer(state: AgentState) -> str:
        return END if state.get("final") else "verify"

    def verify_node(state: AgentState) -> dict:
        claims = asking.check_claims(state["draft"], state["hits"])
        failed = [c for c in claims if not c.verified]
        retries = state.get("retries", 0)
        notes = f"verify: {len(claims) - len(failed)} of {len(claims)} quotes verified"
        if (failed or not claims) and retries < max_retries:
            return {"claims": claims, "feedback": feedback_for(claims), "trace": [notes + "; asking the model to fix the rest"]}
        text = state["draft"]["answer"].strip() + (f" ({state['note']})" if state.get("note") else "")
        answer = asking.Answer(state["question"], asking.status_of(claims), text, claims, state["hits"], llm.name, intent=state["intent"])
        return {"claims": claims, "final": answer, "trace": [notes + ("" if not failed else f"; {len(failed)} left flagged, retries used up")]}

    def after_verify(state: AgentState) -> str:
        return END if state.get("final") else "repair"

    def repair_node(state: AgentState) -> dict:
        return {"retries": state.get("retries", 0) + 1, "trace": [f"repair: retry {state.get('retries', 0) + 1} of {max_retries}"]}

    g = StateGraph(AgentState)
    for name, fn in (("route", route_node), ("smalltalk", smalltalk_node), ("filings", filings_node), ("refuse_route", refuse_route_node), ("unknown_company", unknown_company_node), ("clarify", clarify_node),
                     ("retrieve", retrieve_node), ("changes", changes_node), ("answer", answer_node), ("verify", verify_node),
                     ("repair", repair_node)):
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", after_route, ["smalltalk", "filings", "refuse_route", "unknown_company", "clarify", "changes", "retrieve"])
    for terminal in ("smalltalk", "filings", "refuse_route", "unknown_company", "clarify"):
        g.add_edge(terminal, END)
    g.add_conditional_edges("retrieve", after_prep, ["answer", END])
    g.add_conditional_edges("changes", after_prep, ["answer", END])
    g.add_conditional_edges("answer", after_answer, ["verify", END])
    g.add_conditional_edges("verify", after_verify, ["repair", END])
    g.add_edge("repair", "answer")
    return g.compile()


class Agent:
    """Runs one question through the graph and returns a RunResult."""

    def __init__(self, toolbox: Toolbox, llm: LLM, *, k: int = 4, max_retries: int = MAX_RETRIES):
        self.toolbox, self.llm, self.k = toolbox, llm, k
        self.graph = build_graph(toolbox, llm, k=k, max_retries=max_retries)

    def run(self, question: str, ticker: str | None = None) -> RunResult:
        state = self.graph.invoke({"question": question, "ticker": ticker, "k": self.k, "retries": 0, "trace": []})
        trace = state.get("trace", [])
        if state.get("text"):
            return RunResult(None, state["text"], "", state.get("intent", ""))
        answer: asking.Answer = state["final"]
        answer.trace = list(trace)
        answer.intent = state.get("intent", answer.intent)
        scope = f"agent route: {answer.intent}" + (f"; {self.toolbox.scope()}" if self.toolbox.scope() else "")
        return RunResult(answer, "", scope, answer.intent)

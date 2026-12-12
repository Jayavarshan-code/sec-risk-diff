"""The agent graph, with a fake toolbox and a scripted fake model: no database, no real model."""

import json

import pytest

from sec_risk_diff import ask as asking
from sec_risk_diff.agent import router
from sec_risk_diff.agent.graph import Agent, MAX_RETRIES, feedback_for
from sec_risk_diff.agent.session import AgentSession
from sec_risk_diff.agent.tools import ChangeItem, ChangeSet, FilingInfo, langchain_tools, summary_text
from sec_risk_diff.llm import LLMError
from sec_risk_diff.retrieve import Hit

TARIFFS = "Tariffs and trade disputes can raise component costs and reduce margins for hardware products."
CYBER = "A cybersecurity breach could expose customer data and lead to fines and lawsuits."
COMPANIES = [("111", "AAPL", "Apple Inc."), ("222", "MSFT", "MICROSOFT CORP")]


def hit(text, *, acc="A-1", idx=0, cik="111", ticker="AAPL", heading="Tariffs.", start=100):
    return Hit(1, acc, cik, "2026-09-26", "Apple", ticker, idx, None, heading, start, start + len(text), text, 0.9, "vector")


class Model:
    """Replies in order: a dict (sent as JSON), a string, or an exception to raise."""

    name = "fake"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r)


def reply(quote, passage=1, answerable=True):
    return {"answerable": answerable, "answer": "It says so [1]", "claims": [{"text": "a claim", "passage": passage, "quote": quote}] if quote else []}


class Box:
    """A fake Toolbox over in-memory data."""

    def __init__(self, hits=(), change=None, filings=(), risks=None, in_hits=()):
        self.hits, self.change, self.filings, self.in_hits = list(hits), change, list(filings), list(in_hits)
        self.risks = risks or {}
        self.pairs = {}  # (new accession, risk index) -> [new excerpt, old excerpt]
        self.searched = []

    def companies(self):
        return COMPANIES

    def search(self, question, k, ticker=None):
        self.searched.append((question, k, ticker))
        return self.hits

    def search_in(self, question, k, accessions):
        self.searched.append(("in", question, k, tuple(accessions)))
        return self.in_hits

    def scope(self):
        return "AAPL"

    def list_filings(self, cik=None):
        return [f for f in self.filings if cik is None or f.ticker == {"111": "AAPL", "222": "MSFT"}[cik]]

    def compare_years(self, cik):
        return self.change

    def risk_hit(self, accession, risk_index):
        return self.risks.get((accession, risk_index))

    def changed_passages(self, old_accession, old_index, new_accession, new_index, max_chars):
        return list(self.pairs.get((new_accession, new_index), []))


# ------------------------------------------------------------------------------------ router

@pytest.mark.parametrize("question, intent", [
    ("", router.REFUSE),
    ("x" * 700, router.REFUSE),
    ("thanks", router.SMALLTALK_INTENT),
    ("Which companies do you have?", router.FILINGS_INFO),
    ("what filings are loaded", router.FILINGS_INFO),
    ("What changed in Apple's risks this year?", router.COMPARE_YEARS),
    ("Did Microsoft add new risks about AI?", router.COMPARE_YEARS),
    ("Compare Apple and Microsoft on cybersecurity", router.CROSS_COMPANY),
    ("How does Apple describe tariffs?", router.LOOKUP),
    ("What risks come from relying on suppliers?", router.LOOKUP),
    ("what changed overall", router.CLARIFY),  # change in general, no company, no topic: ask which company
    ("What changed this year?", router.CLARIFY),
    ("How did tariff risks change?", router.LOOKUP),  # a topic but no company: answered from search
])
def test_router_rules(question, intent):
    assert router.route(question, COMPANIES).intent == intent


def test_the_session_company_is_used_when_the_question_names_none():
    r = router.route("What changed this year?", COMPANIES, default_cik="111")
    assert (r.intent, r.ciks) == (router.COMPARE_YEARS, ("111",))


def test_two_named_companies_with_change_words_are_a_multi_company_comparison():
    r = router.route("What changed for Apple and Microsoft?", COMPANIES)
    assert (r.intent, r.ciks) == (router.COMPARE_MULTI, ("111", "222"))


def test_generic_change_is_detected_only_when_no_topic_remains():
    assert router.is_generic_change("What changed overall?")
    assert router.is_generic_change("Has anything changed since last year?")
    assert not router.is_generic_change("What changed about tariffs?")
    assert not router.is_generic_change("Did the cybersecurity language change?")


# ------------------------------------------------------------------------------ lookup path

def test_lookup_answers_with_verified_quotes_and_leaves_a_trace():
    model = Model(reply(TARIFFS))
    out = Agent(Box(hits=[hit(TARIFFS)]), model).run("How does Apple describe tariffs?")
    a = out.answer
    assert a.status == asking.ANSWERED and a.claims[0].verified and a.intent == "lookup"
    assert [s.split(":")[0] for s in a.trace] == ["route", "retrieve", "answer", "verify"]
    assert len(model.calls) == 1


def test_the_session_ticker_is_passed_to_search():
    box = Box(hits=[hit(TARIFFS)])
    Agent(box, Model(reply(TARIFFS))).run("How does the company describe tariffs?", ticker="AAPL")
    assert box.searched[0][2] == "AAPL"


def test_a_bad_quote_is_repaired_when_the_model_fixes_it():
    model = Model(reply("Tariffs always destroy every margin of every hardware product made."), reply(TARIFFS))
    out = Agent(Box(hits=[hit(TARIFFS)]), model).run("Tell me about tariffs")
    assert out.answer.status == asking.ANSWERED and all(c.verified for c in out.answer.claims)
    assert len(model.calls) == 2
    assert "could not find" in model.calls[1][1] and "Tariffs always destroy" in model.calls[1][1]  # the failure was fed back
    assert any(s.startswith("repair") for s in out.answer.trace)


def test_after_the_retries_a_bad_quote_stays_flagged_and_is_never_shown_as_verified():
    bad = reply("Tariffs always destroy every margin of every hardware product made.")
    model = Model(*[bad] * (MAX_RETRIES + 1))
    out = Agent(Box(hits=[hit(TARIFFS)]), model).run("Tell me about tariffs")
    assert len(model.calls) == MAX_RETRIES + 1
    assert out.answer.status == asking.UNVERIFIED and not any(c.verified for c in out.answer.claims)


def test_a_mix_of_good_and_bad_claims_is_partial():
    first = {"answerable": True, "answer": "x [1]", "claims": [
        {"text": "good", "passage": 1, "quote": TARIFFS},
        {"text": "bad", "passage": 1, "quote": "Tariffs always destroy every margin of every hardware product made."}]}
    out = Agent(Box(hits=[hit(TARIFFS)]), Model(first, first, first)).run("tariffs?")
    assert out.answer.status == asking.PARTIAL
    assert [c.verified for c in out.answer.claims] == [True, False]


def test_no_claims_triggers_a_retry_then_is_unverified():
    model = Model(reply(None), reply(None), reply(None))
    out = Agent(Box(hits=[hit(TARIFFS)]), model).run("tariffs?")
    assert len(model.calls) == 3 and out.answer.status == asking.UNVERIFIED


def test_a_mis_numbered_citation_is_re_attributed_without_a_retry():
    model = Model(reply(CYBER, passage=1))
    out = Agent(Box(hits=[hit(TARIFFS), hit(CYBER, idx=1, heading="Cyber.")]), model).run("cyber?")
    assert out.answer.status == asking.ANSWERED and out.answer.claims[0].passage == 2 and len(model.calls) == 1


def test_no_passages_refuses_without_calling_the_model():
    model = Model()
    out = Agent(Box(hits=[]), model).run("How does Apple describe tariffs?")
    assert out.answer.status == asking.REFUSED and model.calls == []


def test_the_model_saying_the_passages_do_not_answer_is_a_refusal():
    out = Agent(Box(hits=[hit(TARIFFS)]), Model(reply(None, answerable=False))).run("What is the weather?")
    assert out.answer.status == asking.REFUSED


def test_a_model_error_is_an_error_answer_not_a_crash():
    out = Agent(Box(hits=[hit(TARIFFS)]), Model(LLMError("down"))).run("tariffs?")
    assert out.answer.status == asking.ERROR and "down" in out.answer.error


def test_an_unusable_reply_is_an_error_answer():
    out = Agent(Box(hits=[hit(TARIFFS)]), Model("not json")).run("tariffs?")
    assert out.answer.status == asking.ERROR and "unusable" in out.answer.error


def test_cross_company_asks_for_enough_passages():
    box = Box(hits=[hit(TARIFFS)])
    Agent(box, Model(reply(TARIFFS)), k=4).run("Compare Apple and Microsoft on tariffs")
    assert box.searched[0][1] == 4  # max(k, 2 per company) with k = 4
    box2 = Box(hits=[hit(TARIFFS)])
    Agent(box2, Model(reply(TARIFFS)), k=2).run("Compare Apple and Microsoft on tariffs")
    assert box2.searched[0][1] == 4


# ------------------------------------------------------------------- no-model routes

def test_smalltalk_and_filings_info_never_call_the_model():
    model = Model()
    box = Box(filings=[FilingInfo("AAPL", "Apple Inc.", "A-1", "2025-09-27", "found", 27), FilingInfo("AAPL", "Apple Inc.", "A-2", "2026-09-26", "found", 28),
                       FilingInfo("MSFT", "MICROSOFT CORP", "B-1", "2025-06-30", "found", 23)])
    agent = Agent(box, model)
    assert agent.run("thanks").text.startswith("You're welcome")
    info = agent.run("Which companies do you have?").answer
    assert info.status == asking.ANSWERED and "2 companies, 3 filings" in info.answer and "AAPL" in info.answer and info.claims == []
    assert model.calls == []


def test_an_empty_question_is_refused_by_the_router():
    model = Model()
    out = Agent(Box(), model).run("   ")
    assert out.answer.status == asking.REFUSED and model.calls == []


# ------------------------------------------------------------------ what changed

def change_set():
    items = (ChangeItem("new", None, 5, "New AI risk.", 0.0), ChangeItem("modified", 0, 0, "Tariffs.", 0.80),
             ChangeItem("modified", 1, 1, "Cyber.", 0.95), ChangeItem("removed", 7, None, "Old risk.", 0.0),
             ChangeItem("unchanged", 2, 2, "FX.", 1.0))
    return ChangeSet("111", "Apple Inc.", "AAPL", "A-1", "A-2", "2025-09-27", "2026-09-26",
                     {"new": 1, "modified": 2, "removed": 1, "unchanged": 1}, items)


def test_summary_text_lists_what_changed_for_the_model_as_background():
    text = summary_text(change_set())
    assert "2 modified, 1 unchanged, 1 new, 1 removed" in text
    assert text.index("Tariffs.") < text.index("Cyber.")  # most changed first
    assert "New AI risk." in text and "Old risk." in text and "FX." not in text


def test_compare_path_gives_the_model_the_summary_and_the_changed_wording_of_both_years():
    new_risk = hit("A brand new risk about artificial intelligence regulation and model liability.", acc="A-2", idx=5, start=5000)
    old_risk = hit("An old risk that was dropped from the latest filing entirely and completely.", acc="A-1", idx=7, start=7000)
    new_excerpt = hit(TARIFFS + " New wording about export controls was added here.", acc="A-2", idx=0, start=100)
    old_excerpt = hit(TARIFFS, acc="A-1", idx=0, start=100)
    cyber_new = hit(CYBER + " Plus a new sentence on ransomware.", acc="A-2", idx=1, start=1000)
    cyber_old = hit(CYBER, acc="A-1", idx=1, start=1000)
    box = Box(change=change_set(), risks={("A-2", 5): new_risk, ("A-1", 7): old_risk}, in_hits=[hit(TARIFFS, acc="A-2", idx=0, start=100)])
    box.pairs = {("A-2", 0): [new_excerpt, old_excerpt], ("A-2", 1): [cyber_new, cyber_old]}
    model = Model(reply(TARIFFS))
    out = Agent(box, model).run("What changed in Apple's risks this year?")
    assert out.answer.status == asking.ANSWERED and out.answer.intent == "compare_years"
    user_prompt = model.calls[0][1]
    assert "Background (not a passage; do not quote it)" in user_prompt and "2 modified, 1 unchanged, 1 new, 1 removed" in user_prompt
    assert "excerpts around the changed wording" in user_prompt
    for needle in ("brand new risk", "dropped from the latest", "export controls", "ransomware"):
        assert needle in user_prompt
    # the topical hit overlaps the tariff excerpt (same filing, same place) so it is shown once: 2 modified pairs + new + removed
    assert user_prompt.count("] Apple, 10-K") == 6
    assert box.searched[0][0] == "in" and box.searched[0][3] == ("A-1", "A-2")


def test_the_prompt_budget_cuts_the_passages_to_fit():
    big = [hit("word " * 2400, acc="A-2", idx=i, start=i * 20000) for i in range(6)]  # 2,400 tokens each
    box = Box(hits=big)
    model = Model(reply(None, answerable=False))
    out = Agent(box, model).run("How does Apple describe tariffs?")
    prompt = model.calls[0][1]
    assert prompt.count("] Apple, 10-K") < 6 and 3 <= prompt.count("] Apple, 10-K")
    assert any("to fit the prompt budget" in s for s in out.answer.trace)


# ---------------------------------------------------------------- clarify and multi-company

def test_a_generic_change_question_asks_which_company_without_calling_the_model():
    model = Model()
    out = Agent(Box(), model).run("What changed overall?")
    assert out.answer.status == asking.REFUSED and out.answer.intent == "clarify" and model.calls == []
    assert "Which company" in out.answer.answer and "AAPL" in out.answer.answer


def test_the_session_company_makes_a_generic_change_question_answerable():
    box = Box(change=change_set(), in_hits=[hit(TARIFFS, acc="A-2", idx=0, start=100)])
    out = Agent(box, Model(reply(TARIFFS))).run("What changed this year?", ticker="AAPL")
    assert out.answer.intent == "compare_years" and out.answer.status == asking.ANSWERED


class MultiBox(Box):
    """Two companies, each with its own change set; MSFT can be made to have too few filings."""

    def __init__(self, msft=True):
        super().__init__()
        self.sets = {"111": change_set(), "222": ChangeSet("222", "MICROSOFT CORP", "MSFT", "B-1", "B-2", "2025-06-30", "2026-06-30",
                                                           {"new": 1, "modified": 0, "removed": 0, "unchanged": 0},
                                                           (ChangeItem("new", None, 3, "Copilot liability.", 0.0),)) if msft else None}
        self.risks = {("A-2", 5): hit("An Apple risk that is new this year about artificial intelligence rules.", acc="A-2", idx=5, start=5000),
                      ("B-2", 3): hit("A Microsoft risk about Copilot output liability that is new this year.", acc="B-2", idx=3, start=300,
                                      cik="222", ticker="MSFT")}

    def compare_years(self, cik):
        return self.sets[cik]


def test_a_change_question_about_two_companies_compares_both():
    box = MultiBox()
    model = Model(reply("An Apple risk that is new this year about artificial intelligence rules."))
    out = Agent(box, model).run("What changed for Apple and Microsoft this year?")
    a = out.answer
    assert a.intent == "compare_multi" and a.status == asking.ANSWERED
    prompt = model.calls[0][1]
    assert "Apple Inc.: 10-K" in prompt and "MICROSOFT CORP: 10-K" in prompt  # one summary per company
    assert "Copilot output liability" in prompt and "artificial intelligence rules" in prompt


def test_a_company_that_cannot_be_compared_is_named_and_the_other_is_still_answered():
    box = MultiBox(msft=False)
    out = Agent(box, Model(reply("An Apple risk that is new this year about artificial intelligence rules."))).run(
        "What changed for Apple and Microsoft this year?")
    assert out.answer.status == asking.ANSWERED and "MSFT not compared: fewer than two parsed filings." in out.answer.answer


def test_neither_company_comparable_is_a_refusal_without_the_model():
    box = MultiBox(msft=False)
    box.sets["111"] = None
    model = Model()
    out = Agent(box, model).run("What changed for Apple and Microsoft this year?")
    assert out.answer.status == asking.REFUSED and "fewer than two parsed filings for AAPL, MSFT" in out.answer.answer and model.calls == []


def test_the_company_cap_is_applied_and_said():
    companies = [("1", "AAA", "Alpha Corp"), ("2", "BBB", "Beta Corp"), ("3", "CCC", "Gamma Corp"), ("4", "DDD", "Delta Corp")]

    class Four(MultiBox):
        def companies(self):
            return companies

        def compare_years(self, cik):
            return None

    box = Four()
    out = Agent(box, Model()).run("What changed for Alpha Corp, Beta Corp, Gamma Corp and Delta Corp?")
    assert out.answer.status == asking.REFUSED and "AAA, BBB, CCC" in out.answer.answer and "DDD" not in out.answer.answer


def test_compare_with_fewer_than_two_filings_refuses_without_the_model():
    model = Model()
    out = Agent(Box(change=None), model).run("What changed in Apple's risks this year?")
    assert out.answer.status == asking.REFUSED and "fewer than two" in out.answer.answer and model.calls == []


# ------------------------------------------------------------- the guarantee

def test_every_model_answer_passes_through_verify():
    """No route from answering to the user skips verification: a successful run always traced a verify step."""
    for question, box in (("How does Apple describe tariffs?", Box(hits=[hit(TARIFFS)])),
                          ("What changed in Apple's risks this year?", Box(change=change_set(), in_hits=[hit(TARIFFS)]))):
        out = Agent(box, Model(reply(TARIFFS))).run(question)
        steps = [s.split(":")[0] for s in out.answer.trace]
        assert "answer" in steps and steps.index("verify") > steps.index("answer")


def test_feedback_names_the_failed_quotes_only():
    ok = asking.Claim("a", 1, "good quote", True)
    bad = asking.Claim("b", 2, "made up quote", False, reason="quote not found in the risk text")
    text = feedback_for([ok, bad])
    assert "made up quote" in text and "good quote" not in text and "[2]" in text


# ------------------------------------------------------------------------ session

class Scripted:
    """Answers by what is asked: rewrite requests and answer requests."""

    name = "fake"

    def __init__(self, rewritten):
        self.rewritten, self.calls = rewritten, []

    def complete(self, system, user):
        self.calls.append(system[:20])
        if system.startswith("You rewrite"):
            return json.dumps({"question": self.rewritten})
        return json.dumps(reply(TARIFFS))


def test_a_follow_up_is_rewritten_then_answered_through_the_graph():
    model = Scripted("How does Apple describe tariffs in its risk factors?")
    box = Box(hits=[hit(TARIFFS)])
    session = AgentSession(model, lambda q, k: [], searcher=None, agent=Agent(box, model))
    first = session.ask("How does Apple describe tariffs?")
    follow = session.ask("and how did that change?")
    assert first.answer.status == asking.ANSWERED and follow.rewritten
    assert box.searched[-1][0] == "How does Apple describe tariffs in its risk factors?"
    assert follow.scope.startswith("agent route: ")


def test_session_smalltalk_does_not_reach_the_graph():
    model = Scripted("x")
    session = AgentSession(model, lambda q, k: [], agent=Agent(Box(), model))
    turn = session.ask("thanks")
    assert turn.answer is None and "welcome" in turn.note and model.calls == []


def test_a_crash_inside_the_graph_becomes_an_error_turn():
    class Broken(Box):
        def search(self, *a, **k):
            raise RuntimeError("database gone")

    model = Scripted("x")
    session = AgentSession(model, lambda q, k: [], agent=Agent(Broken(), model))
    turn = session.ask("How does Apple describe tariffs?")
    assert turn.answer.status == asking.ERROR and "database gone" in turn.answer.error


# --------------------------------------------------------------- LangChain tools

def test_langchain_tools_wrap_the_toolbox():
    box = Box(hits=[hit(TARIFFS)], change=change_set(), risks={("A-1", 0): hit(TARIFFS)},
              filings=[FilingInfo("AAPL", "Apple Inc.", "A-1", "2025-09-27", "found", 27)])
    tools = {t.name: t for t in langchain_tools(box)}
    assert set(tools) == {"search_filings", "list_filings", "compare_years", "verify_quote"}
    found = json.loads(tools["search_filings"].invoke({"question": "tariffs", "ticker": "AAPL", "k": 2}))
    assert found[0]["accession"] == "A-1" and box.searched[-1][1:] == (2, "AAPL")
    assert "2 modified" in tools["compare_years"].invoke({"ticker": "AAPL"})
    assert json.loads(tools["verify_quote"].invoke({"quote": TARIFFS, "accession": "A-1", "risk_index": 0}))["verified"] is True
    assert json.loads(tools["verify_quote"].invoke({"quote": "made up words that are not in the filing at all here", "accession": "A-1", "risk_index": 0}))["verified"] is False
    assert json.loads(tools["verify_quote"].invoke({"quote": TARIFFS, "accession": "A-1", "risk_index": 9}))["verified"] is False
    assert len(json.loads(tools["list_filings"].invoke({"ticker": "AAPL"}))) == 1
    assert json.loads(tools["list_filings"].invoke({"ticker": "ZZZZ"})) == []


def test_summary_tells_the_model_that_unchanged_risks_can_hide_small_edits():
    cs = change_set()
    items = cs.items + (ChangeItem("unchanged", 3, 3, "Supply chain.", 0.991), ChangeItem("unchanged", 4, 4, "Legal.", 0.998))
    text = summary_text(ChangeSet(cs.cik, cs.company, cs.ticker, cs.old_accession, cs.new_accession, cs.old_date, cs.new_date, cs.counts, items))
    assert "small wording edits" in text
    assert text.index("Supply chain.") < text.index("Legal.")  # most edited first
    assert "FX." not in text  # identical risks are not listed


def test_the_most_edited_unchanged_risks_are_excerpted_too():
    cs = change_set()
    edited = ChangeItem("unchanged", 3, 3, "Supply chain.", 0.991)
    cs = ChangeSet(cs.cik, cs.company, cs.ticker, cs.old_accession, cs.new_accession, cs.old_date, cs.new_date, cs.counts, cs.items + (edited,))
    new_ex = hit("Suppliers may fail to deliver, and new customs delays could add weeks to lead times.", acc="A-2", idx=3, start=3000)
    old_ex = hit("Suppliers may fail to deliver.", acc="A-1", idx=3, start=3000)
    box = Box(change=cs, in_hits=[])
    box.pairs = {("A-2", 3): [new_ex, old_ex]}
    model = Model(reply(new_ex.text))
    out = Agent(box, model).run("What changed in Apple's risks this year?")
    assert out.answer.status == asking.ANSWERED and "new customs delays" in model.calls[0][1]


def test_one_company_with_a_lot_of_text_cannot_crowd_out_the_other():
    apple_items = tuple(ChangeItem("new", None, n, f"Apple new risk {n}.", 0.0) for n in range(3))
    apple = ChangeSet("111", "Apple Inc.", "AAPL", "A-1", "A-2", "2025-09-27", "2026-09-26", {"new": 3}, apple_items)
    msft = ChangeSet("222", "MICROSOFT CORP", "MSFT", "B-1", "B-2", "2025-06-30", "2026-06-30", {"new": 1},
                     (ChangeItem("new", None, 3, "Copilot liability.", 0.0),))

    class Crowd(MultiBox):
        def __init__(self):
            super().__init__()
            self.sets = {"111": apple, "222": msft}
            self.risks = {("A-2", n): hit("apple filler words " * 1800, acc="A-2", idx=n, start=n * 40000) for n in range(3)}  # ~8,000 tokens each
            self.risks[("B-2", 3)] = hit("A Microsoft risk about Copilot output liability that is new this year.", acc="B-2", idx=3, start=300,
                                         cik="222", ticker="MSFT")

    model = Model(reply(None, answerable=False))
    Agent(Crowd(), model).run("What changed for Apple and Microsoft this year?")
    prompt = model.calls[0][1]
    assert "Copilot output liability" in prompt
    assert len(prompt) // 4 < 6500  # Apple is held to half the 9,000-token budget; without a share it would take it all


# ------------------------------------------------- a company we do not hold is not answered from others

def test_a_question_about_a_company_we_do_not_hold_is_refused_without_search_or_model():
    model, box = Model(), Box(hits=[hit(TARIFFS)])
    out = Agent(box, model).run("What does Peloton say about its treadmill suppliers?")
    assert out.answer.status == asking.REFUSED and model.calls == []
    assert "Peloton" in out.answer.answer and "no filings" in out.answer.answer.lower()
    assert out.answer.intent == router.UNKNOWN_COMPANY


def test_a_known_company_or_a_session_company_is_never_taken_for_a_missing_one():
    assert router.route("What does Apple say about tariffs?", Box().companies()).intent != router.UNKNOWN_COMPANY
    assert router.route("What does Peloton say about tariffs?", Box().companies(), default_cik="111").intent != router.UNKNOWN_COMPANY

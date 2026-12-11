import json

import pytest

from sec_risk_diff import ask as asking
from sec_risk_diff.chat import ChatSession, Quit, Turn, format_turn, handle_command, rewrite_question
from sec_risk_diff.llm import LLMError
from sec_risk_diff.retrieve import Hit

TARIFF = "Tariffs could increase the cost of components and limit the availability of the Company's products."
CYBER = "The Company experiences cybersecurity incidents and unauthorized access to confidential information."


def hit(text, heading="H", start=1000):
    return Hit(chunk_id=1, accession="0000000001-26-000001", cik="1", report_date="2026-09-26", company="Apple", ticker="AAPL",
               risk_idx=0, category=None, heading=heading, start=start, end=start + len(text), text=text, score=0.9, method="vector")


class Model:
    """Replies in order; each reply is a dict (sent as JSON), a string, or an exception to raise."""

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


def answer_json(text, passage=1):
    return {"answerable": True, "answer": f"It says: {text[:40]} [1]",
            "claims": [{"text": "a claim", "passage": passage, "quote": text}]}


def session(model, searches, **kw):
    seen = []

    def search(question, k):
        seen.append((question, k))
        return searches.pop(0) if searches else []

    s = ChatSession(model, search, **kw)
    s.seen = seen
    return s


# ---- the first question needs no rewrite -------------------------------------------------

def test_first_question_is_searched_as_typed_with_one_model_call():
    m = Model(answer_json(TARIFF))
    s = session(m, [[hit(TARIFF)]])
    t = s.ask("How could tariffs affect the company?")
    assert len(m.calls) == 1 and not t.rewritten and t.standalone == "How could tariffs affect the company?"
    assert t.answer.status == asking.ANSWERED and s.seen == [("How could tariffs affect the company?", 4)]


# ---- follow-ups ----------------------------------------------------------------------------

def test_follow_up_is_rewritten_with_the_conversation_and_that_is_what_is_searched():
    m = Model(answer_json(TARIFF), {"question": "What cybersecurity risks does Microsoft describe?"}, answer_json(CYBER))
    s = session(m, [[hit(TARIFF)], [hit(CYBER)]], ticker=None)
    s.ask("How could tariffs affect Apple?")
    t = s.ask("what about Microsoft cybersecurity?")
    rewrite_system, rewrite_user = m.calls[1]
    assert "How could tariffs affect Apple?" in rewrite_user and "Tariffs could" in rewrite_user  # question and a snippet of the answer
    assert "what about Microsoft cybersecurity?" in rewrite_user
    assert t.rewritten and t.standalone == "What cybersecurity risks does Microsoft describe?"
    assert s.seen[1][0] == "What cybersecurity risks does Microsoft describe?"


def test_ticker_scope_is_given_to_the_rewriter_so_the_company_can_be_named():
    m = Model(answer_json(TARIFF), {"question": "What else does AAPL say about tariffs?"}, answer_json(TARIFF))
    s = session(m, [[hit(TARIFF)], [hit(TARIFF)]], ticker="AAPL")
    s.ask("Tell me about tariffs")
    s.ask("what else?")
    assert "ticker AAPL" in m.calls[1][1]


@pytest.mark.parametrize("reply", [
    "not json at all", {"question": ""}, {"question": 5}, {"nope": 1}, {"question": "x" * 700},
    {"question": "Long rambling rewrite " * 20}, LLMError("timeout"),
])
def test_a_bad_rewrite_falls_back_to_the_question_as_typed_with_a_note(reply):
    m = Model(answer_json(TARIFF), reply, answer_json(TARIFF))
    s = session(m, [[hit(TARIFF)], [hit(TARIFF)]])
    s.ask("First question about tariffs?")
    t = s.ask("and the next one?")
    assert t.standalone == "and the next one?" and not t.rewritten and t.note
    assert "(note:" in format_turn(t)


def test_zero_history_turns_means_no_rewrite_calls_at_all():
    m = Model(answer_json(TARIFF), answer_json(TARIFF))
    s = session(m, [[hit(TARIFF)], [hit(TARIFF)]], history_turns=0)
    s.ask("first question about tariffs?")
    s.ask("second question about tariffs?")
    assert len(m.calls) == 2 and all("Conversation so far" not in user for _, user in m.calls)


def test_only_the_last_n_turns_reach_the_rewriter():
    m = Model(
        answer_json(TARIFF),                                   # turn 1 answer
        {"question": "Second standalone question here"},       # turn 2 rewrite
        answer_json(TARIFF),                                   # turn 2 answer
        {"question": "Third standalone question here"},        # turn 3 rewrite
        answer_json(TARIFF),                                   # turn 3 answer
    )
    s = session(m, [[hit(TARIFF)]] * 3, history_turns=1)
    s.ask("first distinct question about tariffs?")
    s.ask("second")
    s.ask("third")
    rewrite3_user = m.calls[3][1]
    assert "Second standalone question here" in rewrite3_user and "first distinct question" not in rewrite3_user


def test_a_failed_turn_is_not_used_as_history():
    m = Model(answer_json(TARIFF))
    boom = {"n": 0}

    def search(q, k):
        boom["n"] += 1
        if boom["n"] == 1:
            raise RuntimeError("down")
        return [hit(TARIFF)]

    s = ChatSession(m, search)
    s.ask("first question about tariffs?")           # fails
    s.ask("second question about tariffs?")          # must not trigger a rewrite call
    assert len(m.calls) == 1 and "Conversation so far" not in m.calls[0][1]


# ---- history is never evidence ---------------------------------------------------------------

def test_a_quote_from_an_earlier_answer_does_not_verify_against_this_turns_passages():
    m = Model(answer_json(TARIFF), {"question": "Tell me about cyber risk"},
              {"answerable": True, "answer": "x [1]", "claims": [{"text": "c", "passage": 1, "quote": TARIFF}]})  # quotes turn 1's text
    s = session(m, [[hit(TARIFF)], [hit(CYBER)]])
    s.ask("tariffs question here?")
    t = s.ask("and cyber?")
    assert t.answer.claims[0].verified is False and t.answer.status == asking.UNVERIFIED


# ---- other behaviour --------------------------------------------------------------------------

def test_small_talk_calls_nothing():
    m = Model()
    s = session(m, [])
    t = s.ask("thanks!")
    assert m.calls == [] and s.seen == [] and t.answer is None and "welcome" in t.note.lower()
    assert format_turn(t) == t.note


def test_empty_question_is_rejected():
    with pytest.raises(ValueError):
        session(Model(), []).ask("   ")


def test_search_failure_is_an_error_turn_and_the_session_keeps_working():
    m = Model(answer_json(TARIFF))
    calls = {"n": 0}

    def search(q, k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("database is down")
        return [hit(TARIFF)]

    s = ChatSession(m, search)
    bad = s.ask("first question about tariffs?")
    assert bad.answer.status == asking.ERROR and "database is down" in bad.answer.error
    ok = s.ask("second question about tariffs?")
    assert ok.answer.status == asking.ANSWERED


def test_nothing_retrieved_is_refused_without_calling_the_answer_model():
    m = Model()
    s = session(m, [[]])
    t = s.ask("question with no passages?")
    assert t.answer.status == asking.REFUSED and m.calls == []


def test_new_forgets_the_conversation():
    m = Model(answer_json(TARIFF), answer_json(TARIFF))
    s = session(m, [[hit(TARIFF)], [hit(TARIFF)]])
    s.ask("first question about tariffs?")
    handle_command(s, "/new")
    s.ask("second question about tariffs?")
    assert len(m.calls) == 2  # the second question needed no rewrite: history was cleared


def test_rewrite_question_without_history_is_a_no_op_and_calls_nothing():
    m = Model()
    assert rewrite_question("anything", [], m) == ("anything", "") and m.calls == []


# ---- commands ----------------------------------------------------------------------------------

def test_commands():
    s = session(Model(), [])
    assert "searching only AAPL" in handle_command(s, "/ticker aapl") and s.ticker == "AAPL"
    assert "removed" in handle_command(s, "/ticker all") and s.ticker is None
    assert handle_command(s, "/ticker").startswith("ticker filter: none")
    assert "no company" in handle_command(s, "/ticker zzzz", resolve_ticker=lambda t: False) and s.ticker is None
    assert handle_command(s, "/k 6") == "giving the model 6 passages." and s.k == 6
    for bad in ("/k", "/k x", "/k 0", "/k 99"):
        assert handle_command(s, bad).startswith("usage") and s.k == 6
    assert "no sources yet" in handle_command(s, "/sources")
    assert "unknown command /wat" in handle_command(s, "/wat")
    assert "/ticker" in handle_command(s, "/help")
    for q in ("/quit", "/exit", "/q"):
        with pytest.raises(Quit):
            handle_command(s, q)


def test_sources_shows_the_full_passages_of_the_last_answer():
    m = Model(answer_json(TARIFF))
    s = session(m, [[hit(TARIFF, heading="Tariff risk")]])
    s.ask("tariff question here?")
    out = handle_command(s, "/sources")
    assert "Tariff risk" in out and TARIFF in out


def test_format_turn_shows_rewrite_claims_and_sources():
    m = Model(answer_json(TARIFF), {"question": "Standalone version of the question"}, answer_json(TARIFF))
    s = session(m, [[hit(TARIFF)], [hit(TARIFF)]])
    s.ask("first question about tariffs?")
    text = format_turn(s.ask("and that?"))
    assert "(searching for: Standalone version of the question)" in text
    assert "[answered]" in text and "verified, 0000000001-26-000001 characters 1000-" in text and "sources" in text


def test_format_turn_shows_that_a_quote_was_found_in_another_passage():
    wrong = json.dumps({"answerable": True, "answer": "Tariffs raise costs [2].",
                        "claims": [{"text": "Tariffs raise costs.", "passage": 2, "quote": TARIFF}]})
    s = session(Model(wrong), [[hit(TARIFF), hit("A second, unrelated passage about currency translation effects on revenue.")]])
    text = format_turn(s.ask("how do tariffs matter?"))
    assert "verified, " in text and "cited [2] but the quote is in [1]" in text and "NOT VERIFIED" not in text


# ---- the interactive loop ------------------------------------------------------------------------

def drive(session, lines, **kw):
    from sec_risk_diff.chat import run_chat

    feed = iter(lines)
    out = []

    def read(prompt):
        item = next(feed)
        if isinstance(item, BaseException):
            raise item
        return item

    code = run_chat(session, read=read, write=out.append, **kw)
    return code, "\\n".join(out)


def test_loop_answers_runs_commands_and_quits():
    m = Model(answer_json(TARIFF))
    s = session(m, [[hit(TARIFF)]])
    code, out = drive(s, ["", "/ticker AAPL", "how could tariffs hurt?", "/sources", "/quit", "never reached"])
    assert code == 0 and "[answered]" in out and "searching only AAPL" in out and TARIFF in out


def test_loop_ends_on_end_of_input_and_survives_ctrl_c():
    s = session(Model(), [])
    code, out = drive(s, [KeyboardInterrupt(), EOFError()])
    assert code == 0


def test_a_cancelled_question_does_not_end_the_conversation():
    class Slow(Model):
        def complete(self, system, user):
            raise KeyboardInterrupt

    s = session(Slow(), [[hit(TARIFF)]])
    code, out = drive(s, ["a slow question here?", "/quit"])
    assert code == 0 and "(cancelled)" in out


def test_every_turn_is_saved_with_a_running_index_and_a_save_failure_is_reported_not_fatal():
    saved = []
    m = Model(answer_json(TARIFF), answer_json(TARIFF))
    s = session(m, [[hit(TARIFF)], [hit(TARIFF)]], history_turns=0)
    code, out = drive(s, ["question number one?", "question number two?", "/quit"], save=lambda i, t: saved.append((i, t.question)))
    assert saved == [(0, "question number one?"), (1, "question number two?")]

    def broken(i, t):
        raise RuntimeError("disk full")

    s2 = session(Model(answer_json(TARIFF)), [[hit(TARIFF)]])
    code, out = drive(s2, ["question number one?", "/quit"], save=broken)
    assert code == 0 and "could not save this turn: disk full" in out


# ---- search settings -----------------------------------------------------------------------------

class FakeSearcher:
    mode, filing, rerank, last_scope = "vector", "all", False, "latest filing, AAPL"


def test_mode_filing_and_rerank_commands_change_the_searcher():
    s = session(Model(), [])
    s.searcher = FakeSearcher()
    assert "search mode: hybrid" in handle_command(s, "/mode hybrid") and s.searcher.mode == "hybrid"
    assert handle_command(s, "/mode semantic").startswith("usage") and s.searcher.mode == "hybrid"
    assert handle_command(s, "/mode").startswith("usage")
    for good in ("latest", "previous", "all", "2025"):
        assert f"filings searched: {good}" in handle_command(s, f"/filing {good}") and s.searcher.filing == good
    for bad in ("/filing", "/filing 1999", "/filing newest"):
        assert handle_command(s, bad).startswith("usage") and s.searcher.filing == "2025"
    assert "rerank on" in handle_command(s, "/rerank on") and s.searcher.rerank is True
    assert "rerank off" in handle_command(s, "/rerank off") and s.searcher.rerank is False
    assert handle_command(s, "/rerank maybe").startswith("usage")


def test_search_settings_commands_say_so_when_there_is_no_searcher():
    s = session(Model(), [])
    for c in ("/mode hybrid", "/filing latest", "/rerank on"):
        assert "not available" in handle_command(s, c)


def test_the_scope_of_a_search_is_shown_with_the_answer():
    s = session(Model(answer_json(TARIFF)), [[hit(TARIFF)]])
    s.searcher = FakeSearcher()
    turn = s.ask("how could tariffs hurt?")
    assert turn.scope == "latest filing, AAPL" and "(searched: latest filing, AAPL)" in format_turn(turn)
    plain = session(Model(answer_json(TARIFF)), [[hit(TARIFF)]]).ask("how could tariffs hurt?")
    assert plain.scope == "" and "(searched" not in format_turn(plain)

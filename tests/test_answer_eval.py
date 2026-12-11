import json

from sec_risk_diff import answer_eval as ae
from sec_risk_diff import ask
from sec_risk_diff.ask import Answer, Claim
from sec_risk_diff.chat import ChatSession
from sec_risk_diff.retrieve import Hit


def hit(acc="A1", cik="111"):
    return Hit(1, acc, cik, "2026-01-01", "Co", "CO", 0, None, "H", 0, 50, "text", 0.5, "vector")


def claim(quote, ok=True, acc="A1"):
    return Claim("t", 1, quote, ok, 0, 5, acc if ok else None, "" if ok else "quote not found in the risk text")


def answer(status, *claims, sources=None):
    return Answer("q", status, "a", list(claims), sources if sources is not None else [hit()], "m")


ANSWER_CASE = {"id": "c", "kind": "answer", "must_mention": ["tariffs"]}


def test_an_answer_with_a_verified_quote_containing_the_phrase_passes():
    r = ae.score_answer(ANSWER_CASE, answer(ask.ANSWERED, claim("Tariffs can raise costs")), 2.0)
    assert r.passed and (r.claims, r.verified, r.seconds) == (1, 1, 2.0)


def test_the_phrase_must_be_in_a_verified_quote_not_just_any_quote():
    r = ae.score_answer(ANSWER_CASE, answer(ask.PARTIAL, claim("Tariffs can raise costs", ok=False), claim("Currency moves")), 1)
    assert not r.passed and "no verified quote mentions tariffs" in r.detail


def test_phrase_matching_ignores_case_and_spacing_and_accepts_any_alternative():
    case = {"id": "c", "kind": "answer", "must_mention": ["limited or no notice", "age-assurance"]}
    assert ae.score_answer(case, answer(ask.ANSWERED, claim("with  Limited\nor No Notice to users")), 1).passed
    assert ae.score_answer(case, answer(ask.ANSWERED, claim("new Age-Assurance systems")), 1).passed


def test_a_refusal_of_an_answerable_question_fails_and_an_error_fails():
    assert "refused" in ae.score_answer(ANSWER_CASE, answer(ask.REFUSED), 1).detail
    err = Answer("q", ask.ERROR, error="boom")
    r = ae.score_answer(ANSWER_CASE, err, 1)
    assert not r.passed and "boom" in r.detail
    assert not ae.score_answer({"id": "r", "kind": "refuse"}, err, 1).passed      # an error is not a correct refusal


def test_an_answer_with_no_verified_quote_fails():
    r = ae.score_answer(ANSWER_CASE, answer(ask.UNVERIFIED, claim("Tariffs", ok=False)), 1)
    assert not r.passed and "no quote could be verified" in r.detail


def test_refuse_cases_pass_on_a_refusal_or_on_no_verified_claim_but_fail_on_a_verified_answer():
    case = {"id": "r", "kind": "refuse"}
    assert ae.score_answer(case, answer(ask.REFUSED), 1).passed
    assert ae.score_answer(case, answer(ask.UNVERIFIED, claim("made up", ok=False)), 1).passed
    r = ae.score_answer(case, answer(ask.ANSWERED, claim("Revenue was large and grew in the year")), 1)
    assert not r.passed and "unanswerable" in r.detail


def test_multi_company_cases_need_verified_quotes_from_enough_companies():
    case = {"id": "m", "kind": "multi", "min_companies": 2}
    two = answer(ask.ANSWERED, claim("a", acc="A1"), claim("b", acc="B1"), sources=[hit("A1", "111"), hit("B1", "222")])
    one = answer(ask.ANSWERED, claim("a", acc="A1"), claim("b", acc="A1"), sources=[hit("A1", "111"), hit("B1", "222")])
    assert ae.score_answer(case, two, 1, ciks_of=ae.verified_companies).passed
    r = ae.score_answer(case, one, 1, ciks_of=ae.verified_companies)
    assert not r.passed and "1 company" in r.detail
    failed_b = Claim("t", 1, "b", False, None, None, "B1", "quote not found in the risk text")   # a failed claim that still names its filing
    unverified_other = answer(ask.PARTIAL, claim("a", acc="A1"), failed_b, sources=[hit("A1", "111"), hit("B1", "222")])
    assert ae.verified_companies(unverified_other) == {"111"}        # an unverified quote earns no credit


def test_a_follow_up_that_expects_a_rewrite_fails_when_it_was_not_rewritten():
    case = {"id": "s", "kind": "answer", "expect_rewrite": True}
    a = answer(ask.ANSWERED, claim("Anything long enough here"))
    assert not ae.score_answer(case, a, 1, rewritten=False).passed
    assert ae.score_answer(case, a, 1, rewritten=True).passed


# ---- running a set -----------------------------------------------------------------------------

class Scripted:
    name = "fake"

    def __init__(self, *replies):
        self.replies = list(replies)

    def complete(self, system, user):
        return json.dumps(self.replies.pop(0))


PASSAGE = "Tariffs can raise the cost of components and the Company may be unable to pass those costs to customers."


def reply(quote):
    return {"answerable": True, "answer": "Tariffs raise costs [1].", "claims": [{"text": "t", "passage": 1, "quote": quote}]}


def test_run_cases_scores_each_case_with_a_fresh_conversation_and_a_sequence_in_one():
    llm = Scripted(reply(PASSAGE),                                   # case 1
                   reply(PASSAGE),                                   # sequence turn 1
                   {"question": "What do tariffs do to Apple's costs?"}, reply(PASSAGE))   # turn 2: rewrite, then answer
    hits = [Hit(1, "A1", "111", "2026-01-01", "Apple", "AAPL", 0, None, "H", 0, len(PASSAGE), PASSAGE, 0.5, "vector")]

    def new_session(ticker):
        return ChatSession(llm, lambda q, k: hits, ticker=ticker)

    ticks = iter(range(0, 100, 2))
    cases = [
        {"id": "one", "kind": "answer", "question": "tariffs?", "must_mention": ["tariffs"]},
        {"id": "seq", "kind": "sequence", "turns": [
            {"question": "What about supply?", "must_mention": ["tariffs"]},
            {"question": "And tariffs?", "must_mention": ["tariffs"], "expect_rewrite": True}]},
    ]
    results = ae.run_cases(cases, new_session, lambda: next(ticks))
    assert [r.passed for r in results] == [True, True]
    assert results[1].kind == "sequence" and len(results[1].turns) == 2 and results[1].verified == 2
    assert all(r.seconds == 2 for r in results[0:1])
    s = ae.summarise(results)
    assert (s.cases, s.passed, s.claims, s.verified) == (2, 2, 3, 3)
    assert s.by_kind == {"answer": (1, 1), "sequence": (1, 1)}
    assert "2/2 cases passed" in ae.format_results(results)


def test_a_failed_turn_fails_the_sequence_and_names_the_turn():
    llm = Scripted(reply(PASSAGE), reply("A sentence that is nowhere in the passage at all."))
    hits = [Hit(1, "A1", "111", "2026-01-01", "Apple", "AAPL", 0, None, "H", 0, len(PASSAGE), PASSAGE, 0.5, "vector")]
    cases = [{"id": "seq", "kind": "sequence", "turns": [
        {"question": "first?", "must_mention": ["tariffs"]}, {"question": "second?", "must_mention": ["tariffs"], "history": 0}]}]
    results = ae.run_cases(cases, lambda t: ChatSession(llm, lambda q, k: hits, history_turns=0), lambda: 0.0)
    assert not results[0].passed and "turn(s) 2 failed" in results[0].detail

import json

import pytest

from sec_risk_diff import ask
from sec_risk_diff.llm import LLMError
from sec_risk_diff.retrieve import Hit

P1 = "Tariffs can raise the cost of components and the Company may be unable to pass those costs to customers."
P2 = "A strong dollar reduces the translated value of revenue earned outside the United States."


def hit(text, start, acc="ACC-1", heading="Heading"):
    return Hit(1, acc, "1", "2026-09-26", "Example Corp", "EXM", 0, "Cat", heading, start, start + len(text), text, 0.9, "vector")


HITS = [hit(P1, 1000), hit(P2, 5000, acc="ACC-2", heading="Currency")]


class Scripted:
    name = "scripted"

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, system, user):
        self.calls.append((system, user))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)


def reply(claims, answerable=True, answer="Tariffs raise costs [1]."):
    return {"answerable": answerable, "answer": answer, "claims": claims}


def claim(passage=1, quote=P1, text="Tariffs raise costs."):
    return {"text": text, "passage": passage, "quote": quote}


def run(r, hits=HITS):
    llm = Scripted(r)
    return ask.answer_question("How do tariffs affect the company?", hits, llm), llm


def test_a_correct_cited_answer_is_answered_with_spans_in_the_filing():
    a, llm = run(reply([claim(quote="raise the cost of components and the Company may be unable to pass those costs")]))
    assert a.status == ask.ANSWERED and a.model == "scripted"
    (c,) = a.claims
    assert c.verified and c.accession == "ACC-1"
    offset = P1.index("raise the cost")
    assert c.start == 1000 + offset and c.end == c.start + len("raise the cost of components and the Company may be unable to pass those costs")


def test_prompt_numbers_the_passages_and_names_company_period_and_risk():
    _, llm = run(reply([claim()]))
    user = llm.calls[0][1]
    assert "[1] Example Corp, 10-K for the period ending 2026-09-26. Risk: Heading" in user and "[2] Example Corp" in user
    assert P1 in user and P2 in user and user.endswith("Question: How do tariffs affect the company?")


def test_an_invented_quote_makes_the_answer_unverified():
    a, _ = run(reply([claim(quote="The Company expects tariffs to disappear entirely by next year.")]))
    assert a.status == ask.UNVERIFIED and not a.claims[0].verified and a.claims[0].start is None


def test_one_bad_claim_makes_the_answer_partial():
    a, _ = run(reply([claim(), claim(quote="A sentence that appears in no passage whatsoever here.")]))
    assert a.status == ask.PARTIAL


def test_a_real_quote_cited_to_the_wrong_passage_is_caught():
    a, _ = run(reply([claim(passage=2, quote=P1)]))  # P1 is real, but it is passage 1
    assert a.status == ask.UNVERIFIED


def test_passage_numbers_out_of_range_or_malformed_are_flagged():
    for bad in (0, 3, -1, "1", True, None):
        a, _ = run(reply([{"text": "t", "passage": bad, "quote": P1}]))
        assert a.status == ask.UNVERIFIED and not a.claims[0].verified, bad


def test_no_claims_is_not_a_verified_answer():
    a, _ = run(reply([]))
    assert a.status == ask.UNVERIFIED


def test_model_saying_not_answerable_is_a_refusal_not_an_invention():
    a, _ = run(reply([], answerable=False, answer="The passages do not discuss this."))
    assert a.status == ask.REFUSED and a.answer == "The passages do not discuss this." and a.claims == []


def test_nothing_retrieved_means_refusal_without_calling_the_model():
    a, llm = run(reply([claim()]), hits=[])
    assert a.status == ask.REFUSED and llm.calls == []


@pytest.mark.parametrize("bad", ["not json", "[]", '{"answer": "x"}', '{"answerable": "yes", "answer": "x"}', '{"answerable": true, "answer": "x", "claims": "no"}'])
def test_unusable_replies_are_errors(bad):
    a, _ = run(bad)
    assert a.status == ask.ERROR and "unusable model reply" in a.error


def test_model_failure_is_an_error_not_a_crash():
    a, _ = run(LLMError("Could not reach Ollama"))
    assert a.status == ask.ERROR and "Ollama" in a.error and a.sources == HITS


def test_fenced_json_is_accepted():
    a, _ = run("```json\n" + json.dumps(reply([claim()])) + "\n```")
    assert a.status == ask.ANSWERED

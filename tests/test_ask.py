import json
from dataclasses import replace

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


def test_a_real_quote_cited_to_the_wrong_passage_is_verified_where_it_really_is():
    a, _ = run(reply([claim(passage=2, quote=P1)]))  # P1 is real, but it is passage 1
    c = a.claims[0]
    assert a.status == ask.ANSWERED and c.verified
    assert c.passage == 1 and c.accession == "ACC-1"            # attributed to the passage that holds it
    assert (c.start, c.end) == (1000, 1000 + len(P1))           # span in the filing, not in the wrong passage
    assert "cited [2]" in c.reason and "in [1]" in c.reason     # the slip is recorded, not hidden


def test_a_quote_in_no_passage_stays_unverified_even_with_several_passages():
    a, _ = run(reply([claim(passage=2, quote="Tariffs will be abolished across every market by next spring, say executives.")]))
    assert a.status == ask.UNVERIFIED and not a.claims[0].verified and a.claims[0].passage == 2


def test_a_quote_whose_end_was_altered_is_not_rescued_by_another_passage():
    altered = P1[:-1] + " entirely."          # starts like P1, ends with words the filing does not have
    a, _ = run(reply([claim(passage=1, quote=altered)]))
    assert a.status == ask.UNVERIFIED


def test_rescue_only_applies_to_real_passage_numbers():
    for bad in (0, 3):                        # no such passage: still flagged even though the words are real
        a, _ = run(reply([{"text": "t", "passage": bad, "quote": P1}]))
        assert not a.claims[0].verified and "no passage" in a.claims[0].reason


def test_prompt_tells_the_model_to_cite_the_right_passage_and_not_to_add_end_punctuation():
    _, llm = run(reply([claim()]))
    system = llm.calls[0][0]
    assert "cite the passage the quote was copied from" in system
    assert "Never add or change punctuation at the end of a quote" in system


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


# ---- display ------------------------------------------------------------------------------------

def test_sources_list_each_risk_once_even_when_retrieved_from_two_years_and_chunks():
    same = "Tariffs and trade disputes can raise the cost of components"
    hits = [hit(P1, 1, heading=same), hit(P1, 2, heading=same), hit(P1, 3, heading=same), hit(P2, 4, heading="Currency risk")]
    hits[0], hits[1], hits[2] = (replace(hits[0], report_date="2025-09-27"), replace(hits[1], report_date="2026-09-26"),
                                 replace(hits[2], report_date="2025-09-27"))
    lines = ask.format_sources(hits)
    assert len(lines) == 2
    assert lines[0].startswith("  [1,2,3] EXM 2025-09-27, 2026-09-26") and same in lines[0]
    assert lines[1].startswith("  [4] EXM") and "Currency risk" in lines[1]


def test_a_long_heading_is_shown_in_full_up_to_the_limit_and_marked_when_cut():
    heading = "The Company's business can be impacted by political events " * 3   # about 180 chars
    assert heading.strip() in ask.format_sources([hit(P1, 1, heading=heading)])[0]
    cut = ask.format_sources([hit(P1, 1, heading="word " * 80)], limit=50)[0]
    assert cut.endswith("…") and len(cut.split("  ")[-1]) <= 50


def test_the_same_heading_for_different_companies_stays_separate():
    a, b = hit(P1, 1, heading="Same heading"), replace(hit(P1, 2, heading="Same heading"), ticker="OTH")
    assert len(ask.format_sources([a, b])) == 2


def test_long_quotes_are_cut_with_a_marker_and_short_ones_are_untouched():
    assert ask.format_quote("short quote") == "short quote"
    assert ask.format_quote("x " * 200).endswith("…") and len(ask.format_quote("x " * 200)) <= 160


TITLE = "Currency swings can reduce the reported value of our overseas revenue."


def test_a_quote_from_the_risk_title_is_verified_at_the_titles_offset():
    h = replace(hit(P2, 5000, heading=TITLE), risk_start=4000)  # passage is a later chunk of the risk
    claims = ask.check_claims({"claims": [{"text": "t", "passage": 1, "quote": TITLE}]}, [h])
    c = claims[0]
    assert c.verified and (c.start, c.end) == (4000, 4000 + len(TITLE))
    assert "title" in c.reason


def test_a_title_quote_needs_the_exact_title_and_a_known_risk_start():
    h = replace(hit(P2, 5000, heading=TITLE), risk_start=4000)
    altered = TITLE.replace("reduce", "wipe out")
    assert not ask.check_claims({"claims": [{"text": "t", "passage": 1, "quote": altered}]}, [h])[0].verified
    no_start = hit(P2, 5000, heading=TITLE)  # risk_start unknown: no offset can be proved
    assert not ask.check_claims({"claims": [{"text": "t", "passage": 1, "quote": TITLE}]}, [no_start])[0].verified

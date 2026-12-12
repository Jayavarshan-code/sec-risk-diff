import json

from sec_risk_diff.align import MODIFIED, UNCHANGED, Match
from sec_risk_diff.judge import candidates, judge_pair, word_edits
from sec_risk_diff.segment import Risk

BASE = ("Our operations depend on suppliers in several countries and any disruption could raise costs. " * 4).strip()


def risk(body):
    return Risk(index=0, category=None, heading="Supply chain risk could harm us.", body=body, start=0, end=len(body), signature="x")


def pair(new_body, ratio=0.99, label=UNCHANGED):
    return Match(label, risk(BASE), risk(new_body), 0.99, ratio)


class Fake:
    name = "fake"

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, system, user):
        self.calls.append(user)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)


ADDED = BASE + " Conflict in the Middle East has already delayed deliveries of key components."


def test_word_edits_find_an_inserted_sentence_with_its_offset_in_the_new_text():
    new = risk(ADDED)
    edits = word_edits("x " + risk(BASE).body, "x " + new.body)
    assert len(edits) == 1 and edits[0].kind == "insert" and edits[0].old == ""
    assert ("x " + new.body)[edits[0].new_start:edits[0].new_end] == "Conflict in the Middle East has already delayed deliveries of key components."


def test_only_unchanged_pairs_with_some_difference_are_candidates():
    same, edited, modified = pair(BASE, 1.0), pair(ADDED), pair(ADDED, label=MODIFIED)
    assert candidates([same, edited, modified]) == [edited]


def test_a_substantive_edit_with_a_verified_quote_at_the_edit_becomes_modified():
    llm = Fake({"substantive": True, "quote": "Conflict in the Middle East has already delayed deliveries", "reason": "new event"})
    v = judge_pair(pair(ADDED), llm)
    assert v.label == MODIFIED and v.verified and "Middle East" in llm.calls[0]


def test_an_invented_quote_never_changes_the_label():
    v = judge_pair(pair(ADDED), Fake({"substantive": True, "quote": "A war in Asia has closed every factory we own", "reason": "x"}))
    assert v.label == UNCHANGED and v.substantive is True and not v.verified


def test_a_real_quote_that_is_not_at_an_edit_is_not_evidence():
    quote = "Our operations depend on suppliers in several countries"   # real text, but unchanged
    v = judge_pair(pair(ADDED), Fake({"substantive": True, "quote": quote, "reason": "x"}))
    assert v.label == UNCHANGED and not v.verified


def test_cosmetic_silent_or_broken_answers_keep_the_label():
    punct = BASE.replace("costs.", "costs;", 1)
    for reply in ({"substantive": False, "quote": "", "reason": "punctuation"}, "no json here", {"reason": "x"}):
        assert judge_pair(pair(ADDED), Fake(reply)).label == UNCHANGED
    from sec_risk_diff.llm import LLMError
    assert judge_pair(pair(ADDED), Fake(LLMError("down"))).label == UNCHANGED
    assert judge_pair(pair(BASE, 1.0), Fake({"substantive": True})).verified is False   # identical text: model not even asked

"""Structured changes: edit selection, boilerplate filtering and code checks on each claim."""

import json

from sec_risk_diff.align import MODIFIED, NEW, REMOVED, Match
from sec_risk_diff.analyze import (
    PARTIAL, UNVERIFIED, VERIFIED, analyze_match, build_prompt, changed_passages, is_boilerplate_edit, select_edits,
)
from sec_risk_diff.segment import Risk

BOILER = "all of which can materially adversely affect the Company’s business, reputation, results of operations, financial condition and stock price."
OLD_T = "Talent loss can disrupt the business and raise costs, " + BOILER
NEW_T = "Talent loss have led and are expected to continue to disrupt the business and raise costs."
SHARED = "The Company relies on suppliers located in several regions of the world."
OLD_FILING = "Pre.\nH1.\n" + OLD_T + " " + SHARED + "\nTail."
NEW_FILING = "Preface.\nH2.\n" + NEW_T + " " + SHARED + " The Company added a data centre in Texas this year.\nEnd."


def risk(filing, marker, heading="H"):
    s = filing.index(marker)
    e = filing.index("\nEnd.") if "\nEnd." in filing else filing.index("\nTail.")
    return Risk(index=0, category=None, heading=heading, body="", start=s, end=e, signature="bold")


OLD_R, NEW_R = risk(OLD_FILING, "Talent loss"), risk(NEW_FILING, "Talent loss")
MOD = Match(MODIFIED, OLD_R, NEW_R, 0.9, 0.8)

ADDED_Q = "The Company added a data centre in Texas this year."
OLD_Q = "Talent loss can disrupt the business and raise costs,"
NEW_Q = "Talent loss have led and are expected to continue to disrupt the business and raise costs."


class Fake:
    name = "fake"

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append(user)
        return json.dumps(self.reply)


def run(changes, match=MOD, old=OLD_FILING, new=NEW_FILING):
    reply = {"summary": "s", "significance": "medium", "changes": changes}
    return analyze_match(match, old_filing_text=old, new_filing_text=new, llm=Fake(reply), program_pick=False)


def ch(type, old_quote="", new_quote="", description="d"):
    return {"type": type, "description": description, "old_quote": old_quote, "new_quote": new_quote}


# ---- edit selection -------------------------------------------------------------

def test_boilerplate_edit_is_recognised_and_real_edit_is_not():
    assert is_boilerplate_edit(BOILER.rstrip("."), "")
    assert is_boilerplate_edit("can", "could")
    assert not is_boilerplate_edit("can", "have led and are expected to continue to")
    assert not is_boilerplate_edit("", "tariff refunds")
    assert not is_boilerplate_edit("", "")


def test_punctuation_only_differences_are_not_edits():
    assert changed_passages("costs, and more.", "costs. and more") == []


def test_boilerplate_trimming_is_dropped_but_the_short_factual_edit_survives_and_leads():
    spans = select_edits(OLD_T, NEW_T)
    flat = " | ".join(r + " -> " + a for r, a in spans)
    assert "materially adversely" not in flat
    assert "have led and are expected to continue" in spans[0][1]  # first, although short


def test_numbers_outrank_everything():
    old = "a " + "x " * 80 + "ordering up to 150 days."
    new = "a " + "y " * 80 + "ordering up to 90 days."
    spans = select_edits(old, new)
    assert any("150" in r or "90" in a for r, a in spans[:1])


def test_prompt_states_the_length_direction_so_growth_is_not_called_shrinkage():
    assert "new text is longer" in build_prompt(MOD, "short text here", "a much longer text here")
    assert "new text is shorter" in build_prompt(MOD, "a much longer text here", "short text here")


def test_prompt_tells_the_model_when_only_boilerplate_differs():
    p = build_prompt(MOD, "Same risk. " + BOILER, "Same risk.")
    assert "no edits other than the standard adverse-effect wording" in p


# ---- claim checks ---------------------------------------------------------------

def test_true_added_and_softened_claims_verify():
    f = run([ch("added", new_quote=ADDED_Q), ch("strengthened", old_quote=OLD_Q, new_quote=NEW_Q)])
    assert f.status == VERIFIED
    assert [c.status for c in f.changes] == [VERIFIED, VERIFIED]
    assert len(f.evidence) == 3 and all(e.verified for e in f.evidence)


def test_added_claim_is_rejected_when_the_words_were_already_in_the_old_risk():
    f = run([ch("added", new_quote=SHARED)])  # SHARED exists in both years
    c = f.changes[0]
    assert c.status == UNVERIFIED and "already in the old risk" in c.reason
    assert f.status == PARTIAL or f.status == UNVERIFIED
    assert f.status != VERIFIED


def test_removed_claim_is_rejected_when_the_words_are_still_in_the_new_risk():
    f = run([ch("removed", old_quote=SHARED)])
    assert f.changes[0].status == UNVERIFIED and "still in the new risk" in f.changes[0].reason


def test_true_removed_claim_verifies():
    f = run([ch("removed", old_quote=OLD_Q)])
    assert f.changes[0].status == VERIFIED and f.status == VERIFIED


def test_missing_required_quote_is_rejected():
    assert "needs the new_quote" in run([ch("added")]).changes[0].reason
    assert "needs the old_quote" in run([ch("removed")]).changes[0].reason
    assert "needs the old_quote" in run([ch("strengthened", new_quote=NEW_Q)]).changes[0].reason


def test_unknown_type_and_malformed_items_are_rejected_not_trusted():
    f = run([ch("exploded", new_quote=ADDED_Q), "just text"])
    assert [c.status for c in f.changes] == [UNVERIFIED, UNVERIFIED]
    assert "unknown change type" in f.changes[0].reason
    assert f.status != VERIFIED


def test_fabricated_quote_fails_even_with_a_plausible_type():
    f = run([ch("added", new_quote="The Company opened a new office in Mars this year.")])
    assert f.changes[0].status == UNVERIFIED and f.status == UNVERIFIED


def test_identical_old_and_new_quotes_cannot_be_a_change():
    f = run([ch("reworded", old_quote=SHARED, new_quote=SHARED)])
    assert "identical" in f.changes[0].reason


def test_one_bad_claim_makes_the_finding_partial_not_verified():
    f = run([ch("added", new_quote=ADDED_Q), ch("added", new_quote=SHARED)])
    assert f.status == PARTIAL


def test_no_changes_listed_is_not_verified():
    f = run([])
    assert f.status == UNVERIFIED and f.changes == []


def test_new_risk_may_not_carry_an_old_quote():
    new_only = Match(NEW, None, NEW_R, 0.0, 0.0)
    f = run([ch("added", old_quote=OLD_Q, new_quote=ADDED_Q)], match=new_only)
    assert f.changes[0].status == UNVERIFIED and "no old text" in f.changes[0].reason


def test_removed_risk_with_removed_claim_verifies():
    gone = Match(REMOVED, OLD_R, None, 0.0, 0.0)
    f = run([ch("removed", old_quote=OLD_Q)], match=gone)
    assert f.status == VERIFIED


def test_changes_are_serialised_for_the_report_file():
    d = run([ch("added", new_quote=ADDED_Q)]).to_dict()
    assert d["changes"][0]["type"] == "added" and d["changes"][0]["status"] == VERIFIED

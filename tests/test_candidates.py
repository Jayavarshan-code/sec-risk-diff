"""Code-chosen candidate changes: the model picks ids, code supplies exact quotes and checks the claim."""

import json

from sec_risk_diff.align import MODIFIED, NEW, REMOVED, Match
from sec_risk_diff.analyze import (
    ERROR, ONLY_WORDING_SUMMARY, PARTIAL, UNVERIFIED, VERIFIED, analyze_match, build_candidate_prompt, build_candidates,
    is_trivial_edit,
)
from sec_risk_diff.segment import Risk

BOILER = "all of which can materially adversely affect the Company’s business, reputation, results of operations, financial condition and stock price."
S_SHARED = "The Company relies on suppliers located in several regions of the world."
S_TALENT_OLD = "Periods of intense competition for talent can lead to increased costs for the Company."
S_TALENT_NEW = "Periods of intense competition for talent have led and are expected to continue to lead to increased costs for the Company."
S_ADDED = "The Company added a data centre in Texas this year to meet demand."
S_REMOVED = "The Company maintains insurance that may not cover every possible loss."

S_MID = "Component shortages could delay product shipments and raise costs for the Company."
OLD_TXT = f"{S_SHARED} {S_TALENT_OLD} {S_REMOVED} {S_MID} Costs rise, {BOILER}"
NEW_TXT = f"{S_SHARED} {S_TALENT_NEW} {S_MID} {S_ADDED} Costs rise."
OLD_FILING = "Pre.\nH1.\n" + OLD_TXT + "\nTail."
NEW_FILING = "Preface.\nH2.\n" + NEW_TXT + "\nEnd."


def risk(filing, marker, end_marker):
    return Risk(index=0, category=None, heading="Heading", body="", start=filing.index(marker), end=filing.index(end_marker),
                signature="bold")


OLD_R, NEW_R = risk(OLD_FILING, S_SHARED, "\nTail."), risk(NEW_FILING, S_SHARED, "\nEnd.")
MOD = Match(MODIFIED, OLD_R, NEW_R, 0.9, 0.8)


class Fake:
    name = "fake"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append(user)
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r)


def reply(*changes, summary="s", sig="medium"):
    return {"summary": summary, "significance": sig, "changes": [{"id": i, "type": t, "description": "d"} for i, t in changes]}


def run(fake, match=MOD, old=OLD_FILING, new=NEW_FILING, **kw):
    return analyze_match(match, old_filing_text=old, new_filing_text=new, llm=fake, **kw)


def cands():
    return build_candidates(MOD, OLD_TXT, NEW_TXT)


# ---- candidates -----------------------------------------------------------------

def test_every_candidate_quote_is_an_exact_substring_of_its_risk():
    cs = cands()
    assert cs
    for c in cs:
        assert (not c.old_sentence or c.old_sentence in OLD_TXT) and (not c.new_sentence or c.new_sentence in NEW_TXT)
        assert len(c.old_sentence or c.new_sentence) >= 25  # long enough for the verifier


def test_the_short_modal_edit_becomes_the_top_candidate_with_both_sentences():
    top = cands()[0]
    assert top.kind == "replaced" and top.id == "E1"
    assert top.old_sentence == S_TALENT_OLD and top.new_sentence == S_TALENT_NEW
    assert "have led and are expected to continue to" in top.changed


def test_new_and_dropped_sentences_have_the_right_kind_and_one_side_only():
    by_kind = {c.kind: c for c in cands()}
    assert by_kind["added"].new_sentence == S_ADDED and by_kind["added"].old_sentence == ""
    assert by_kind["removed"].old_sentence == S_REMOVED and by_kind["removed"].new_sentence == ""


def test_boilerplate_only_edits_produce_no_candidate():
    assert build_candidates(MOD, "Same risk sentence here for sure. " + BOILER, "Same risk sentence here for sure.") == []


def test_plural_swaps_are_trivial_but_signal_words_numbers_and_names_are_not():
    assert is_trivial_edit("technology", "technologies") and is_trivial_edit("program", "programs")
    assert is_trivial_edit("", "services")  # a lone added common word
    assert not is_trivial_edit("can", "")          # signal word
    assert not is_trivial_edit("", "Texas")        # proper name
    assert not is_trivial_edit("90", "150")        # number
    assert not is_trivial_edit("risk", "threat")   # a real word swap


def test_two_edits_in_one_sentence_make_one_candidate():
    old = "The Company ships products to customers in Europe and Asia every single quarter."
    new = "The Company ships products to customers in Europe, Asia and Africa every single month."
    cs = build_candidates(MOD, old, new)
    assert len(cs) == 1 and cs[0].kind == "replaced"


def test_candidates_are_capped_and_ranked_numbers_first():
    old = " ".join(f"Sentence number {i} says something quite ordinary here." for i in range(20))
    new = " ".join(f"Sentence number {i} says something quite different here." for i in range(20)).replace("number 7 says something quite different", "number 7 says up to 150 of something quite different")
    cs = build_candidates(MOD, old, new)
    from sec_risk_diff.analyze import MAX_CANDIDATES

    assert len(cs) == MAX_CANDIDATES and "150" in cs[0].new_sentence


def test_new_and_removed_risks_offer_their_opening_sentences():
    text = " ".join(f"This is a reasonably long sentence number {i} about an exposure the company faces." for i in range(15))
    n = build_candidates(Match(NEW, None, NEW_R, 0, 0), "", text)
    assert len(n) == 10 and all(c.kind == "added" and c.new_sentence and not c.old_sentence for c in n)
    r = build_candidates(Match(REMOVED, OLD_R, None, 0, 0), text, "")
    assert all(c.kind == "removed" and c.old_sentence and not c.new_sentence for c in r)


def test_prompt_lists_candidates_not_the_whole_texts():
    p = build_candidate_prompt(MOD, OLD_TXT, NEW_TXT, cands())
    assert "E1 [rewritten sentence]" in p and S_TALENT_NEW in p
    assert "OLD REPORT TEXT" not in p and "NEW REPORT TEXT" not in p
    assert "new text is" in p


# ---- the model picks ids; code supplies and checks ----------------------------------

def test_valid_picks_become_verified_changes_with_exact_spans():
    cs = {c.kind: c for c in cands()}
    f = run(Fake(reply(("E1", "strengthened"), (cs["added"].id, "added"), (cs["removed"].id, "removed"))))
    assert f.status == VERIFIED and [c.status for c in f.changes] == [VERIFIED] * 3
    for e in f.evidence:
        filing = OLD_FILING if e.side == "old" else NEW_FILING
        assert filing[e.start:e.end] == e.quote


def test_the_model_cannot_supply_its_own_quote_through_an_id_item():
    item = {"id": "E1", "type": "strengthened", "description": "d", "new_quote": "made up words that do not exist anywhere"}
    f = run(Fake({"summary": "s", "significance": "low", "changes": [item]}))
    assert all(e.quote in (OLD_FILING + NEW_FILING) for e in f.evidence)


def test_unknown_id_is_rejected():
    f = run(Fake(reply(("E99", "added"))), retry=False)
    assert f.changes[0].status == UNVERIFIED and "unknown candidate id" in f.changes[0].reason


def test_type_must_fit_the_candidate_kind():
    added = next(c for c in cands() if c.kind == "added")
    f = run(Fake(reply((added.id, "removed"))), retry=False)  # model says 'removed' about text that was added
    assert f.changes[0].status == UNVERIFIED and "does not fit" in f.changes[0].reason
    f2 = run(Fake(reply(("E1", "added"))), retry=False)  # E1 is a rewrite, not an addition
    assert f2.changes[0].status == UNVERIFIED


def test_only_wording_differences_skip_the_model_entirely():
    fake = Fake(reply(("E1", "added")))
    same_old = "Pre.\nH1.\nStable sentence about suppliers in the region. " + BOILER + "\nTail."
    same_new = "Preface.\nH2.\nStable sentence about suppliers in the region.\nEnd."
    m = Match(MODIFIED, risk(same_old, "Stable", "\nTail."), risk(same_new, "Stable", "\nEnd."), 0.9, 0.8)
    f = run(fake, match=m, old=same_old, new=same_new)
    assert fake.prompts == [] and f.summary == ONLY_WORDING_SUMMARY and f.significance == "low" and f.status == VERIFIED


# ---- retry -----------------------------------------------------------------------

def test_a_failed_pick_is_retried_once_with_the_problem_spelled_out_and_the_better_answer_wins():
    fake = Fake(reply(("E99", "added")), reply(("E1", "strengthened")))
    f = run(fake)
    assert len(fake.prompts) == 2 and "unknown candidate id 'E99'" in fake.prompts[1]
    assert f.attempts == 2 and f.status == VERIFIED and f.changes[0].type == "strengthened"


def test_a_verified_first_answer_is_not_retried():
    fake = Fake(reply(("E1", "strengthened")))
    f = run(fake)
    assert len(fake.prompts) == 1 and f.attempts == 1


def test_retry_that_is_no_better_keeps_the_first_answer():
    fake = Fake(reply(("E1", "strengthened"), ("E99", "added")), reply(("E98", "added"), ("E97", "added")))
    f = run(fake)
    assert f.attempts == 2 and [c.type for c in f.changes] == ["strengthened", "added"]


def test_a_failed_retry_cannot_replace_a_good_answer_and_a_timeout_is_not_retried():
    fake = Fake(reply(("E1", "strengthened"), ("E99", "added")), "not json at all")
    assert run(fake).changes[0].status == VERIFIED
    timeout = Fake(__import__("sec_risk_diff.llm", fromlist=["LLMError"]).LLMError("timed out"))
    f = run(timeout)
    assert f.status == ERROR and len(timeout.prompts) == 1


def test_unreadable_first_reply_gets_a_second_chance():
    fake = Fake("this is not json", reply(("E1", "strengthened")))
    f = run(fake)
    assert f.status == VERIFIED and f.attempts == 2 and "could not be read" in fake.prompts[1]


def test_retry_can_be_turned_off():
    fake = Fake(reply(("E99", "added")))
    run(fake, retry=False)
    assert len(fake.prompts) == 1


def test_a_lone_dropped_negation_counts_as_a_signal_edit_but_a_dropped_sentence_does_not():
    from sec_risk_diff.analyze import _edit_priority

    assert _edit_priority("not", "") == 2
    assert _edit_priority("", "no") == 2
    assert _edit_priority("The Company maintains insurance that may not cover every possible loss.", "") == 0
    assert _edit_priority("can", "have led and are expected to continue to") == 2
    assert _edit_priority("up to 150 days", "") == 3


def test_a_plural_only_change_yields_no_candidate():
    old = "The Company runs one repurchase program under board authority every year."
    new = "The Company runs one repurchase programs under board authority every year."
    assert build_candidates(MOD, old, new) == []


def test_a_sentence_too_short_to_quote_is_widened_to_its_neighbour():
    old = "Costs rose. The Company relies on a single supplier for the main display panel."
    new = "Costs fell. The Company relies on a single supplier for the main display panel."
    cs = build_candidates(MOD, old, new)
    assert len(cs) == 1
    assert len(cs[0].old_sentence) >= 25 and len(cs[0].new_sentence) >= 25
    assert cs[0].old_sentence in old and cs[0].new_sentence in new


def test_a_brand_new_sentence_outranks_routine_rewording_even_when_the_rewrite_is_longer():
    shared = "The Company relies on suppliers located in several regions of the world and says so."
    old = f"{shared} The quarterly figures remained broadly stable throughout the period under review."
    new = (f"{shared} The quarterly figures stayed broadly stable throughout the whole period under review. "
           "Governments may refuse to refund tariffs already paid by the Company.")
    top = build_candidates(MOD, old, new)[0]
    assert top.kind == "added" and "refund" in top.new_sentence


def test_prompt_markers_are_not_valid_change_types_and_the_retry_names_the_valid_ones():
    from sec_risk_diff.analyze import CHANGE_NEEDS, KIND_LABEL

    assert not set(KIND_LABEL.values()) & set(CHANGE_NEEDS)
    fake = Fake(reply(("E1", "replaced")), reply(("E1", "strengthened")))
    f = run(fake)
    assert "is not a change type; for E1 use one of: " in fake.prompts[1] and "strengthened" in fake.prompts[1]
    assert f.status == VERIFIED


def test_hyphenated_and_attached_digits_are_not_figures_but_real_figures_are():
    from sec_risk_diff.analyze import _edit_priority

    assert _edit_priority("such as the COVID-19 pandemic,", "") == 0
    assert _edit_priority("", "model A12 chips") == 0
    assert _edit_priority("up to 150 days", "") == 3
    assert _edit_priority("", "grew 12% in 2026") == 3


def test_grammar_compression_is_not_a_modal_flip_but_a_real_flip_is():
    from sec_risk_diff.analyze import _edit_priority

    assert _edit_priority("which can create", "creating") == 0  # shorter, same meaning
    assert _edit_priority("can", "have led and are expected to continue to") == 2


def test_a_rewrite_with_a_lot_of_net_new_text_outranks_a_plain_rewrite():
    shared = "The Company relies on suppliers located in several regions of the world and says so."
    old = f"{shared} Governments sometimes tax imports of the Company's products in some markets."
    new = (f"{shared} Governments sometimes tax imports of the Company's products in some markets, and if those taxes are "
           "later overturned the Company may be unable to collect any refund of the amounts it has already paid.")
    other_old = "Plain sentence about components being supplied by partners across Asia."
    other_new = "Plain sentence about components being supplied by partners across Asia and Europe."
    cs = build_candidates(MOD, old + " " + other_old, new + " " + other_new)
    assert "refund" in cs[0].new_sentence and cs[0].priority == 1


def test_a_long_swap_of_similar_length_is_not_mistaken_for_new_content():
    old = "The Company says governments sometimes restrict imports citing strategic defence considerations, regulatory preferences, diplomatic friction, budgetary pressure."
    new = "The Company says governments sometimes restrict imports owing to employment worries, industrial protection goals, voter sentiment, currency instability."
    cs = build_candidates(MOD, old, new)
    assert len(cs) == 1 and cs[0].kind == "replaced" and cs[0].priority == 0
    assert len(cs[0].changed) > 120  # a real, long swap: the guard is net growth, not the size of the added text


def test_the_prompt_forbids_calling_a_change_inside_an_existing_risk_a_new_risk():
    from sec_risk_diff.analyze import SYSTEM_PROMPT

    assert 'Never call a change "a new risk"' in SYSTEM_PROMPT


# ---- program pick -----------------------------------------------------------------

def _other_id():
    return next(c.id for c in cands() if c.id != "E1")


def test_program_adds_its_top_candidate_when_the_model_skips_it():
    f = run(Fake(reply((_other_id(), "added"))))
    top = [c for c in f.changes if c.candidate == "E1"]
    assert len(top) == 1 and top[0].source == "program" and top[0].status == VERIFIED
    assert top[0].old_quote == S_TALENT_OLD and top[0].new_quote == S_TALENT_NEW
    assert top[0].description.startswith("Selected by the program")
    assert all(c.source == "model" for c in f.changes if c.candidate != "E1")


def test_program_does_not_duplicate_a_candidate_the_model_already_picked():
    f = run(Fake(reply(("E1", "strengthened"))))
    assert [c.candidate for c in f.changes].count("E1") == 1
    assert all(c.source == "model" for c in f.changes)


def test_program_pick_can_be_switched_off():
    f = run(Fake(reply((_other_id(), "added"))), program_pick=False)
    assert not any(c.source == "program" for c in f.changes)


def test_program_never_adds_to_an_error_finding():
    from sec_risk_diff.llm import LLMError
    f = run(Fake(LLMError("down")))
    assert f.status == ERROR and f.changes == []


def test_program_does_not_touch_new_or_removed_risks():
    f = run(Fake(reply()), match=Match(NEW, None, NEW_R, 0.0, 0.0))
    assert not any(c.source == "program" for c in f.changes)


# ---- page furniture ---------------------------------------------------------------

def test_page_footers_and_page_number_swaps_are_not_edits():
    from sec_risk_diff.analyze import is_page_furniture, is_trivial_edit
    assert is_trivial_edit("", "14 PART I Item 1A") and is_trivial_edit("16 PART I Item 1A", "")
    assert is_page_furniture("21", "20")


def test_real_number_changes_are_not_page_furniture():
    from sec_risk_diff.analyze import is_page_furniture
    assert not is_page_furniture("5", "6 percent")
    assert not is_page_furniture("", "$5 billion")
    assert not is_page_furniture("3", "")           # a lone number dropped is not a page number
    assert not is_page_furniture("90", "150")
    assert not is_page_furniture("17", "Our cloud-based and AI products and services may be misused")


def test_a_footer_does_not_become_the_top_candidate():
    old = "The Company relies on suppliers located in several regions of the world. 14 PART I Item 1A"
    new = "The Company relies on suppliers located in several regions of the world. 15 PART I Item 1A"
    assert build_candidates(MOD, old, new) == []

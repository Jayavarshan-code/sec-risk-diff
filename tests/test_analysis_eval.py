import pytest

from sec_risk_diff.analysis_eval import ReviewKeyError, evaluate_analysis, format_result

FILING = "Tariff refunds may not be collected. The company has experienced attrition and it is expected to continue."


def finding(new_index, summary="", evidence=(), changes=(), status="verified"):
    return {"new_index": new_index, "status": status, "summary": summary,
            "evidence": [{"verified": v, "quote": q} for q, v in evidence],
            "changes": [{"status": s, "description": d} for s, d in changes]}


KEY = {"items": [
    {"new_index": 1, "must_mention": ["refunds"]},
    {"new_index": 2, "must_mention": ["expected to continue"], "false_claims": ["insurance"]},
]}


def test_phrase_in_a_verified_quote_counts_for_both_measures():
    r = evaluate_analysis({"findings": [finding(1, evidence=[("Tariff refunds may not be collected.", True)]), finding(2)]}, KEY, FILING)
    assert r["quote_hits"] == 1 and r["mention_hits"] == 1
    assert r["misses"] == [(2, "expected to continue", "not mentioned")]


def test_phrase_only_in_prose_counts_as_mention_not_quote():
    r = evaluate_analysis({"findings": [finding(1, summary="Apple warns about tariff refunds."), finding(2)]}, KEY, FILING)
    assert r["quote_hits"] == 0 and r["mention_hits"] == 1


def test_phrase_in_an_unverified_quote_does_not_count():
    r = evaluate_analysis({"findings": [finding(1, evidence=[("Tariff refunds may not be collected.", False)]), finding(2)]}, KEY, FILING)
    assert r["quote_hits"] == 0 and r["mention_hits"] == 0


def test_missing_finding_is_a_miss():
    r = evaluate_analysis({"findings": [finding(1, summary="tariff refunds")]}, KEY, FILING)
    assert (2, "expected to continue", "no finding") in r["misses"]


def test_curly_quotes_and_case_do_not_matter():
    key = {"items": [{"new_index": 1, "must_mention": ["company’s"]}]}
    r = evaluate_analysis({"findings": [finding(1, summary="The COMPANY'S risk")]}, key, "The company's risk")
    assert r["mention_hits"] == 1


def test_a_repeated_false_claim_is_counted():
    r = evaluate_analysis({"findings": [finding(2, summary="It removed Insurance language.")]}, KEY, FILING)
    assert r["false_claims_repeated"] == 1 and r["false_claims_checked"] == 1


def test_review_phrase_missing_from_the_filing_is_refused():
    with pytest.raises(ReviewKeyError, match="not in the filing"):
        evaluate_analysis({"findings": []}, {"items": [{"new_index": 1, "must_mention": ["Mars colony"]}]}, FILING)


def test_claims_and_quotes_are_counted_and_old_reports_have_no_claims():
    f = finding(1, evidence=[("a", True), ("b", False)], changes=[("verified", "x"), ("unverified", "y")])
    r = evaluate_analysis({"findings": [f, finding(2)]}, KEY, FILING)
    assert (r["quotes"], r["quotes_verified"], r["claims"], r["claims_confirmed"]) == (2, 1, 2, 1)
    old = evaluate_analysis({"findings": [finding(1), finding(2)]}, KEY, FILING)
    assert old["claims"] == 0 and "n/a" in format_result(old)


def test_alternative_wordings_and_short_words_must_be_whole_words():
    key = {"items": [{"new_index": 1, "must_mention": ["artificial intelligence|AI"]}]}
    filing = "Artificial intelligence changes things."
    assert evaluate_analysis({"findings": [finding(1, summary="New AI risk")]}, key, filing)["mention_hits"] == 1
    assert evaluate_analysis({"findings": [finding(1, summary="They said so")]}, key, filing)["mention_hits"] == 0  # 'said' is not 'AI'


def test_a_modified_risk_called_a_new_risk_is_counted_but_a_new_risk_is_not():
    key = {"items": []}
    fs = [
        {"label": "modified", "new_index": 1, "status": "verified", "summary": "The company added a new risk about AI.", "evidence": [], "changes": []},
        {"label": "modified", "new_index": 2, "status": "verified", "summary": "", "evidence": [], "changes": [{"status": "verified", "description": "New risk: X"}]},
        {"label": "modified", "new_index": 3, "status": "verified", "summary": "A new sentence about AI.", "evidence": [], "changes": []},
        {"label": "new", "new_index": 4, "status": "verified", "summary": "A new risk.", "evidence": [], "changes": []},
    ]
    r = evaluate_analysis({"findings": fs}, key, "x")
    assert r["mislabelled_new_risk"] == 2 and r["modified"] == 3

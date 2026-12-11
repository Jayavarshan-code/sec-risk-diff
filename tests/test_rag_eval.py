import pytest

from sec_risk_diff import rag_eval
from sec_risk_diff.rag_eval import evaluate_retrieval, score_question
from sec_risk_diff.retrieve import Hit


def hit(acc, idx):
    return Hit(idx, acc, "1", None, None, None, idx, None, "h", 0, 1, "t", 0.0, "vector")


def q(qid, *gold):
    return {"id": qid, "question": "?", "cik": "1", "gold": [{"accession": a, "idx": i} for a, i in gold]}


def test_rank_is_the_position_of_the_first_correct_chunk():
    r = score_question(q("a", ("A", 3)), [hit("A", 1), hit("B", 3), hit("A", 3)])
    assert r.rank == 3  # same risk index in another filing does not count


def test_no_correct_chunk_means_no_rank():
    assert score_question(q("a", ("A", 3)), [hit("A", 1)]).rank is None
    assert score_question(q("a", ("A", 3)), []).rank is None


def test_found_counts_distinct_gold_risks_in_the_top_five_only():
    hits = [hit("A", 1), hit("A", 1), hit("A", 2), hit("B", 9), hit("B", 8), hit("A", 3)]  # gold A3 is 6th
    r = score_question(q("a", ("A", 1), ("A", 2), ("A", 3)), hits, by_risk=False)
    assert (r.found, r.gold) == (2, 3)  # chunk level: the 6th chunk is outside the top five


def test_risk_level_scoring_counts_a_split_risk_once():
    hits = [hit("A", 1), hit("A", 1), hit("A", 1), hit("B", 9), hit("A", 2), hit("A", 3)]
    assert rag_eval.collapse_to_risks(hits) == [("A", 1), ("B", 9), ("A", 2), ("A", 3)]
    r = score_question(q("a", ("A", 2)), hits)
    assert r.rank == 3  # chunk level would say 5: the three chunks of risk A1 do not push it down
    assert score_question(q("a", ("A", 2)), hits, by_risk=False).rank == 5
    assert score_question(q("a", ("A", 1), ("A", 2), ("A", 3)), hits).found == 3


def test_a_risk_ranks_where_its_best_chunk_ranked():
    assert rag_eval.collapse_to_risks([hit("B", 9), hit("A", 1), hit("B", 9)]) == [("B", 9), ("A", 1)]


def results_of(ranks):
    return rag_eval.summarise([rag_eval.QuestionResult(f"q{i}", r, 1 if r and r <= 5 else 0, 1) for i, r in enumerate(ranks)])


def test_sign_test_values():
    assert rag_eval.sign_test(0, 0) == 1.0
    assert rag_eval.sign_test(4, 3) == pytest.approx(1.0)
    assert rag_eval.sign_test(10, 0) == pytest.approx(2 / 1024)
    assert rag_eval.sign_test(0, 10) == rag_eval.sign_test(10, 0)


def test_compare_counts_wins_and_reports_the_difference():
    a = results_of([1, 1, 1, 2, None])
    b = results_of([1, 2, None, 1, None])
    c = rag_eval.compare(a, b)
    assert (c.n, c.a_only, c.b_only) == (5, 2, 1)
    assert c.diff == pytest.approx(0.2)
    assert c.diff_low <= c.diff <= c.diff_high
    assert c.p_value == pytest.approx(1.0)


def test_compare_of_a_run_with_itself_is_zero():
    a = results_of([1, 2, 3, None])
    c = rag_eval.compare(a, a)
    assert (c.a_only, c.b_only, c.diff, c.mrr_diff) == (0, 0, 0, 0)


def test_compare_needs_shared_questions():
    a = results_of([1])
    b = rag_eval.summarise([rag_eval.QuestionResult("other", 1, 1, 1)])
    with pytest.raises(ValueError):
        rag_eval.compare(a, b)


def test_wilson_interval_contains_the_estimate_and_narrows_with_more_questions():
    lo, hi = rag_eval.wilson_interval(57, 60)
    assert lo < 0.95 < hi
    lo2, hi2 = rag_eval.wilson_interval(285, 300)
    assert hi2 - lo2 < hi - lo
    assert rag_eval.wilson_interval(0, 0) == (0.0, 1.0)


def test_group_breakdown_and_report():
    rs = [rag_eval.QuestionResult("a", 1, 1, 1, "early"), rag_eval.QuestionResult("b", None, 0, 1, "late")]
    m = rag_eval.summarise(rs)
    groups = rag_eval.by_group(m)
    assert groups["early"].hit[1] == 1.0 and groups["late"].hit[1] == 0.0
    text = rag_eval.format_report([("x", m), ("y", m)], baseline="x")
    assert "by question group" in text and "p=" in text and "95% range" in text


def test_metrics_aggregate_across_questions():
    questions = [q("one", ("A", 1)), q("two", ("A", 2)), q("three", ("A", 3)), q("four", ("A", 4))]
    results = {
        "one": [hit("A", 1)],  # rank 1
        "two": [hit("A", 9), hit("A", 2)],  # rank 2
        "three": [hit("A", 9), hit("A", 8), hit("A", 7), hit("A", 6), hit("A", 5), hit("A", 3)],  # rank 6
        "four": [hit("A", 9)],  # miss
    }
    m = evaluate_retrieval(questions, lambda qu: results[qu["id"]])
    assert m.n == 4
    assert m.hit == {1: 0.25, 3: 0.5, 5: 0.5}
    assert m.mrr == pytest.approx((1 + 0.5 + 1 / 6 + 0) / 4)
    assert m.recall_at_5 == pytest.approx(0.5)
    assert m.misses == ["four"]


def test_partial_recall_is_averaged_per_question():
    m = evaluate_retrieval([q("a", ("A", 1), ("A", 2))], lambda _: [hit("A", 1)])
    assert m.recall_at_5 == 0.5 and m.hit[1] == 1.0


def test_no_questions_is_an_error():
    with pytest.raises(ValueError):
        evaluate_retrieval([], lambda _: [])

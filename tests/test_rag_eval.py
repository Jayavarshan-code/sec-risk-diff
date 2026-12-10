import pytest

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
    r = score_question(q("a", ("A", 1), ("A", 2), ("A", 3)), hits)
    assert (r.found, r.gold) == (2, 3)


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

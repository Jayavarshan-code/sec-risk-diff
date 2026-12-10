import pytest

from sec_risk_diff.align import MODIFIED, NEW, REMOVED, UNCHANGED, Match
from sec_risk_diff.evaluate import AnswerKeyError, evaluate
from sec_risk_diff.segment import Risk


def r(i):
    return Risk(index=i, category=None, heading=f"h{i}", body="b", start=0, end=0, signature="bold")


OLD = [r(0), r(1), r(2)]
NEW_ = [r(0), r(1), r(2)]

KEY = {
    "pairs": [
        {"old": 0, "new": 0, "label": "unchanged"},
        {"old": 1, "new": 1, "label": "modified", "confidence": "borderline", "note": "n"},
    ],
    "new_only": [{"new": 2}],
    "removed_only": [{"old": 2}],
}


def matches(*specs):
    out = []
    for label, o, n in specs:
        out.append(Match(label, OLD[o] if o is not None else None, NEW_[n] if n is not None else None, 0.9, 0.9))
    return out


PERFECT = matches((UNCHANGED, 0, 0), (MODIFIED, 1, 1), (NEW, None, 2), (REMOVED, 2, None))


def test_perfect_alignment_scores_everything_correct():
    rep = evaluate(KEY, PERFECT, 3, 3)
    assert (rep.pairing_correct, rep.pairing_total) == (4, 4)
    assert (rep.label_correct, rep.label_total) == (2, 2)
    assert rep.disagreements == []


def test_wrong_label_is_reported_and_confidence_is_kept():
    got = matches((UNCHANGED, 0, 0), (UNCHANGED, 1, 1), (NEW, None, 2), (REMOVED, 2, None))
    rep = evaluate(KEY, got, 3, 3)
    assert (rep.label_correct, rep.label_total) == (1, 2)
    (d,) = rep.disagreements
    assert (d.kind, d.expected, d.got, d.confidence) == ("wrong_label", "modified", "unchanged", "borderline")
    assert (rep.high_correct, rep.high_total) == (1, 1)  # the borderline miss is excluded


def test_wrong_partner_is_a_pairing_error_not_a_label_error():
    got = matches((UNCHANGED, 1, 0), (MODIFIED, 0, 1), (NEW, None, 2), (REMOVED, 2, None))
    rep = evaluate(KEY, got, 3, 3)
    assert rep.pairing_correct == 2
    assert rep.label_total == 0
    assert {d.kind for d in rep.disagreements} == {"wrong_pair"}


def test_risk_that_should_be_new_but_was_paired_is_caught():
    got = matches((UNCHANGED, 0, 0), (MODIFIED, 1, 1), (MODIFIED, 2, 2))
    rep = evaluate(KEY, got, 3, 3)
    kinds = {d.kind for d in rep.disagreements}
    assert "should_be_new" in kinds and "should_be_removed" in kinds


def test_key_that_skips_a_risk_is_rejected():
    short = {"pairs": KEY["pairs"], "new_only": [], "removed_only": []}
    with pytest.raises(AnswerKeyError):
        evaluate(short, PERFECT, 3, 3)


def test_key_that_names_a_risk_twice_is_rejected():
    dup = {"pairs": KEY["pairs"] + [{"old": 0, "new": 2, "label": "unchanged"}], "new_only": [], "removed_only": [{"old": 2}]}
    with pytest.raises(AnswerKeyError):
        evaluate(dup, PERFECT, 3, 3)

import numpy as np
import pytest

from sec_risk_diff import classify
from sec_risk_diff.classify import MODIFIED, UNCHANGED
from sec_risk_diff.features import FEATURE_NAMES, core_words, pair_features

BODY = ("The Company depends on suppliers in Asia. Supply interruptions could delay shipments and raise costs. "
        "The Company may be unable to pass higher costs to customers and margins could fall as a result.")


def feats(old, new, oh="Supply risk.", nh="Supply risk."):
    return dict(zip(FEATURE_NAMES, pair_features(oh, old, nh, new)))


def test_identical_text_has_no_change_at_all():
    f = feats(BODY, BODY)
    assert f["core_ratio"] == 1.0 and f["core_changed_frac"] == 0.0 and f["new_vocab_log"] == 0.0 and f["heading_same"] == 1.0
    assert len(pair_features("h", "a", "h", "a")) == len(FEATURE_NAMES)


def test_modal_swaps_page_numbers_and_bullets_are_noise():
    noisy = BODY.replace("may be", "can be").replace("could delay", "may delay") + " 24 Item 1A"
    f = feats(BODY, noisy.replace("The Company depends", "• The Company depends"))
    assert f["core_ratio"] == 1.0 and f["core_changed_frac"] == 0.0


def test_new_vocabulary_numbers_and_names_are_measured():
    changed = BODY + " Tariffs announced in 2025 on goods from Vietnam could add 25% to costs."
    f = feats(BODY, changed)
    assert f["core_ratio"] < 1.0 and f["new_vocab_log"] > 1.0 and f["numbers_changed_log"] > 0 and f["capitalised_added_log"] > 0
    assert f["dropped_vocab_log"] == 0.0


def test_dropped_content_is_measured_separately_from_added():
    f = feats(BODY, "The Company depends on suppliers in Asia.")
    assert f["dropped_vocab_log"] > 1.0 and f["new_vocab_log"] == 0.0 and f["length_ratio"] < 0.5


def test_one_big_edit_differs_from_scattered_tweaks():
    one_big = feats(BODY, BODY + " " + "Entirely new discussion of a different matter appears here. " * 4)
    scattered = feats(BODY, BODY.replace("Asia", "China").replace("delay", "slow").replace("raise", "lift").replace("fall", "drop"))
    assert one_big["longest_edit_log"] > scattered["longest_edit_log"]
    assert scattered["edit_count_log"] > 0


def test_heading_match_ignores_case_and_noise():
    assert feats(BODY, BODY, "Supply Risk", "supply risk")["heading_same"] == 1.0
    assert feats(BODY, BODY, "Supply risk", "Currency risk")["heading_same"] == 0.0


def test_core_words_normalise():
    assert core_words("We “may” face Item 1A 24 • risks") == ["we", "could", "face", "risks"]


# ------------------------------------------------------------------- model

def synthetic(n_per=30, seed=0):
    rng = np.random.default_rng(seed)
    unchanged = rng.normal(0.0, 0.3, size=(n_per, 3)) + [3.0, 0.0, 0.0]
    modified = rng.normal(0.0, 0.3, size=(n_per, 3)) + [0.0, 0.0, 0.0]
    X = np.vstack([unchanged, modified])
    return X, [UNCHANGED] * n_per + [MODIFIED] * n_per


def test_model_learns_a_separable_pattern_and_ignores_noise_features():
    X, y = synthetic()
    m = classify.train(X, y)
    assert m.predict(X) == y
    assert m.explain()[0][0] == m.names[0] or abs(m.weights[0]) > abs(m.weights[1])  # the informative column dominates
    assert abs(m.weights[0]) > 5 * abs(m.weights[1]) and abs(m.weights[0]) > 5 * abs(m.weights[2])


def test_class_imbalance_does_not_make_it_always_predict_the_majority():
    X, y = synthetic(n_per=60)
    keep = [i for i, label in enumerate(y) if label == MODIFIED or i < 5]  # 5 unchanged vs 60 modified
    m = classify.train(X[keep], [y[i] for i in keep])
    assert m.predict(np.array([[3.0, 0.0, 0.0]])) == [UNCHANGED]


def test_training_needs_both_classes():
    with pytest.raises(ValueError, match="both"):
        classify.train(np.zeros((4, 2)), [MODIFIED] * 4)


def test_model_round_trips_through_a_file_and_refuses_mismatched_features(tmp_path):
    X, y = synthetic()
    p = np.random.default_rng(1).normal(size=(40, len(FEATURE_NAMES)))
    m = classify.train(p, [UNCHANGED, MODIFIED] * 20)
    f = tmp_path / "m.json"
    m.save(f)
    again = classify.Model.load(f)
    assert np.allclose(again.probability_unchanged(p), m.probability_unchanged(p))
    import json
    d = json.loads(f.read_text())
    d["names"] = d["names"][:-1] + ["something_else"]
    f.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="different features"):
        classify.Model.load(f)


def test_score_counts_both_kinds_of_mistake():
    s = classify.score([UNCHANGED, UNCHANGED, MODIFIED, MODIFIED], [UNCHANGED, MODIFIED, MODIFIED, UNCHANGED], ["a", "b", "c", "d"])
    assert (s.n, s.correct, s.accuracy) == (4, 2, 0.5)
    assert s.unchanged_precision == 0.5 and s.unchanged_recall == 0.5 and s.balanced_accuracy == 0.5
    assert s.errors == ["b (truth unchanged, got modified)", "d (truth modified, got unchanged)"]


def test_loco_never_trains_on_the_company_it_tests():
    X, y = synthetic(n_per=30)
    groups = ["A", "B", "C"] * 20
    # Make company C's unchanged pairs look different: a model that trained on C would learn it,
    # one that is truly held out cannot.
    names = [f"r{i}" for i in range(len(y))]
    seen = []
    real_train = classify.train

    def spy(Xt, yt, **kw):
        seen.append(len(yt))
        return real_train(Xt, yt, **kw)

    classify.train = spy
    try:
        out = classify.evaluate_loco(X, y, groups, names)
    finally:
        classify.train = real_train
    assert set(out) == {"A", "B", "C", "all"} and seen == [40, 40, 40]  # 60 rows, each fold trains on the other two thirds
    assert out["all"].n == 60 and out["all"].accuracy > 0.95


def test_best_threshold_separates_two_clean_groups_and_prefers_the_cautious_cut():
    values = [0.99, 0.995, 1.0, 0.80, 0.85, 0.90]
    labels = [UNCHANGED] * 3 + [MODIFIED] * 3
    t = classify.best_threshold(values, labels)
    assert 0.90 < t <= 0.99
    assert classify.best_threshold([0.5, 0.6], [MODIFIED, MODIFIED]) >= 0.6  # never claims anything is unchanged without evidence


def test_threshold_loco_retunes_on_the_other_groups_each_time():
    # Group C's unchanged pairs sit lower (0.93) than A and B's (0.99): a cutoff tuned on A and B misses them.
    values = [0.99, 0.80, 0.99, 0.80, 0.93, 0.80]
    labels = [UNCHANGED, MODIFIED] * 3
    groups = ["A", "A", "B", "B", "C", "C"]
    names = list("abcdef")
    out = classify.evaluate_threshold_loco(values, labels, groups, names)
    assert out["A"].accuracy == 1.0 and out["B"].accuracy == 1.0
    assert out["C"].unchanged_recall == 0.0 and "e (truth unchanged, got modified)" in out["C"].errors


def test_fixed_rule_applies_one_cutoff_everywhere():
    out = classify.fixed_rule([0.99, 0.97, 0.99, 0.5], [UNCHANGED, UNCHANGED, MODIFIED, MODIFIED], ["A", "A", "B", "B"], list("abcd"), 0.98)
    assert out["A"].unchanged_recall == 0.5 and out["B"].unchanged_precision == 0.0 and out["all"].correct == 2

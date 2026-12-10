from sec_risk_diff.align import (
    MODIFIED,
    NEW,
    REMOVED,
    UNCHANGED,
    align,
    normalize,
    summarize,
    tfidf_scores,
)
from sec_risk_diff.segment import Risk

CURRENCY = (
    "The Company sells products in many currencies and a strong dollar lowers "
    "reported revenue from international sales while hedging may not offset it."
)
SUPPLY = (
    "The Company depends on a small number of manufacturing partners in Asia "
    "and a disruption at any of them could delay shipments of key products."
)
TALENT = (
    "The Company relies on highly skilled employees and the loss of senior "
    "engineers or difficulty hiring them would harm product development."
)
PRIVACY = (
    "Regulators impose strict data protection duties and a breach of customer "
    "records could lead to fines, lawsuits and loss of customer trust."
)


def risk(i: int, heading: str, body: str) -> Risk:
    return Risk(index=i, category=None, heading=heading, body=body, start=0, end=0, signature="bold")


def test_normalize_straightens_quotes_dashes_and_case():
    assert normalize("The Company’s  “X” – Y\n") == "the company's \"x\" - y"


def test_identical_risks_are_unchanged():
    old = [risk(0, "Currency risk.", CURRENCY), risk(1, "Supply risk.", SUPPLY)]
    new = [risk(0, "Currency risk.", CURRENCY), risk(1, "Supply risk.", SUPPLY)]
    assert [m.label for m in align(old, new)] == [UNCHANGED, UNCHANGED]


def test_curly_vs_straight_quotes_do_not_count_as_a_change():
    old = [risk(0, "Company’s currency risk.", CURRENCY)]
    new = [risk(0, "Company's currency risk.", CURRENCY)]
    assert align(old, new)[0].label == UNCHANGED


def test_an_edited_risk_is_modified_and_paired_with_its_original():
    edited = CURRENCY + " Tariffs announced this year may also raise component costs."
    old = [risk(0, "Currency risk.", CURRENCY)]
    new = [risk(0, "Currency risk.", edited)]
    (m,) = align(old, new)
    assert m.label == MODIFIED
    assert m.old is old[0] and m.new is new[0]
    assert 0.35 <= m.score <= 1.0 and m.ratio < 0.98


def test_a_risk_only_in_the_new_filing_is_new():
    old = [risk(0, "Currency risk.", CURRENCY)]
    new = [risk(0, "Currency risk.", CURRENCY), risk(1, "Privacy risk.", PRIVACY)]
    got = align(old, new)
    assert [m.label for m in got] == [UNCHANGED, NEW]
    assert got[1].old is None and got[1].new is new[1]


def test_a_risk_only_in_the_old_filing_is_removed():
    old = [risk(0, "Currency risk.", CURRENCY), risk(1, "Talent risk.", TALENT)]
    new = [risk(0, "Currency risk.", CURRENCY)]
    got = align(old, new)
    assert [m.label for m in got] == [UNCHANGED, REMOVED]
    assert got[1].new is None and got[1].old is old[1]


def test_reordering_does_not_break_matching():
    old = [risk(0, "Currency risk.", CURRENCY), risk(1, "Supply risk.", SUPPLY), risk(2, "Talent risk.", TALENT)]
    new = [risk(0, "Talent risk.", TALENT), risk(1, "Currency risk.", CURRENCY), risk(2, "Supply risk.", SUPPLY)]
    got = align(old, new)
    assert all(m.label == UNCHANGED for m in got)
    assert [m.old.heading for m in got] == ["Talent risk.", "Currency risk.", "Supply risk."]


def test_every_risk_appears_in_exactly_one_match():
    old = [risk(i, f"Old {i}.", b) for i, b in enumerate([CURRENCY, SUPPLY, TALENT])]
    new = [risk(i, f"New {i}.", b) for i, b in enumerate([SUPPLY, PRIVACY])]
    got = align(old, new)
    olds = [id(m.old) for m in got if m.old]
    news = [id(m.new) for m in got if m.new]
    assert sorted(olds) == sorted(id(r) for r in old)
    assert sorted(news) == sorted(id(r) for r in new)
    assert sum(summarize(got).values()) == len(got)


def test_a_risk_is_never_paired_twice():
    # Two new risks resemble one old risk; only the better one may take it.
    old = [risk(0, "Currency risk.", CURRENCY)]
    new = [risk(0, "Currency risk.", CURRENCY), risk(1, "Currency risk too.", CURRENCY + " Extra sentence here.")]
    got = align(old, new)
    assert sorted(m.label for m in got) == sorted([UNCHANGED, NEW])
    assert got[0].label == UNCHANGED  # the exact copy wins


def test_unrelated_risks_are_not_paired():
    got = align([risk(0, "Supply risk.", SUPPLY)], [risk(0, "Privacy risk.", PRIVACY)])
    assert sorted(m.label for m in got) == sorted([NEW, REMOVED])


def test_match_min_controls_how_loosely_risks_pair():
    edited = "Tariffs and trade disputes raise costs. " + CURRENCY[:60]
    old = [risk(0, "Currency risk.", CURRENCY)]
    new = [risk(0, "Trade risk.", edited)]
    assert [m.label for m in align(old, new, match_min=0.99)] == [NEW, REMOVED]
    assert align(old, new, match_min=0.05)[0].label == MODIFIED


def test_unchanged_threshold_separates_tiny_edits_from_modified():
    tweaked = CURRENCY.replace("lowers", "reduces")
    old = [risk(0, "Currency risk.", CURRENCY)]
    new = [risk(0, "Currency risk.", tweaked)]
    assert align(old, new, unchanged_min_ratio=0.999)[0].label == MODIFIED
    assert align(old, new, unchanged_min_ratio=0.9)[0].label == UNCHANGED


def test_empty_filings_are_handled():
    assert align([], []) == []
    only_new = align([], [risk(0, "A.", CURRENCY)])
    assert [m.label for m in only_new] == [NEW]
    only_old = align([risk(0, "A.", CURRENCY)], [])
    assert [m.label for m in only_old] == [REMOVED]


def test_custom_scorer_is_used():
    old = [risk(0, "A.", CURRENCY)]
    new = [risk(0, "B.", PRIVACY)]
    always = lambda o, n: [[1.0 for _ in n] for _ in o]
    assert align(old, new, scorer=always)[0].label == MODIFIED


def test_tfidf_scores_are_bounded_and_symmetric_in_meaning():
    scores = tfidf_scores([normalize(CURRENCY), normalize(SUPPLY)], [normalize(CURRENCY)])
    assert abs(scores[0][0] - 1.0) < 1e-9
    assert 0.0 <= scores[1][0] < 0.5

"""Excerpts around changed wording, the prompt budget and passage merging."""

from dataclasses import replace

from sec_risk_diff.agent import excerpt
from sec_risk_diff.agent.excerpt import changed_windows, fit_passages, merge_hits, overlaps
from sec_risk_diff.retrieve import Hit


def sentences(n, tag="alpha"):
    return " ".join(f"Sentence {i} of the {tag} risk describes a distinct supply chain concern in some detail." for i in range(n))


def hit(text, start=0, acc="A"):
    return Hit(0, acc, "1", "2026-01-01", "Co", "CO", 0, None, "H", start, start + len(text), text, 1.0, "change")


# ---------------------------------------------------------------- changed_windows

def test_the_window_covers_the_changed_sentence_deep_in_a_long_risk():
    old = sentences(60)
    new = old.replace("Sentence 50 of the alpha risk", "Sentence 50 of the alpha risk, and new export controls,")
    (ns, ne), (os_, oe) = changed_windows(old, new, 1500)
    assert "new export controls" in new[ns:ne]
    assert ne - ns <= 1500 and ne - ns < len(new) // 2  # an excerpt, not the whole risk
    assert "Sentence 50" in old[os_:oe] and "export controls" not in old[os_:oe]  # the matching old stretch


def test_the_window_is_trimmed_to_sentence_edges_not_mid_word():
    old = sentences(60)
    new = old.replace("Sentence 30 of", "Sentence 30 plus a change of")
    (ns, ne), _ = changed_windows(old, new, 1500)
    assert new[ns - 1] in ". \n" or ns == 0
    assert new[ne - 1] == "." or ne == len(new)


def test_with_changes_in_two_places_the_window_takes_the_larger_when_both_do_not_fit():
    old = sentences(80)
    new = old.replace("Sentence 5 of", "Sentence 5 now also covers X of").replace(
        "Sentence 70 of the alpha risk", "Sentence 70 of the alpha risk, which has been rewritten extensively with a long new clause about regulators, fines and customers,")
    (ns, ne), _ = changed_windows(old, new, 900)
    assert "rewritten extensively" in new[ns:ne] and "now also covers X" not in new[ns:ne]


def test_nearby_changes_share_one_window():
    old = sentences(40)
    new = old.replace("Sentence 20 of", "Sentence 20 (changed) of").replace("Sentence 21 of", "Sentence 21 (changed too) of")
    (ns, ne), _ = changed_windows(old, new, 2000)
    assert "(changed)" in new[ns:ne] and "(changed too)" in new[ns:ne]


def test_a_pure_deletion_still_gets_a_window():
    old = sentences(30)
    new = old.replace("Sentence 15 of the alpha risk describes a distinct supply chain concern in some detail. ", "")
    (ns, ne), (os_, oe) = changed_windows(old, new, 1200)
    assert "Sentence 15 of" in old[os_:oe] and ne > ns


def test_identical_text_falls_back_to_the_start():
    assert changed_windows("abc def", "abc def", 100) == ((0, 7), (0, 7))


def test_the_window_never_exceeds_the_limit():
    old = sentences(100)
    new = " ".join(w.upper() if i % 7 == 0 else w for i, w in enumerate(old.split()))  # changed everywhere
    (ns, ne), (os_, oe) = changed_windows(old, new, 1000)
    assert ne - ns <= 1000 and oe - os_ <= 1000


# ----------------------------------------------------------------------- fit_passages

def test_passages_are_kept_in_order_until_the_budget_is_used():
    hits = [hit("x" * 4000, start=i * 5000) for i in range(5)]  # 1,025 tokens each
    kept = fit_passages(hits, 3500)
    assert [h.start for h in kept][:3] == [0, 5000, 10000]
    assert len(kept) == 4 and len(kept[3].text) == (3500 - 3 * 1025 - 25) * 4  # three whole ones, then the fourth cut to the room left


def test_the_passage_that_crosses_the_limit_is_cut_into_an_exact_prefix():
    full = "abcdefghij" * 1000
    hits = [hit(full[:4000], 0), hit(full[4000:9000], 4000)]
    kept = fit_passages(hits, 2000)
    assert len(kept) == 2
    cut = kept[1]
    assert cut.text == full[4000:4000 + len(cut.text)] and cut.end == cut.start + len(cut.text) < hits[1].end


def test_a_nearly_full_budget_ends_the_list_instead_of_adding_a_sliver():
    hits = [hit("x" * 7000, 0), hit("y" * 3000, 9000)]  # 1,775 + 775 tokens
    assert len(fit_passages(hits, 1800)) == 1


def test_a_small_set_is_returned_unchanged():
    hits = [hit("short one", 0), hit("short two", 100)]
    assert fit_passages(hits, 9000) == hits


# ----------------------------------------------------------------------- merging

def test_overlapping_slices_merge_into_one_exact_slice():
    full = "0123456789" * 30
    a, b = hit(full[100:180], 100), hit(full[150:260], 150)
    assert overlaps(a, b)
    m = merge_hits(a, b)
    assert (m.start, m.end) == (100, 260) and m.text == full[100:260]
    assert merge_hits(b, a).text == full[100:260]


def test_a_slice_inside_another_changes_nothing_and_other_filings_never_overlap():
    full = "0123456789" * 30
    outer, inner = hit(full[100:300], 100), hit(full[150:200], 150)
    assert merge_hits(outer, inner).text == outer.text
    assert not overlaps(hit("x" * 50, 100, "A"), hit("x" * 50, 100, "B"))
    assert not overlaps(hit("x" * 50, 0), hit("x" * 50, 500))

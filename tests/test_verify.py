from sec_risk_diff.verify import normalise_quote, verify_quote

SENT_A = "The Company depends on component and product manufacturing provided by outsourcing partners."
SENT_B = "A strong dollar can reduce reported revenue from international sales."
TEXT = "Preface text.\n" + SENT_A + "\nSecond line.\n" + SENT_B + "\nTrailing."
A0 = TEXT.index(SENT_A)
B0 = TEXT.index(SENT_B)
A_SPAN = (A0 - 1, A0 + len(SENT_A) + 14)  # risk A: its line and "Second line."
B_SPAN = (B0, B0 + len(SENT_B))


def test_exact_quote_is_verified_with_its_exact_span():
    quote = "component and product manufacturing provided by outsourcing partners"
    r = verify_quote(quote, TEXT, *A_SPAN)
    assert r.verified and r.reason == "ok"
    assert TEXT[r.start:r.end] == quote


def test_span_indexes_the_whole_text_not_the_slice():
    r = verify_quote(SENT_B, TEXT, *B_SPAN)
    assert (r.start, r.end) == (B0, B0 + len(SENT_B))


def test_quote_from_a_different_risk_is_rejected():
    r = verify_quote(SENT_B, TEXT, *A_SPAN)
    assert not r.verified and "not found" in r.reason


def test_invented_quote_is_rejected():
    r = verify_quote("The Company expects supply chain disruption to end next year.", TEXT, *A_SPAN)
    assert not r.verified


def test_curly_quotes_dashes_and_whitespace_are_forgiven():
    text = "Intro line one.\nThe Company’s partners – many abroad –\n   face   “serious” delays every year."
    quote = "The Company's partners - many abroad - face \"serious\" delays every year."
    r = verify_quote(quote, text, 0, len(text))
    assert r.verified
    assert text[r.start:r.end].startswith("The Company’s") and text[r.start:r.end].endswith("every year.")


def test_case_is_not_forgiven():
    r = verify_quote(SENT_A.upper(), TEXT, *A_SPAN)
    assert not r.verified


def test_ellipsis_and_paraphrase_are_not_forgiven():
    assert not verify_quote("The Company depends on component ... outsourcing partners.", TEXT, *A_SPAN).verified
    assert not verify_quote("The Company relies on manufacturing done by outside partners.", TEXT, *A_SPAN).verified


def test_short_quotes_are_rejected_even_if_present():
    r = verify_quote("The Company", TEXT, *A_SPAN)
    assert not r.verified and "shorter" in r.reason


def test_min_chars_can_be_lowered():
    assert verify_quote("The Company", TEXT, *A_SPAN, min_chars=5).verified


def test_quote_outside_the_risk_span_fails_even_if_it_is_in_the_filing():
    # SENT_A exists in TEXT, but not inside span B.
    assert not verify_quote(SENT_A, TEXT, *B_SPAN).verified


def test_bad_span_is_reported_not_raised():
    r = verify_quote(SENT_A, TEXT, 10, 10**9)
    assert not r.verified and "outside" in r.reason


def test_quote_at_the_very_end_of_the_span_is_found():
    r = verify_quote(SENT_B, TEXT, *B_SPAN)
    assert r.verified and r.end == B_SPAN[1]


def test_normalise_quote_strips_and_collapses():
    assert normalise_quote("  a’b \n c ") == "a'b c"


import pytest


@pytest.mark.parametrize(
    "fancy, plain",
    [
        ("‘", "'"),
        ("’", "'"),
        ("“", '"'),
        ("”", '"'),
        ("–", "-"),
        ("—", "-"),
        ("‑", "-"),
    ],
)
def test_every_typographic_variant_matches_its_plain_form(fancy, plain):
    text = f"Header line.\nThe rule{fancy}s effect on revenue{fancy}is large and lasting."
    quote = f"The rule{plain}s effect on revenue{plain}is large and lasting."
    assert verify_quote(quote, text, 0, len(text)).verified
    # and the other direction: a plain quote in the filing, a fancy quote from the model
    text2 = f"Header line.\nThe rule{plain}s effect on revenue{plain}is large and lasting."
    quote2 = f"The rule{fancy}s effect on revenue{fancy}is large and lasting."
    assert verify_quote(quote2, text2, 0, len(text2)).verified

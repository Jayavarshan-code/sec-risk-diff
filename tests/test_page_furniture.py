from sec_risk_diff.parse.html_text import html_to_text, strip_page_furniture


def _doc_with_footers(footer: str, pages: range) -> list[str]:
    lines = []
    for page in pages:
        lines += [f"Risk paragraph on page {page} discusses supply constraints.", footer.format(page=page)]
    return lines


def test_removes_a_repeating_footer_whose_page_number_climbs():
    lines = _doc_with_footers("Acme Corp. | 2026 Form 10-K | {page}", range(5, 12))
    kept = strip_page_furniture(lines)
    assert not any("Form 10-K" in line for line in kept)
    assert len(kept) == 7  # every real paragraph survives


def test_removes_bare_page_numbers_when_there_is_a_long_enough_run():
    lines = []
    for page in range(10, 16):
        lines += [f"Paragraph {page} text here.", str(page)]
    kept = strip_page_furniture(lines)
    assert all(not line.isdigit() for line in kept)
    assert len(kept) == 6


def test_a_short_run_of_bare_numbers_is_kept_as_possible_content():
    lines = ["Intro text.", "1", "More text.", "2", "Even more.", "3"]
    assert strip_page_furniture(lines) == lines


def test_footnote_markers_are_not_mistaken_for_page_numbers():
    lines = ["(1)", "First footnote text.", "(2)", "Second footnote text.", "(3)", "Third footnote text.",
             "(4)", "Fourth footnote text.", "(5)", "Fifth footnote text."]
    assert strip_page_furniture(lines) == lines


def test_repeated_table_rows_with_large_or_irregular_numbers_are_kept():
    lines = ["Total net sales $ 100 $ 130", "narrative", "Total net sales $ 400 $ 520", "narrative",
             "Total net sales $ 900 $ 1,300", "narrative"]
    assert strip_page_furniture(lines) == lines


def test_many_repeated_rows_whose_numbers_jump_are_kept_even_with_enough_repeats():
    """Five or more repeats and a climbing trailing number, but the jumps are
    far too big for page numbers, so these are data rows, not footers."""
    lines = []
    for value in (100, 450, 900, 2_400, 7_000, 19_000):
        lines += [f"Total net sales {value}", "narrative text between the tables"]
    assert strip_page_furniture(lines) == lines


def test_a_small_gap_from_pages_without_a_footer_is_tolerated():
    pages = [5, 6, 7, 10, 11, 12]  # pages 8 and 9 had no footer
    lines = []
    for page in pages:
        lines += [f"Body text number one two {page}.", f"Acme Corp. | 2026 Form 10-K | {page}"]
    kept = strip_page_furniture(lines)
    assert not any("Form 10-K" in line for line in kept) and len(kept) == 6


def test_a_counter_that_steps_by_two_is_not_a_page_number():
    """Small, regular steps pass the size limit, but pages go up by one."""
    lines = []
    for value in (5, 7, 9, 11, 13, 15):
        lines += [f"Body text number one two {value}.", f"Acme Corp. | 2026 Form 10-K | {value}"]
    assert strip_page_furniture(lines) == lines


def test_one_large_jump_makes_the_rule_back_off_instead_of_guessing():
    """Median step is 1, so this looks page-like, but a jump of 50 is not a
    few missing footers. The rule deliberately leaves the whole group alone."""
    pages = [5, 6, 7, 8, 9, 60]
    lines = []
    for page in pages:
        lines += [f"Body text number one two {page}.", f"Acme Corp. | 2026 Form 10-K | {page}"]
    assert strip_page_furniture(lines) == lines


def test_a_footer_that_repeats_but_does_not_count_up_is_kept():
    lines = ["Confidential 7", "text", "Confidential 7", "text", "Confidential 7", "text"]
    assert strip_page_furniture(lines) == lines  # equal numbers are not a page counter


def test_sentences_that_merely_contain_a_climbing_number_are_kept():
    """Regression: an early version deleted the whole document because short
    paragraphs like "Risk paragraph 3 about X." matched the footer shape."""
    lines = [f"Risk paragraph {n} about supply constraints." for n in range(3, 12)]
    assert strip_page_furniture(lines) == lines


def test_fewer_than_five_repeats_is_not_enough_evidence():
    lines = _doc_with_footers("Acme Corp. | 2026 Form 10-K | {page}", range(5, 8))  # only 3 footers
    assert strip_page_furniture(lines) == lines


def test_a_footer_with_the_page_number_first_is_also_removed():
    lines = []
    for page in range(20, 27):
        lines += [f"Body text on this page number {page}, discussing risk.", f"{page} | Acme Corp. | 2026 Annual Report"]
    kept = strip_page_furniture(lines)
    assert not any("Annual Report" in line for line in kept)
    assert len(kept) == 7


def test_long_lines_are_never_treated_as_footers():
    long = "word " * 30
    lines = [f"{long}{n}" for n in range(1, 8)]
    assert strip_page_furniture(lines) == lines


def test_html_to_text_drops_footers_and_the_document_title():
    pages = "".join(
        f"<div><span>Risk paragraph {n} about supply constraints.</span></div>"
        f"<div><span>Acme Corp. | 2026 Form 10-K | {n}</span></div>"
        for n in range(3, 9)
    )
    html = f"<html><head><title>acme-20260926</title></head><body>{pages}</body></html>"
    text = html_to_text(html)
    assert "Form 10-K" not in text
    assert "acme-20260926" not in text
    assert text.count("Risk paragraph") == 6

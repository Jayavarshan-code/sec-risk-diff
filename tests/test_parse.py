from sec_risk_diff.parse.html_text import html_to_text
from sec_risk_diff.parse.item1a import MIN_SECTION_CHARS, extract_item_1a

RISK_PARAGRAPH = (
    "The Company's operations depend on suppliers and manufacturing partners, many of which "
    "are located outside the United States, and disruption there could materially affect results. "
)
LONG_RISKS = "".join(f"<p><b>Risk number {i}.</b> {RISK_PARAGRAPH}</p>" for i in range(20))


def _filing(*, risks_html: str = LONG_RISKS, hidden_header: bool = True) -> str:
    header = (
        '<div style="display:none"><ix:header><ix:hidden>'
        "us-gaap:SomeTag 123456 METADATA-SHOULD-NOT-APPEAR</ix:hidden></ix:header></div>"
        if hidden_header
        else ""
    )
    return f"""<html><body>{header}
    <div>TABLE OF CONTENTS</div>
    <table>
      <tr><td>Item 1.</td><td>Business</td><td>1</td></tr>
      <tr><td>Item 1A.</td><td>Risk Factors</td><td>5</td></tr>
      <tr><td>Item 1B.</td><td>Unresolved Staff Comments</td><td>17</td></tr>
      <tr><td>Item 2.</td><td>Properties</td><td>17</td></tr>
    </table>
    <div>Item 1. Business</div>
    <p>Our results are described further, see Item 1A. Risk Factors of this report, and
    the discussion that follows.</p>
    <div>Item 1A. Risk Factors</div>
    {risks_html}
    <div>Item 1B. Unresolved Staff Comments</div>
    <p>None.</p>
    <div>Item 2. Properties</div>
    <p>Headquarters.</p>
    </body></html>"""


def test_html_to_text_drops_hidden_xbrl_header_and_puts_blocks_on_lines():
    text = html_to_text(_filing())
    assert "METADATA-SHOULD-NOT-APPEAR" not in text
    assert "Item 1A. Risk Factors 5" in text.splitlines()  # table cells joined by a space, row on one line


def test_html_to_text_is_deterministic():
    assert html_to_text(_filing()) == html_to_text(_filing())


def test_extracts_the_real_section_not_the_table_of_contents_entry():
    text = html_to_text(_filing())
    result = extract_item_1a(text)
    assert result.status == "found"
    assert result.text.startswith("Item 1A. Risk Factors")
    assert "Risk number 0." in result.text and "Risk number 19." in result.text
    assert "Unresolved Staff Comments" not in result.text
    assert "Item 1A. Risk Factors 5" not in result.text  # the ToC line is not part of the body
    assert text[result.start:result.end] == result.text  # offsets point at the exact text


def test_in_sentence_cross_reference_is_not_treated_as_a_heading():
    text = html_to_text(_filing())
    result = extract_item_1a(text)
    assert "see Item 1A. Risk Factors of this report" not in result.text


def test_newer_filings_end_the_section_at_item_1c_cybersecurity():
    html = _filing().replace(
        "<div>Item 1B. Unresolved Staff Comments</div>",
        "<div>Item 1C. Cybersecurity</div><p>We maintain a program.</p><div>Item 1B. Unresolved Staff Comments</div>",
    )
    result = extract_item_1a(html_to_text(html))
    assert result.status == "found"
    assert "We maintain a program" not in result.text


def test_small_company_that_omits_risk_factors_is_reported_not_hidden():
    html = _filing(risks_html="<p>Not required for smaller reporting companies.</p>")
    result = extract_item_1a(html_to_text(html))
    assert result.status == "not_required"
    assert result.text == ""


def test_short_pointer_section_is_not_found_with_a_reason():
    html = _filing(risks_html="<p>See Exhibit 13 for the information required by this item.</p>")
    result = extract_item_1a(html_to_text(html))
    assert result.status == "not_found"
    assert "incorporated by reference" in result.detail
    assert result.text == ""


def test_document_without_the_heading_is_not_found():
    result = extract_item_1a("This is not a 10-K.\nJust some prose.")
    assert result.status == "not_found"
    assert result.start == -1


def test_minimum_length_guard_is_meaningfully_larger_than_a_toc_line():
    assert MIN_SECTION_CHARS >= 1000

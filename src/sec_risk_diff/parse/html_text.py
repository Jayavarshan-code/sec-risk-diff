"""Stage 2a: filing HTML -> clean, line-per-block text.

The output of `html_to_text` is the canonical text of a filing. Every later
stage cites character offsets into exactly this string, so it must be
deterministic: same bytes in, same text out.
"""

import re
import statistics
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

_BLOCK_TAGS = [
    "p", "div", "tr", "li", "ul", "ol", "table", "section", "article",
    "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre",
]
_CELL_TAGS = ["td", "th"]
_DIGITS = re.compile(r"\d+")
_TRAILING_NUMBER = re.compile(r"(\d+)\s*$")
_LEADING_NUMBER = re.compile(r"\s*(\d+)\b")


def strip_page_furniture(lines: list[str]) -> list[str]:
    """Remove running page footers/headers such as "Apple Inc. | 2026 Form 10-K | 7".

    They are not content, and they hurt twice: they pollute every chunk, and
    because the page number changes between years they would look like a
    modified risk when two years are compared.

    A line is page furniture when all of these hold:
      - it is short (a footer, not a paragraph);
      - its page number sits at the very end (or very start) of the line,
        which a sentence that merely contains a number does not;
      - it repeats at least five times with only that number changing;
      - that number behaves like a page counter: strictly increasing, in
        steps of one (a few pages may lack a footer, so up to five).
    The last two conditions are what protect real content: repeated table
    rows ("Total net sales" in several tables) have numbers that jump, and
    footnote markers like "(1)", "(2)" do not end in a bare number.

    Known residual risk: five or more short lines that are identical except
    for a number that climbs by one and sits at the line's edge (for example
    "Step 1" ... "Step 5" as separate lines) would be removed.
    """
    groups: dict[str, list[tuple[int, int]]] = {}
    for index, line in enumerate(lines):
        if len(line) > 100:
            continue
        edge = _TRAILING_NUMBER.search(line) or _LEADING_NUMBER.match(line)
        if edge:
            groups.setdefault(_DIGITS.sub("#", line.lower()), []).append((index, int(edge.group(1))))

    drop: set[int] = set()
    for shape, occurrences in groups.items():
        if len(occurrences) < 5:
            continue
        values = [value for _, value in occurrences]
        steps = [b - a for a, b in zip(values, values[1:])]
        if min(steps) < 1 or max(steps) > 5 or statistics.median(steps) != 1:
            continue
        is_text_footer = sum(ch.isalpha() for ch in shape) >= 4
        is_bare_page_number = shape.strip() == "#"
        if is_text_footer or is_bare_page_number:
            drop.update(index for index, _ in occurrences)
    return [line for index, line in enumerate(lines) if index not in drop]


def html_to_text(html: bytes | str) -> str:
    with warnings.catch_warnings():
        # Inline-XBRL filings are XHTML. The lenient HTML parser reads them
        # correctly (checked on real filings: the hidden XBRL header is
        # removed below), so the "XML parsed as HTML" notice is only noise.
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "title"]):
        tag.decompose()
    # Inline XBRL filings carry a hidden <ix:header> full of machine-readable
    # metadata. It is not part of the document a reader sees.
    for tag in soup.find_all("ix:header"):
        tag.decompose()

    for br in soup.find_all("br"):
        br.replace_with("\n")
    # Block elements end a line; table cells are separated by a space so a
    # row like "Item 1A." | "Risk Factors" reads "Item 1A. Risk Factors".
    for tag in soup.find_all(_CELL_TAGS):
        tag.append(" ")
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.append("\n")

    text = soup.get_text()
    text = text.replace("\xa0", " ").replace("​", "")
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(strip_page_furniture([line for line in lines if line]))

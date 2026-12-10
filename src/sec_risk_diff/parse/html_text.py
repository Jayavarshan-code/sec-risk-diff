"""Stage 2a: filing HTML -> clean, line-per-block text, with style kept.

`html_to_lines` is the single traversal. Each output `Line` carries its
text, its character offset in the canonical text, and how much of it is
bold and italic. That style is what separates a risk heading from the
paragraph under it (in real filings the heading is bold or bold italic and
the body is plain), and plain text throws it away.

`html_to_text` is `"\\n".join` of the line texts. It is the canonical text
of a filing: every later stage cites character offsets into exactly this
string, so it must be deterministic and must not depend on style handling.
"""

import re
import statistics
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, CData, NavigableString, Tag, XMLParsedAsHTMLWarning

_BLOCK_TAGS = [
    "p", "div", "tr", "li", "ul", "ol", "table", "section", "article",
    "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre",
]
_CELL_TAGS = ["td", "th"]
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_DIGITS = re.compile(r"\d+")
_TRAILING_NUMBER = re.compile(r"(\d+)\s*$")
_LEADING_NUMBER = re.compile(r"\s*(\d+)\b")

# Style travels through the DOM-to-text step as private-use characters that
# wrap each text node: <flags marker><text><end marker>. They never appear in
# real filings and are stripped before the text is returned.
_RUN_BASE = 0xE010  # _RUN_BASE + (1 if bold) + (2 if italic)
_RUN_END = ""
_CSS_RULE = re.compile(r"\.([A-Za-z0-9_-]+)\s*\{([^}]*)\}")
_FONT_WEIGHT = re.compile(r"font-weight\s*:\s*([^;]+)", re.IGNORECASE)
_FONT_STYLE = re.compile(r"font-style\s*:\s*([^;]+)", re.IGNORECASE)


@dataclass(frozen=True)
class Line:
    text: str
    start: int  # offset of this line in the canonical text
    bold: float  # share of the line's visible characters that are bold
    italic: float
    # A paragraph that opens with a styled sentence and continues in plain text
    # ("<b>We face risks...</b> The Company depends...") is a heading plus its
    # first body sentence on one line. These describe that styled opening run.
    lead_len: int = 0  # characters in the opening run that shares one non-plain style (0 if none)
    lead_flags: int = 0  # 1 = bold, 2 = italic, 3 = both

    @property
    def end(self) -> int:
        return self.start + len(self.text)


def _furniture_indices(lines: list[str]) -> set[int]:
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
    return drop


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
    drop = _furniture_indices(lines)
    return [line for index, line in enumerate(lines) if index not in drop]


def _css_classes(soup: BeautifulSoup) -> dict[str, str]:
    """Simple `.class { ... }` rules from <style> blocks. Selectors that are
    not a single class (descendant, id, tag, grouped) are ignored."""
    rules: dict[str, str] = {}
    for style in soup.find_all("style"):
        for name, body in _CSS_RULE.findall(style.get_text()):
            rules[name] = rules.get(name, "") + ";" + body
    return rules


def _declared_bold(css: str) -> bool | None:
    match = _FONT_WEIGHT.search(css)
    if not match:
        return None
    value = match.group(1).strip().lower()
    if value in ("bold", "bolder"):
        return True
    if value in ("normal", "lighter"):
        return False
    return int(value) >= 600 if value.isdigit() else None


def _declared_italic(css: str) -> bool | None:
    match = _FONT_STYLE.search(css)
    if not match:
        return None
    value = match.group(1).strip().lower()
    if value in ("italic", "oblique"):
        return True
    return False if value == "normal" else None


def _node_style(node: NavigableString, classes: dict[str, str]) -> int:
    """Flags for a text node: 1 = bold, 2 = italic. The nearest ancestor that
    states a value wins; inline style beats a CSS class beats the tag's own
    default (<b>, <i>, <h1>...)."""
    bold: bool | None = None
    italic: bool | None = None
    for element in node.parents:
        if not isinstance(element, Tag):
            continue
        tag_bold = True if element.name in ("b", "strong") or element.name in _HEADING_TAGS else None
        tag_italic = True if element.name in ("i", "em") else None
        class_css = "".join(classes.get(name, "") for name in (element.get("class") or []))
        inline_css = element.get("style") or ""
        element_bold = next((v for v in (_declared_bold(inline_css), _declared_bold(class_css), tag_bold) if v is not None), None)
        element_italic = next((v for v in (_declared_italic(inline_css), _declared_italic(class_css), tag_italic) if v is not None), None)
        if bold is None:
            bold = element_bold
        if italic is None:
            italic = element_italic
        if bold is not None and italic is not None:
            break
    return (1 if bold else 0) + (2 if italic else 0)


def html_to_lines(html: bytes | str) -> list[Line]:
    with warnings.catch_warnings():
        # Inline-XBRL filings are XHTML. The lenient HTML parser reads them
        # correctly (checked on real filings: the hidden XBRL header is
        # removed below), so the "XML parsed as HTML" notice is only noise.
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")

    classes = _css_classes(soup)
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

    for node in [n for n in soup.find_all(string=True) if type(n) in (NavigableString, CData)]:
        if node.strip():
            node.replace_with(chr(_RUN_BASE + _node_style(node, classes)) + str(node) + _RUN_END)

    parsed: list[tuple[str, float, float, int, int]] = []
    for raw in soup.get_text().replace("\xa0", " ").replace("​", "").splitlines():
        flags = 0
        pairs: list[tuple[str, int]] = []
        for char in raw:
            if _RUN_BASE <= ord(char) <= _RUN_BASE + 3:
                flags = ord(char) - _RUN_BASE
            elif char == _RUN_END:
                flags = 0
            else:
                pairs.append((char, flags))

        # Collapse runs of spaces/tabs and strip, carrying each character's style.
        collapsed: list[tuple[str, int]] = []
        for char, style in pairs:
            if char in " \t":
                if collapsed and collapsed[-1][0] == " ":
                    continue
                collapsed.append((" ", style))
            else:
                collapsed.append((char, style))
        while collapsed and collapsed[-1][0].isspace():
            collapsed.pop()
        first = 0
        while first < len(collapsed) and collapsed[first][0].isspace():
            first += 1
        collapsed = collapsed[first:]
        if not collapsed:
            continue

        text = "".join(char for char, _ in collapsed)
        visible = [style for char, style in collapsed if not char.isspace()]
        bold = sum(style & 1 for style in visible) / len(visible)
        italic = sum((style >> 1) & 1 for style in visible) / len(visible)

        lead_flags = collapsed[0][1] & 3
        lead_len = 0
        if lead_flags:
            end = 0
            while end < len(collapsed) and (collapsed[end][0].isspace() or collapsed[end][1] & 3 == lead_flags):
                end += 1
            lead_len = len("".join(char for char, _ in collapsed[:end]).rstrip())
        parsed.append((text, bold, italic, lead_len, lead_flags))

    drop = _furniture_indices([item[0] for item in parsed])
    lines: list[Line] = []
    position = 0
    for index, (text, bold, italic, lead_len, lead_flags) in enumerate(parsed):
        if index in drop:
            continue
        lines.append(Line(text, position, bold, italic, lead_len, lead_flags))
        position += len(text) + 1
    return lines


def html_to_text(html: bytes | str) -> str:
    return "\n".join(line.text for line in html_to_lines(html))

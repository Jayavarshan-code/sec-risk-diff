"""Stage 2b: find "Item 1A. Risk Factors" in a filing's clean text.

Why this is not a one-line regex: every 10-K mentions Item 1A at least
twice, once in the table of contents (a few lines before "Item 1B") and
once as the real section. Mid-sentence cross-references ("see Item 1A")
add more. So we collect every heading-shaped start, pair each with the next
section boundary, and keep the longest span: the table-of-contents entry is
always the shortest.

Failure is reported, never hidden. Small companies may legally omit the
section, and some filings only point to an exhibit; both come back as a
status the caller must handle, not as an empty string.
"""

import re
from dataclasses import dataclass
from typing import Literal

_SEP = r"[\.\:\-–—\s]*"

# A heading starts a line ("^") so prose like "see Item 1A. Risk Factors"
# in the middle of a paragraph does not match.
_START = re.compile(rf"^\s*item\s*1a{_SEP}risk\s+factors", re.IGNORECASE | re.MULTILINE)
# What can follow Item 1A: 1B Unresolved Staff Comments, 1C Cybersecurity
# (filings for fiscal years ending on/after Dec 2023), or 2 Properties.
_END = re.compile(
    rf"^\s*item\s*(?:1b{_SEP}unresolved|1c{_SEP}cybersecurity|2{_SEP}properties)",
    re.IGNORECASE | re.MULTILINE,
)
_NOT_REQUIRED = re.compile(r"not\s+required|smaller\s+reporting\s+compan", re.IGNORECASE)

# A real risk-factors section is many thousands of characters. Anything under
# this is a table-of-contents line, a "not required" note, or a pointer.
MIN_SECTION_CHARS = 1500

# Some filers (Intel, Morgan Stanley, Citigroup, McDonald's, Honeywell) use a cross-reference index: "Item 1A"
# appears only in a table of contents that points at pages, and the section itself is headed just "Risk Factors".
# It ends at the next major section title. The fallback below is only tried when the standard search fails.
_XREF_START = re.compile(r"^\s*(?:item\s*1a[\s.:\-–—]*)?risk\s+factors?\b[^\n]{0,70}$", re.IGNORECASE | re.MULTILINE)
_XREF_END = re.compile(
    r"^\s*(?:item\s*\d+[abc]?[\s.:\-–—]*)?(?:unresolved\s+staff\s+comments|properties|legal\s+proceedings|cybersecurity"
    r"|mine\s+safety\s+disclosures|quantitative\s+and\s+qualitative\s+disclosures?\s+about\s+market\s+risk"
    r"|management.s\s+discussion\s+and\s+analysis|controls\s+and\s+procedures|other\s+information"
    r"|financial\s+statements\s+and\s+supplementary\s+data|selected\s+financial\s+data)\b[^\n]{0,60}$",
    re.IGNORECASE | re.MULTILINE,
)
# General Electric heads its sections in capitals and runs the heading into the first sentence:
# "RISK FACTORS. The following discussion ..." ... "LEGAL PROCEEDINGS. Refer to ...". Case matters here:
# the capitals are what tell the heading from the words "risk factors" in ordinary sentences.
_RUNIN_START = re.compile(r"^RISK FACTORS\.[ \t]+\S", re.MULTILINE)
_RUNIN_END = re.compile(
    r"^(?:UNRESOLVED STAFF COMMENTS|PROPERTIES|LEGAL PROCEEDINGS|CYBERSECURITY|MINE SAFETY DISCLOSURES|OTHER INFORMATION"
    r"|MANAGEMENT.S DISCUSSION AND ANALYSIS|CONTROLS AND PROCEDURES)\.[ \t]+\S",
    re.MULTILINE,
)
MAX_XREF_CHARS = 400_000  # a "Risk Factors" line near the front of a document must not swallow the whole filing
_POINTER = re.compile(r"incorporated|by\s+reference|can\s+be\s+found|see\s+|refer", re.IGNORECASE)

Status = Literal["found", "not_required", "not_found"]


@dataclass(frozen=True)
class Item1A:
    status: Status
    text: str  # empty unless status == "found"
    start: int  # offsets into the clean filing text (-1 if not located)
    end: int
    detail: str


def _cross_reference_span(text: str) -> tuple[int, int] | None:
    """Longest span from a standalone "Risk Factors" line to the next major section title.
    Running page headers repeat the words inside the section, so the longest span starts at the real heading."""
    ends = [m.start() for m in _XREF_END.finditer(text)]
    best: tuple[int, int] | None = None
    for start in _XREF_START.finditer(text):
        end = next((e for e in ends if e > start.end()), None)
        if end is None or not MIN_SECTION_CHARS <= end - start.start() <= MAX_XREF_CHARS:
            continue
        if best is None or end - start.start() > best[1] - best[0]:
            best = (start.start(), end)
    return best


def _run_in_span(text: str) -> tuple[int, int] | None:
    """A capitalised "RISK FACTORS." run-in heading to the next capitalised run-in section title."""
    best: tuple[int, int] | None = None
    for start in _RUNIN_START.finditer(text):
        end = _RUNIN_END.search(text, start.end())
        if end is None or not MIN_SECTION_CHARS <= end.start() - start.start() <= MAX_XREF_CHARS:
            continue
        if best is None or end.start() - start.start() > best[1] - best[0]:
            best = (start.start(), end.start())
    return best


def extract_item_1a(text: str) -> Item1A:
    primary = _extract_standard(text)
    if primary.status == "found":
        return primary
    span = _cross_reference_span(text)
    if span is not None and primary.status == "not_found":
        start, end = span
        return Item1A("found", text[start:end], start, end,
                      f"cross-reference layout: located by its 'Risk Factors' heading, {end - start} chars")
    span = _run_in_span(text)
    if span is not None and primary.status == "not_found":
        start, end = span
        return Item1A("found", text[start:end], start, end,
                      f"run-in layout: located by its capitalised 'RISK FACTORS.' heading, {end - start} chars")
    return primary


def _extract_standard(text: str) -> Item1A:
    candidates: list[tuple[int, int]] = []
    for start in _START.finditer(text):
        end = _END.search(text, start.end())
        if end is not None:
            candidates.append((start.start(), end.start()))

    if not candidates:
        starts = len(_START.findall(text))
        reason = (
            "found an Item 1A heading but no following Item 1B/1C/2 heading"
            if starts
            else "no 'Item 1A. Risk Factors' heading found"
        )
        return Item1A("not_found", "", -1, -1, reason)

    start, end = max(candidates, key=lambda span: span[1] - span[0])
    body = text[start:end]

    if len(body) < MIN_SECTION_CHARS:
        if _NOT_REQUIRED.search(body):
            return Item1A("not_required", "", start, end, "filing states risk factors are not required")
        pointer = _POINTER.search(body)
        return Item1A(
            "not_found", "", start, end,
            f"longest Item 1A span is only {len(body)} chars"
            + ("; it points to another document (an exhibit or the annual report) and is incorporated by reference, so its text is not in this filing"
               if pointer else "; the section may be incorporated by reference from an exhibit or formatted unusually"),
        )
    return Item1A("found", body, start, end, f"{len(body)} chars")

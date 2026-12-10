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

Status = Literal["found", "not_required", "not_found"]


@dataclass(frozen=True)
class Item1A:
    status: Status
    text: str  # empty unless status == "found"
    start: int  # offsets into the clean filing text (-1 if not located)
    end: int
    detail: str


def extract_item_1a(text: str) -> Item1A:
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
        return Item1A(
            "not_found", "", start, end,
            f"longest Item 1A span is only {len(body)} chars; the section may be "
            "incorporated by reference from an exhibit or formatted unusually",
        )
    return Item1A("found", body, start, end, f"{len(body)} chars")

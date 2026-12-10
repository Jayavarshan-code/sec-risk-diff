"""Check that a quoted passage really appears in a filing, and say where.

This is the guard against invented evidence. An LLM may *claim* that a risk
says something; the claim only counts if the quoted words are found, in the
risk it was attributed to, in the canonical filing text. The answer is an
exact character span into that text, so a reader can open the filing at the
offset and see the quote.

"Verbatim" here means the same words in the same order and case. Three
differences that carry no meaning are ignored, because the same sentence can
differ in them between the HTML and an LLM's reply: runs of whitespace,
curly versus straight quotes, and dash styles. Nothing else is forgiven: no
case folding, no ellipses, no paraphrase.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MIN_QUOTE_CHARS = 25

_MAP = {
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "-",
    "‑": "-",
}
_SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class QuoteCheck:
    verified: bool
    start: int | None  # span in the text that was searched (canonical filing text)
    end: int | None
    reason: str  # "ok" or why it failed


def _normalise_with_map(text: str) -> tuple[str, list[int]]:
    """Normalise `text`; for each normalised character also return the index
    in `text` it came from (a whitespace run maps to its first character)."""
    chars: list[str] = []
    origin: list[int] = []
    in_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if not in_space:
                chars.append(" ")
                origin.append(i)
            in_space = True
            continue
        in_space = False
        chars.append(_MAP.get(ch, ch))
        origin.append(i)
    return "".join(chars), origin


def normalise_quote(quote: str) -> str:
    return _SPACE.sub(" ", "".join(_MAP.get(c, c) for c in quote)).strip()


def verify_quote(quote: str, text: str, start: int, end: int, *, min_chars: int = MIN_QUOTE_CHARS) -> QuoteCheck:
    """Is `quote` found verbatim inside ``text[start:end]``?

    `text` is the canonical filing text and [start, end) the risk the quote is
    attributed to, so a real sentence taken from a different risk fails. On
    success the returned span indexes `text`, not the slice.
    """
    if not 0 <= start <= end <= len(text):
        return QuoteCheck(False, None, None, "risk span is outside the filing text")
    needle = normalise_quote(quote)
    if len(needle) < min_chars:
        return QuoteCheck(False, None, None, f"quote is shorter than {min_chars} characters")
    haystack, origin = _normalise_with_map(text[start:end])
    pos = haystack.find(needle)
    if pos < 0:
        return QuoteCheck(False, None, None, "quote not found in the risk text")
    first = start + origin[pos]
    last = start + origin[pos + len(needle) - 1] + 1
    return QuoteCheck(True, first, last, "ok")

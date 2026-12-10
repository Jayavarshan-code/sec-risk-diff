"""Stage 2c: data-quality gate between parsing and everything downstream.

The reason this exists: parsers fail quietly. A bad parse does not raise, it
produces plausible-looking but wrong text, and every later stage (embedding,
alignment, the LLM) then works faithfully on garbage. So each parsed filing
is checked, and anything with an `error` flag is kept out of the index.

The thresholds are heuristics chosen before seeing real data. They live in
`QualityThresholds` so they can be tuned against real filings, not edited
in code.
"""

from dataclasses import dataclass
from typing import Literal

from sec_risk_diff.parse.item1a import Item1A

Severity = Literal["info", "warn", "error"]

# Typical text-encoding damage: the Unicode replacement character, and the
# UTF-8-read-as-Latin-1 sequences that show up as "â€" and "Ã".
_MOJIBAKE = ("�", "â€", "Ã")


@dataclass(frozen=True)
class QualityFlag:
    code: str
    severity: Severity
    detail: str


@dataclass(frozen=True)
class QualityThresholds:
    min_full_chars: int = 30_000  # a full 10-K is far longer; shorter means a partial or wrong document
    min_item1a_chars: int = 5_000  # real risk sections run to tens of thousands of characters
    max_item1a_share: float = 0.6  # Item 1A is a part of a 10-K; most of the document means the end boundary was missed
    max_bad_char_ratio: float = 0.001


def check_filing(text: str, item1a: Item1A, thresholds: QualityThresholds = QualityThresholds()) -> list[QualityFlag]:
    flags: list[QualityFlag] = []

    bad = sum(text.count(marker) for marker in _MOJIBAKE)
    if text and bad / len(text) > thresholds.max_bad_char_ratio:
        flags.append(QualityFlag("ENCODING_SUSPECT", "error", f"{bad} suspect characters in {len(text)} (mis-decoded text?)"))

    if len(text) < thresholds.min_full_chars:
        flags.append(QualityFlag("FULL_TEXT_SHORT", "warn", f"{len(text)} chars, expected at least {thresholds.min_full_chars}"))

    if item1a.status == "not_found":
        flags.append(QualityFlag("ITEM_1A_NOT_FOUND", "error", item1a.detail))
    elif item1a.status == "not_required":
        flags.append(QualityFlag("ITEM_1A_NOT_REQUIRED", "info", item1a.detail))
    else:
        size = len(item1a.text)
        if size < thresholds.min_item1a_chars:
            flags.append(QualityFlag("ITEM_1A_SHORT", "warn", f"{size} chars, expected at least {thresholds.min_item1a_chars}"))
        if text and size / len(text) > thresholds.max_item1a_share:
            flags.append(QualityFlag("ITEM_1A_LARGE_SHARE", "warn", f"{size / len(text):.0%} of the document"))
    return flags


def has_errors(flags: list[QualityFlag]) -> bool:
    return any(f.severity == "error" for f in flags)

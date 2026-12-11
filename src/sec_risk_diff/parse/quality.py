"""Stage 2c: data-quality gate between parsing and everything downstream.

The reason this exists: parsers fail quietly. A bad parse does not raise, it
produces plausible-looking but wrong text, and every later stage (embedding,
alignment, the LLM) then works faithfully on garbage. So each parsed filing
is checked, and anything with an `error` flag is kept out of the index.

The thresholds are heuristics chosen before seeing real data. They live in
`QualityThresholds` so they can be tuned against real filings, not edited
in code.
"""

import statistics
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
    min_risks: int = 5  # a real risk section lists well over a handful
    min_median_heading_chars: int = 45  # real risk headings are statements; topic labels ("Policy and market.") are shorter
    max_risk_chars: int = 20_000  # one "risk" this large usually means headings were missed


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
        if item1a.detail.startswith("cross-reference layout"):
            flags.append(QualityFlag("ITEM_1A_CROSS_REFERENCE", "info", item1a.detail))
        if size < thresholds.min_item1a_chars:
            flags.append(QualityFlag("ITEM_1A_SHORT", "warn", f"{size} chars, expected at least {thresholds.min_item1a_chars}"))
        if text and size / len(text) > thresholds.max_item1a_share:
            flags.append(QualityFlag("ITEM_1A_LARGE_SHARE", "warn", f"{size / len(text):.0%} of the document"))
    return flags


def check_segmentation(segmentation, thresholds: QualityThresholds = QualityThresholds()) -> list[QualityFlag]:
    """Flags on how well Item 1A split into risks. All warnings: an unsplit
    section is still trustworthy text (it can still be searched), it just
    cannot be compared risk by risk, so the alignment stage checks for
    `risks.json` itself and refuses a filing that has none."""
    flags: list[QualityFlag] = []
    risks = segmentation.risks
    if not risks:
        flags.append(QualityFlag("RISKS_NONE", "warn", "no risk headings detected; headings may not be bold/italic in this filing"))
        return flags
    if segmentation.mode == "structural":
        flags.append(QualityFlag("SEGMENTED_STRUCTURALLY", "info", "fewer than 3 heading sentences; risk roles inferred from layout only"))
    if len(risks) < thresholds.min_risks:
        flags.append(QualityFlag("RISKS_FEW", "warn", f"only {len(risks)} risks found, expected at least {thresholds.min_risks}"))
    if len(segmentation.heading_styles) > 1:
        flags.append(QualityFlag("RISK_STYLES_MIXED", "warn", f"headings use several styles: {segmentation.heading_styles}"))
    empty = sum(1 for r in risks if not r.body)
    if empty:
        flags.append(QualityFlag("RISK_EMPTY_BODY", "warn", f"{empty} risk(s) have a heading but no body text"))
    if len(risks) >= 3 and statistics.median(len(r.heading) for r in risks) < thresholds.min_median_heading_chars:
        flags.append(QualityFlag(
            "RISK_HEADINGS_SHORT", "warn",
            "headings look like short topic labels, not risk statements; this filing's format may not suit the "
            "segmenter, so risks may be merged or missed",
        ))
    biggest = max(len(r.body) for r in risks)
    if biggest > thresholds.max_risk_chars:
        flags.append(QualityFlag("RISK_VERY_LARGE", "warn", f"largest risk is {biggest} chars; a heading may have been missed"))
    if segmentation.suspect_categories:
        flags.append(QualityFlag("CATEGORY_LOOKS_LIKE_RISK", "warn", f"{segmentation.suspect_categories} category heading(s) styled like risk headings"))
    return flags


def has_errors(flags: list[QualityFlag]) -> bool:
    return any(f.severity == "error" for f in flags)

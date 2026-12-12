"""Stage 9: split Item 1A into individual risks, using the HTML's styling.

What real filings look like, and why one rule is not enough. Checked on the
actual 10-Ks of five companies:

  - Apple, Coca-Cola, Tesla: a risk is a bold-italic heading sentence, and
    risks sit under bold category labels.
  - Microsoft: the risks are bold heading sentences, and the bold-italic
    lines under them are *sub-sections of one risk*. Many risks also begin
    with a bold lead-in sentence inside an ordinary paragraph.
  - JPMorgan: one style (bold) covers both risks and short category labels,
    and a running header ("Part I") repeats on every page.

So the same style plays different roles in different filings. What does
stay constant is the *form*: a risk heading is a full sentence ("...could
adversely affect our results."), while a category or sub-section label is a
short phrase with no closing punctuation. The segmenter therefore works in
two modes:

  sentence mode  (the normal case)
    1. The risk level is the style whose headings are most often full
       sentences.
    2. A heading sentence in that style starts a risk.
    3. A short styled label directly before a risk heading is a category.
       A label before body text is a sub-heading and stays in the body.
    4. A bold lead-in sentence at the start of a paragraph is a risk heading.
    5. A label that repeats three or more times is a running header: dropped.

  structural mode  (fallback when a filing has fewer than three heading
  sentences): a heading followed by body text is a risk, a heading followed
  by another heading is a category.

Both report, rather than hide, anything unusual, and a section with no
detectable headings yields no risks.
"""

import re
from collections import Counter
from dataclasses import dataclass, field

from sec_risk_diff.parse.html_text import Line
from sec_risk_diff.parse.item1a import Item1A

HEADING_RATIO = 0.9  # share of a line's characters that must be styled to call it a heading
MAX_HEADING_CHARS = 600  # a fully bold paragraph is emphasis, not a heading
MAX_LABEL_CHARS = 150  # categories and sub-headings are short phrases
MIN_INLINE_HEADING_CHARS = 30  # a bold lead-in this long (and a sentence) is a heading, not a run-in label
# When most of a filing's risk headings are bold lead-ins inside paragraphs (ExxonMobil), short ones
# such as "Cybersecurity." or "Competition." are risks too, so the floor drops for that filing only.
SHORT_INLINE_HEADING_CHARS = 10
# Relaxed lead-in headings, tried only when the normal rules find few risks: Chevron's bold lead-in has no
# closing punctuation ("...changing commodity prices Chevron is primarily..."), IBM's ends with a colon.
RELAXED_MIN_CHARS = 40
FEW_RISKS = 8
INLINE_MAJORITY = 2 / 3
MIN_WRAPPED_FRAGMENT_CHARS = 80  # sentence mode merges a heading's two lines only if the first is this long
MIN_SENTENCE_HEADINGS = 3  # fewer than this and sentence mode has too little evidence
RUNNING_HEADER_REPEATS = 3  # an identical label this many times is page furniture
_TITLE = re.compile(r"^\s*item\s*1a\b", re.IGNORECASE)
_SECTION_TITLES = {"risk factors", "item 1a. risk factors", "item 1a risk factors", "item 1a. risk factors."}
_SENTENCE_END = (".", "!", "?")
_CLOSERS = " \"'”’)]"
_STRUCTURAL_WRAP_END = (".", "!", "?", ":", ";")


@dataclass(frozen=True)
class Risk:
    index: int
    category: str | None
    heading: str
    body: str
    start: int  # offsets into the canonical filing text: heading start ...
    end: int  # ... to the end of the last body line
    signature: str  # how the heading was styled: "bold", "italic" or "bold+italic"


@dataclass(frozen=True)
class Segmentation:
    preamble: str  # text between the section title and the first heading
    risks: list[Risk]
    categories: list[str]
    notes: list[str] = field(default_factory=list)
    suspect_categories: int = 0  # structural mode: "categories" styled like risk headings (a risk may lack its body)
    mode: str = "sentence"  # "sentence" or "structural"

    @property
    def heading_styles(self) -> dict[str, int]:
        return dict(Counter(risk.signature for risk in self.risks))


def _is_sentence(text: str) -> bool:
    return text.rstrip(_CLOSERS).endswith(_SENTENCE_END)


def _signature(bold: bool, italic: bool) -> str:
    return "+".join(name for name, on in (("bold", bold), ("italic", italic)) if on)


def _line_signature(line: Line) -> str:
    return _signature(line.bold >= HEADING_RATIO, line.italic >= HEADING_RATIO)


# -- sentence mode ------------------------------------------------------------------


@dataclass
class _Unit:
    kind: str  # "styled" or "body"
    text: str
    start: int
    end: int
    signature: str = ""
    inline: bool = False  # a heading carved from the opening of a body paragraph
    relaxed: bool = False  # accepted as a heading although it does not end like a sentence
    role: str = "body"  # risk | category | label | dropped | body


def _is_caps_label(text: str) -> bool:
    """ALL-CAPS short phrase with no closing punctuation ("OPERATIONAL RISKS",
    "PART I"). Some filers mark categories this way with no bold at all."""
    letters = sum(char.isalpha() for char in text)
    return letters >= 4 and text.isupper() and len(text) <= MAX_LABEL_CHARS and not _is_sentence(text)


_FOOTER_LABEL = re.compile(r"^(?:(?:19|20)\d\d\s+)?form\s+10-k(?:\s+\d+)?$", re.IGNORECASE)  # "2025 FORM 10-K 29"
_CAPS_SECTION = re.compile(r"^(?:[A-Z][A-Z ,&'/-]*\s)?(?:RISKS|RISK FACTORS)\.?$")


def _is_caps_section_label(text: str) -> bool:
    """A capitalised group title such as "STRATEGIC RISKS." or "RISK FACTORS." (General Electric). It ends
    like a sentence, but it names a group of risks, so it is a category and never a risk itself."""
    text = text.strip()
    return len(text) <= MAX_LABEL_CHARS and bool(_CAPS_SECTION.match(text))


def _heading_like(unit: _Unit) -> bool:
    return unit.relaxed or _is_sentence(unit.text)


def _units(section: list[Line], min_inline: int = MIN_INLINE_HEADING_CHARS, relaxed: bool = False) -> list[_Unit]:
    units: list[_Unit] = []
    for line in section:
        signature = _line_signature(line)
        if not signature and _is_caps_label(line.text):
            units.append(_Unit("styled", line.text, line.start, line.end, "caps"))
            continue
        if signature and len(line.text) <= MAX_HEADING_CHARS:
            previous = units[-1] if units else None
            # A short label directly above a same-style risk heading ("Credit" /
            # "JPMorganChase could...") looks just like a heading wrapped over
            # two lines. Real wrapped fragments are long; labels are short.
            wraps = (
                previous is not None and previous.kind == "styled" and not previous.inline
                and previous.signature == signature and not previous.text.endswith(_STRUCTURAL_WRAP_END)
                and len(previous.text) >= MIN_WRAPPED_FRAGMENT_CHARS
            )
            if wraps:
                previous.text += " " + line.text  # a heading that wrapped over two lines
                previous.end = line.end
            else:
                units.append(_Unit("styled", line.text, line.start, line.end, signature))
            continue

        prefix = line.text[: line.lead_len]
        tail = line.text[line.lead_len:]
        # Some filers style the sentence but leave its closing period plain
        # ("<b>...may be harmed</b>. Our reputation..."): the period still
        # belongs to the heading.
        if tail[:1] in _SENTENCE_END and not _is_sentence(prefix):
            prefix, tail = prefix + tail[0], tail[1:]
        remainder = tail.lstrip()
        sentence = _is_sentence(prefix)
        loose = relaxed and not sentence and len(prefix) >= RELAXED_MIN_CHARS and (
            prefix.rstrip().endswith(":") or remainder[:1].isupper())
        if (
            line.lead_flags and min_inline <= len(prefix) <= MAX_HEADING_CHARS
            and len(remainder) >= 20 and (sentence or loose)
        ):
            units.append(_Unit("styled", prefix, line.start, line.start + len(prefix),
                               _signature(bool(line.lead_flags & 1), bool(line.lead_flags & 2)), inline=True, relaxed=not sentence))
            units.append(_Unit("body", remainder, line.end - len(remainder), line.end))
        else:
            units.append(_Unit("body", line.text, line.start, line.end))
    return units


def _risk_signature(units: list[_Unit]) -> str | None:
    counts = Counter(u.signature for u in units if u.kind == "styled" and u.signature != "caps" and _heading_like(u))
    if not counts:
        return None
    signature, count = counts.most_common(1)[0]
    return signature if count >= MIN_SENTENCE_HEADINGS else None


def _segment_by_sentences(units: list[_Unit], risk_signature: str, promote_leading_labels: bool = False) -> Segmentation:
    for unit in units:
        if unit.kind != "styled":
            continue
        if _is_caps_section_label(unit.text):
            unit.role = "label"
        elif unit.signature == risk_signature and _heading_like(unit):
            unit.role = "risk"
        elif len(unit.text) <= MAX_LABEL_CHARS and not _heading_like(unit):
            unit.role = "label"
        # Anything else that is styled stays "body": a long line is emphasis,
        # and a full sentence in some other style is a remark, not a label.

    label_counts = Counter(u.text.strip().lower() for u in units if u.role == "label")
    running = 0
    for unit in units:
        if unit.role != "label":
            continue
        normalised = unit.text.strip().lower()
        if normalised in _SECTION_TITLES or _FOOTER_LABEL.match(normalised):  # the section title repeated, or a page footer
            unit.role = "dropped"
        elif label_counts[normalised] >= RUNNING_HEADER_REPEATS:
            unit.role = "dropped"
            running += 1

    for position, unit in enumerate(units):
        if unit.role != "label":
            continue
        following = position + 1
        caps_group = _is_caps_section_label(unit.text)
        if caps_group and following < len(units) and units[following].kind == "body":
            # "STRATEGIC RISKS. <introduction>": the introduction is generic text under the group title.
            # It is not part of the previous risk, so it is set aside rather than appended to it.
            units[following].role = "dropped"
            following += 1
        while following < len(units) and units[following].role in ("label", "dropped"):
            following += 1
        if following < len(units) and units[following].role == "risk":
            unit.role = "category"
        elif caps_group:
            unit.role = "dropped"  # a group title with no risk under it, e.g. the section's own "RISK FACTORS."
        elif promote_leading_labels and not any(u.role == "risk" for u in units[:position]):
            # "Supply and Demand" opening the section with its own paragraph, before any risk, is a risk
            # with that title; left as a label its text would fall into the preamble and be lost. After
            # the first risk a label is a sub-heading of the open risk (Microsoft's "Competition in the
            # technology sector"), so it stays part of that risk.
            unit.role = "risk"

    notes: list[str] = []
    preamble: list[str] = []
    risks: list[Risk] = []
    categories: list[str] = []
    category: str | None = None
    current: dict | None = None

    def close() -> None:
        nonlocal current
        if current is None:
            return
        body = "\n".join(current["body"])
        if not body:
            notes.append(f"risk {len(risks)} has a heading but no body text: {current['heading'][:60]!r}")
        risks.append(Risk(len(risks), current["category"], current["heading"], body, current["start"],
                          current["body_end"], current["signature"]))
        current = None

    for unit in units:
        if unit.role == "dropped":
            continue
        if unit.role == "category":
            close()
            category = unit.text
            categories.append(category)
        elif unit.role == "risk":
            close()
            current = {"category": category, "heading": unit.text, "start": unit.start, "signature": unit.signature,
                       "body": [], "body_end": unit.end}
        elif current is None:
            preamble.append(unit.text)
        else:
            current["body"].append(unit.text)
            current["body_end"] = unit.end
    close()

    inline = sum(1 for u in units if u.role == "risk" and u.inline)
    if inline:
        notes.append(f"{inline} risk heading(s) are bold lead-in sentences inside a paragraph")
    if running:
        notes.append(f"{running} repeated label line(s) removed as running headers")
    return Segmentation("\n".join(preamble), risks, categories, notes, 0, "sentence")


# -- structural mode (fallback) ---------------------------------------------------------


@dataclass
class _Block:
    kind: str  # "heading" or "body"
    texts: list[str]
    start: int
    end: int
    signature: str = ""

    @property
    def text(self) -> str:
        return " ".join(self.texts) if self.kind == "heading" else "\n".join(self.texts)


def _blocks(lines: list[Line]) -> list[_Block]:
    blocks: list[_Block] = []
    for line in lines:
        signature = _line_signature(line)
        is_heading = bool(signature) and len(line.text) <= MAX_HEADING_CHARS
        previous = blocks[-1] if blocks else None
        wraps = (
            is_heading and previous is not None and previous.kind == "heading"
            and previous.signature == signature and not previous.texts[-1].endswith(_STRUCTURAL_WRAP_END)
        )
        if wraps:
            previous.texts.append(line.text)
            previous.end = line.end
        else:
            blocks.append(_Block("heading" if is_heading else "body", [line.text], line.start, line.end, signature))
    return blocks


def _segment_structurally(section: list[Line]) -> Segmentation:
    blocks = _blocks(section)
    notes: list[str] = []
    preamble: list[str] = []
    risks: list[Risk] = []
    categories: list[str] = []
    category: str | None = None
    current: dict | None = None

    def close() -> None:
        nonlocal current
        if current is None:
            return
        body = "\n".join(current["body"])
        end = current["body_end"] if current["body"] else current["heading_end"]
        if not body:
            notes.append(f"risk {len(risks)} has a heading but no body text: {current['heading'][:60]!r}")
        risks.append(Risk(len(risks), current["category"], current["heading"], body, current["start"], end, current["signature"]))
        current = None

    for position, block in enumerate(blocks):
        following = blocks[position + 1] if position + 1 < len(blocks) else None
        if block.kind == "heading":
            close()
            if following is not None and following.kind == "heading":
                category = block.text
                categories.append(category)
            else:
                current = {
                    "category": category, "heading": block.text, "start": block.start,
                    "heading_end": block.end, "signature": block.signature, "body": [], "body_end": block.end,
                }
        elif current is None:
            preamble.append(block.text)
        else:
            current["body"].append(block.text)
            current["body_end"] = block.end
    close()

    if not risks:
        notes.append("no risk headings detected; the section may not use bold/italic headings")
    styles = Counter(risk.signature for risk in risks)
    if len(styles) > 1:
        notes.append(f"risk headings use mixed styles {dict(styles)}; some may be misclassified")
    dominant = styles.most_common(1)[0][0] if styles else None
    suspect = [
        b.text for p, b in enumerate(blocks[:-1])
        if b.kind == "heading" and blocks[p + 1].kind == "heading" and b.signature == dominant
    ]
    if suspect:
        notes.append(f"{len(suspect)} 'category' heading(s) share the risk-heading style; a risk may be missing its body")
    if risks:
        notes.append("structural mode: fewer than 3 heading sentences, so roles were inferred from layout only")
    return Segmentation("\n".join(preamble), risks, categories, notes, len(suspect), "structural")


# -- entry point --------------------------------------------------------------------------


def _relaxed_if_better(section: list[Line], standard: Segmentation) -> Segmentation:
    """When the normal rules find few risks, retry accepting bold lead-ins that end in a colon or have no
    closing punctuation; keep that result only if it finds more risks."""
    if len(standard.risks) >= FEW_RISKS:
        return standard
    units = _units(section, relaxed=True)
    signature = _risk_signature(units)
    if signature is None:
        return standard
    relaxed = _segment_by_sentences(units, signature)
    if len(relaxed.risks) > len(standard.risks):
        relaxed.notes.append("risk headings are bold lead-ins without closing punctuation (accepted by the relaxed rule)")
        return relaxed
    return standard


def segment_item_1a(lines: list[Line], item1a: Item1A) -> Segmentation:
    section = [line for line in lines if line.start >= item1a.start and line.end <= item1a.end]
    if section and _TITLE.match(section[0].text):
        section = section[1:]

    units = _units(section)
    risk_signature = _risk_signature(units)
    if risk_signature is None:
        return _relaxed_if_better(section, _segment_structurally(section))
    headings = [u for u in units if u.kind == "styled" and u.signature == risk_signature and _heading_like(u)]
    if headings and sum(u.inline for u in headings) / len(headings) >= INLINE_MAJORITY:
        wider = _units(section, SHORT_INLINE_HEADING_CHARS)
        return _relaxed_if_better(section, _segment_by_sentences(wider, _risk_signature(wider) or risk_signature, promote_leading_labels=True))
    return _relaxed_if_better(section, _segment_by_sentences(units, risk_signature))

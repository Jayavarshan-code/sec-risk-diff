"""Stage 6: split text into retrieval-sized chunks without losing position.

Design choices, each of which is an interview answer:
- **Paragraph-aware, not fixed-width.** Cutting every N characters slices
  sentences in half and hurts both retrieval and quoting. We pack whole
  paragraphs, falling back to sentences, then to a hard cut only for a
  single over-long sentence.
- **Overlap** repeats the tail of one chunk at the head of the next so an
  idea that straddles a boundary is still retrievable.
- **Exact offsets.** Every chunk is a contiguous slice of the source
  (`chunk.text == source[chunk.start:chunk.end]`), so a retrieved chunk can
  always be traced to, and quoted from, the original text.
- **Characters, not tokens.** Model-agnostic and cheap; roughly 4
  characters per token for English, so 1800 chars is about 450 tokens.
"""

import re
from dataclasses import dataclass

_SENTENCE_GAP = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int
    end: int
    text: str


def _hard_split(text: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    spans = []
    while end - start > max_chars:
        cut = text.rfind(" ", start, start + max_chars)
        if cut <= start:
            cut = start + max_chars
        spans.append((start, cut))
        start = cut
        while start < end and text[start] == " ":
            start += 1
    spans.append((start, end))
    return spans


def _units(text: str, max_chars: int) -> list[tuple[int, int]]:
    """Smallest packable pieces: whole lines, or sentences for long lines."""
    units: list[tuple[int, int]] = []
    for line in re.finditer(r"[^\n]+", text):
        line_start, line_end = line.span()
        if not line.group().strip():
            continue
        if line_end - line_start <= max_chars:
            units.append((line_start, line_end))
            continue
        position = line_start
        pieces = []
        for gap in _SENTENCE_GAP.finditer(text, line_start, line_end):
            pieces.append((position, gap.start()))
            position = gap.end()
        pieces.append((position, line_end))
        for piece_start, piece_end in pieces:
            if text[piece_start:piece_end].strip():
                units.extend(_hard_split(text, piece_start, piece_end, max_chars))
    return units


def chunk_text(text: str, *, max_chars: int = 1800, overlap_chars: int = 200) -> list[Chunk]:
    if max_chars <= 0 or not 0 <= overlap_chars < max_chars:
        raise ValueError("need max_chars > 0 and 0 <= overlap_chars < max_chars")
    units = _units(text, max_chars)
    if not units:
        return []

    chunks: list[Chunk] = []
    count = len(units)
    i = 0
    while True:
        j = i
        while j + 1 < count and units[j + 1][1] - units[i][0] <= max_chars:
            j += 1
        start, end = units[i][0], units[j][1]
        chunks.append(Chunk(len(chunks), start, end, text[start:end]))
        if j == count - 1:
            return chunks
        # Next chunk starts as early as the overlap allows, but must still
        # leave room for the next unit; falling back to "no overlap" always
        # works, which guarantees progress.
        next_start = j + 1
        for candidate in range(i + 1, j + 1):
            if units[j][1] - units[candidate][0] <= overlap_chars and units[j + 1][1] - units[candidate][0] <= max_chars:
                next_start = candidate
                break
        i = next_start


@dataclass(frozen=True)
class RiskChunk:
    risk_idx: int
    start: int  # offsets into the filing's full text
    end: int
    text: str  # == full_text[start:end]


def risk_chunks(risks, full_text: str, *, max_chars: int = 2400, overlap_chars: int = 200) -> list[RiskChunk]:
    """One chunk per risk when it fits, else the risk split into overlapping pieces.

    A risk is the natural unit of meaning, so retrieval should return whole
    risks wherever possible; a fixed-size window would cut across them. Every
    chunk is an exact slice of `full_text`, so a quote found in it can be
    located in the filing.
    """
    out: list[RiskChunk] = []
    for risk in risks:
        span = full_text[risk.start:risk.end]
        if not span.strip():
            continue
        if len(span) <= max_chars:
            out.append(RiskChunk(risk.index, risk.start, risk.end, span))
            continue
        for piece in chunk_text(span, max_chars=max_chars, overlap_chars=overlap_chars):
            out.append(RiskChunk(risk.index, risk.start + piece.start, risk.start + piece.end, piece.text))
    return out

"""Glue: a stored raw filing -> parsed text -> quality-checked -> chunked ->
embedded -> indexed, with lineage recorded in the manifest at each step.

Re-run behaviour: parsing is cheap and deterministic, so it simply re-runs.
Embedding is the expensive step, so it is skipped when the manifest shows
the same text was already embedded with the same embedder.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from sec_risk_diff.chunk import chunk_text
from sec_risk_diff.embed import Embedder
from sec_risk_diff.index import VectorIndex
from sec_risk_diff.parse.html_text import html_to_lines
from sec_risk_diff.parse.item1a import Item1A, extract_item_1a
from sec_risk_diff.parse.quality import QualityFlag, QualityThresholds, check_filing, check_segmentation, has_errors
from sec_risk_diff.segment import Segmentation, segment_item_1a
from sec_risk_diff.store import Manifest

# 2: page footers/headers and the document <title> are stripped from the canonical text
# 3: Item 1A is also split into individual risks (risks.json)
PARSER_VERSION = "5"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Processed:
    item1a: Item1A
    out_dir: Path
    flags: list[QualityFlag]
    text_sha256: str
    raw_sha256: str
    segmentation: Segmentation | None = None  # None when Item 1A was not found


def process_filing(
    raw_path: Path, processed_dir: Path, *, manifest: Manifest | None = None,
    thresholds: QualityThresholds = QualityThresholds(),
) -> Processed:
    """Writes under processed/<cik>/<accession>/:
      full.txt      canonical clean text; every offset refers to this file
      item1a.txt    the extracted section, only when found
      risks.json    Item 1A split into individual risks, only when found
      item1a.json   status, offsets, quality flags, hashes, parser version
    The raw path layout is raw/<cik>/<accession>/<document>.
    """
    raw_path = Path(raw_path)
    accession = raw_path.parent.name
    cik = raw_path.parent.parent.name

    raw = raw_path.read_bytes()
    raw_sha = _sha256(raw)
    lines = html_to_lines(raw)
    text = "\n".join(line.text for line in lines)
    text_sha = _sha256(text.encode("utf-8"))
    result = extract_item_1a(text)
    source_document, source_sha = raw_path.name, raw_sha
    if result.status == "not_found":
        # Item 1A may only point to an exhibit (an annual report). When the exhibit is stored next to the
        # filing, the risk factors are read from it, and every offset then refers to that document.
        for exhibit in sorted((raw_path.parent / "exhibits").glob("*.htm*")):
            if exhibit.name.endswith(".meta.json"):
                continue
            exhibit_raw = exhibit.read_bytes()
            exhibit_lines = html_to_lines(exhibit_raw)
            exhibit_text = "\n".join(line.text for line in exhibit_lines)
            exhibit_result = extract_item_1a(exhibit_text)
            if exhibit_result.status == "found":
                lines, text, source_document, source_sha = exhibit_lines, exhibit_text, exhibit.name, _sha256(exhibit_raw)
                text_sha = _sha256(text.encode("utf-8"))
                result = Item1A(exhibit_result.status, exhibit_result.text, exhibit_result.start, exhibit_result.end,
                                f"read from exhibit {exhibit.name}: {exhibit_result.detail}")
                break
    flags = check_filing(text, result, thresholds)
    segmentation = segment_item_1a(lines, result) if result.status == "found" else None
    if segmentation is not None:
        flags += check_segmentation(segmentation, thresholds)

    out_dir = Path(processed_dir) / cik / accession
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "full.txt").write_text(text, encoding="utf-8")
    (out_dir / "item1a.txt").unlink(missing_ok=True)
    (out_dir / "risks.json").unlink(missing_ok=True)
    if result.status == "found":
        (out_dir / "item1a.txt").write_text(result.text, encoding="utf-8")
    if segmentation is not None:
        (out_dir / "risks.json").write_text(
            json.dumps(
                {"mode": segmentation.mode, "preamble": segmentation.preamble, "categories": segmentation.categories,
                 "heading_styles": segmentation.heading_styles, "notes": segmentation.notes,
                 "risks": [asdict(risk) for risk in segmentation.risks]},
                indent=2, ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    flag_dicts = [asdict(f) for f in flags]
    (out_dir / "item1a.json").write_text(
        json.dumps(
            {"status": result.status, "start": result.start, "end": result.end, "detail": result.detail,
             "source_document": source_document, "source_sha256": source_sha, "full_text_chars": len(text), "text_sha256": text_sha, "raw_sha256": raw_sha,
             "parser_version": PARSER_VERSION, "quality_flags": flag_dicts},
            indent=2,
        ),
        encoding="utf-8",
    )

    if manifest is not None:
        manifest.ensure_filing(accession=accession, cik=cik, sha256=raw_sha, raw_path=raw_path)
        manifest.record_parse(
            accession=accession, parser_version=PARSER_VERSION, raw_sha256=raw_sha, text_sha256=text_sha,
            text_chars=len(text), item1a_status=result.status, item1a_start=result.start,
            item1a_end=result.end, flags=flag_dicts,
        )
        if segmentation is not None:
            manifest.record_segmentation(
                accession=accession, parser_version=PARSER_VERSION, risk_count=len(segmentation.risks),
                category_count=len(segmentation.categories), notes=segmentation.notes,
            )
        else:
            manifest.clear_segmentation(accession)
    return Processed(result, out_dir, flags, text_sha, raw_sha, segmentation)


@dataclass(frozen=True)
class IndexOutcome:
    chunks: int
    reason: str  # indexed | already_indexed | item1a_not_found | blocked_by_quality


def index_filing(
    out_dir: Path, *, embedder: Embedder, index: VectorIndex, manifest: Manifest | None = None,
    report_date: str | None = None, max_chars: int = 1800, overlap_chars: int = 200, force: bool = False,
) -> IndexOutcome:
    """Chunk a parsed filing's Item 1A, embed the chunks, add them to the index.

    Each chunk's metadata carries offsets into the filing's canonical
    `full.txt` (section start + chunk offset), so any retrieved chunk can be
    traced to, and quoted from, the exact place in the source.
    """
    out_dir = Path(out_dir)
    accession, cik = out_dir.name, out_dir.parent.name
    meta = json.loads((out_dir / "item1a.json").read_text(encoding="utf-8"))

    if meta["status"] != "found":
        return IndexOutcome(0, "item1a_not_found")
    if any(f["severity"] == "error" for f in meta["quality_flags"]):
        return IndexOutcome(0, "blocked_by_quality")
    if index.embedder_name != embedder.name:
        raise ValueError(f"index was built with '{index.embedder_name}', not '{embedder.name}'; vectors are not comparable")

    text = (out_dir / "item1a.txt").read_text(encoding="utf-8")
    text_sha = meta["text_sha256"]
    if manifest is not None and not force and not manifest.needs_index(accession, text_sha, embedder.name):
        return IndexOutcome(0, "already_indexed")

    chunks = chunk_text(text, max_chars=max_chars, overlap_chars=overlap_chars)
    vectors = embedder.embed([c.text for c in chunks])
    base = meta["start"]
    index.delete_where("accession", accession)  # re-indexing replaces, never duplicates
    index.add(
        [f"{accession}:{c.index}" for c in chunks],
        vectors,
        [
            {"accession": accession, "cik": cik, "report_date": report_date, "section": "item_1a",
             "chunk": c.index, "start": base + c.start, "end": base + c.end}
            for c in chunks
        ],
    )
    if manifest is not None:
        manifest.record_index(accession=accession, embedder=embedder.name, chunk_count=len(chunks), text_sha256=text_sha)
    return IndexOutcome(len(chunks), "indexed")

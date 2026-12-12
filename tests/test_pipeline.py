"""End to end, offline: raw HTML -> parse -> quality gate -> chunk -> embed ->
index -> retrieve, with lineage in the manifest, plus a smoke test of the CLI."""

import json

import pytest

from sec_risk_diff import cli, config
from sec_risk_diff.embed import HashingEmbedder
from sec_risk_diff.index import VectorIndex
from sec_risk_diff.pipeline import index_filing, process_filing
from sec_risk_diff.store import Manifest

TOPICS = [
    "Cybersecurity incidents such as ransomware and unauthorized access to our systems could disrupt operations and expose confidential customer data.",
    "Our reliance on a limited number of suppliers and contract manufacturers means shortages or shipping delays could interrupt product availability.",
    "Fluctuations in foreign currency exchange rates, particularly the euro and the yen, could reduce our reported revenue and gross margins.",
    "New privacy and data protection regulation in the European Union may increase compliance costs and restrict how we use customer information.",
]


def filing_html(*, extra_paragraph: str = "") -> str:
    risks = "".join(
        f"<p><b>Risk {i}.</b> {topic} We cannot be certain that these measures will be sufficient (variant {n}).</p>"
        for n in range(2)
        for i, topic in enumerate(TOPICS)
    )
    return f"""<html><body>
    <table><tr><td>Item 1A.</td><td>Risk Factors</td><td>3</td></tr>
           <tr><td>Item 1B.</td><td>Unresolved Staff Comments</td><td>9</td></tr></table>
    <div>Item 1A. Risk Factors</div>{risks}{extra_paragraph}
    <div>Item 1B. Unresolved Staff Comments</div><p>None.</p>
    <div>Item 2. Properties</div><p>Our headquarters.</p>
    </body></html>"""


@pytest.fixture
def raw_filing(tmp_path):
    path = tmp_path / "raw" / "0000000001" / "0000000001-24-000001" / "filing.htm"
    path.parent.mkdir(parents=True)
    path.write_text(filing_html(), encoding="utf-8")
    return path


def test_full_path_from_raw_html_to_a_retrievable_chunk(tmp_path, raw_filing):
    manifest = Manifest(tmp_path / "manifest.db")
    processed = process_filing(raw_filing, tmp_path / "processed", manifest=manifest)

    assert processed.item1a.status == "found"
    assert {f.code for f in processed.flags} >= {"FULL_TEXT_SHORT"}  # tiny synthetic filing, warned but not blocked
    assert (processed.out_dir / "full.txt").exists() and (processed.out_dir / "item1a.txt").exists()
    assert manifest.get_parse("0000000001-24-000001")["item1a_status"] == "found"

    embedder = HashingEmbedder()
    index = VectorIndex(embedder.name)
    outcome = index_filing(
        processed.out_dir, embedder=embedder, index=index, manifest=manifest,
        report_date="2023-12-31", max_chars=400, overlap_chars=0,
    )
    assert outcome.reason == "indexed" and outcome.chunks > 3 and len(index) == outcome.chunks

    hit = index.search(embedder.embed(["ransomware and unauthorized access to systems"])[0], k=1)[0]
    full_text = (processed.out_dir / "full.txt").read_text(encoding="utf-8")
    quoted = full_text[hit.metadata["start"]:hit.metadata["end"]]
    assert "ransomware" in quoted  # the right chunk came back, and its offsets point at real text in full.txt
    assert hit.metadata["report_date"] == "2023-12-31"


def test_reindexing_unchanged_text_is_skipped_and_force_replaces_not_duplicates(tmp_path, raw_filing):
    manifest = Manifest(tmp_path / "manifest.db")
    processed = process_filing(raw_filing, tmp_path / "processed", manifest=manifest)
    embedder, index = HashingEmbedder(), VectorIndex("hash-256")

    first = index_filing(processed.out_dir, embedder=embedder, index=index, manifest=manifest, max_chars=400)
    size = len(index)
    again = index_filing(processed.out_dir, embedder=embedder, index=index, manifest=manifest, max_chars=400)
    assert again.reason == "already_indexed" and len(index) == size

    forced = index_filing(processed.out_dir, embedder=embedder, index=index, manifest=manifest, max_chars=400, force=True)
    assert forced.chunks == first.chunks and len(index) == size  # replaced, never duplicated


def test_vectors_from_a_different_embedder_are_refused(tmp_path, raw_filing):
    processed = process_filing(raw_filing, tmp_path / "processed")
    with pytest.raises(ValueError, match="not comparable"):
        index_filing(processed.out_dir, embedder=HashingEmbedder(), index=VectorIndex("ollama:nomic-embed-text"))


def test_filing_with_mis_decoded_text_is_blocked_from_the_index(tmp_path):
    path = tmp_path / "raw" / "0000000002" / "0000000002-24-000001" / "filing.htm"
    path.parent.mkdir(parents=True)
    path.write_text(filing_html(extra_paragraph="<p>" + "Itâ€™s broken. " * 40 + "</p>"), encoding="utf-8")

    processed = process_filing(path, tmp_path / "processed")
    assert "ENCODING_SUSPECT" in {f.code for f in processed.flags}
    outcome = index_filing(processed.out_dir, embedder=HashingEmbedder(), index=VectorIndex("hash-256"))
    assert outcome.reason == "blocked_by_quality" and outcome.chunks == 0


def test_filing_without_item_1a_is_not_indexed(tmp_path):
    path = tmp_path / "raw" / "0000000003" / "0000000003-24-000001" / "filing.htm"
    path.parent.mkdir(parents=True)
    path.write_text("<html><body><p>Not a 10-K at all.</p></body></html>", encoding="utf-8")
    processed = process_filing(path, tmp_path / "processed")
    outcome = index_filing(processed.out_dir, embedder=HashingEmbedder(), index=VectorIndex("hash-256"))
    assert processed.item1a.status == "not_found" and outcome.reason == "item1a_not_found"


def test_reprocessing_after_a_fix_removes_a_stale_section_file(tmp_path, raw_filing):
    processed = process_filing(raw_filing, tmp_path / "processed")
    assert (processed.out_dir / "item1a.txt").exists()
    raw_filing.write_text("<html><body><p>Replaced with a non-10-K.</p></body></html>", encoding="utf-8")
    process_filing(raw_filing, tmp_path / "processed")
    assert not (processed.out_dir / "item1a.txt").exists()
    assert json.loads((processed.out_dir / "item1a.json").read_text())["status"] == "not_found"


def test_cli_extract_index_search_status(tmp_path, raw_filing, monkeypatch, capsys):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.db")

    assert cli.main(["extract", str(raw_filing)]) == 0
    assert cli.main(["index", "--embedder", "hash"]) == 0
    assert "indexed" in capsys.readouterr().out

    assert cli.main(["index", "--embedder", "hash"]) == 0  # second run is a no-op
    assert "already_indexed" in capsys.readouterr().out

    assert cli.main(["search", "ransomware unauthorized access", "--embedder", "hash", "-k", "1"]) == 0
    assert "ransomware" in capsys.readouterr().out

    assert cli.main(["status"]) == 0
    status = capsys.readouterr().out
    assert "item1A found" in status and "via hash-256" in status

    assert cli.main(["search", "x", "--embedder", "ollama"]) == 2  # index was built with a different embedder


# --- Item 1A that only points to an exhibit (Wells Fargo): the stored exhibit is read instead ---

def test_a_filing_that_only_points_to_an_exhibit_is_read_from_the_stored_exhibit(tmp_path):
    main = tmp_path / "raw" / "0000000002" / "0000000002-26-000001" / "filing.htm"
    main.parent.mkdir(parents=True)
    main.write_text("""<html><body><div>Item 1A. Risk Factors</div>
        <p>Information in response to this item can be found in the 2025 Annual Report to Shareholders under Risk Factors. That information is incorporated by reference.</p>
        <div>Item 1B. Unresolved Staff Comments</div><p>None.</p><div>Item 2. Properties</div><p>HQ.</p></body></html>""", encoding="utf-8")
    processed = tmp_path / "processed"
    first = process_filing(main, processed)
    assert first.item1a.status == "not_found"            # nothing stored yet: reported as before

    (main.parent / "exhibits").mkdir()
    risks = "".join(f"<p><b><i>Risk {i} could materially harm our business and results.</i></b> {TOPICS[i % 4]} We cannot be certain these measures will suffice (variant {i}).</p>" for i in range(8))
    (main.parent / "exhibits" / "annual.htm").write_text(
        f"<html><body><p>Financial review</p><div>Risk Factors</div>{risks}<div>Controls and Procedures</div><p>None.</p></body></html>",
        encoding="utf-8")
    again = process_filing(main, processed)
    out = processed / "0000000002" / "0000000002-26-000001"
    meta = json.loads((out / "item1a.json").read_text(encoding="utf-8"))
    assert again.item1a.status == "found" and "read from exhibit annual.htm" in again.item1a.detail
    assert meta["source_document"] == "annual.htm"
    full = (out / "full.txt").read_text(encoding="utf-8")
    assert "Financial review" in full and "Information in response" not in full      # offsets refer to the exhibit text
    assert full[meta["start"]:meta["end"]] == (out / "item1a.txt").read_text(encoding="utf-8")
    assert len(json.loads((out / "risks.json").read_text(encoding="utf-8"))["risks"]) == 8

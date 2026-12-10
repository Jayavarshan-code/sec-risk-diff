import json
from pathlib import Path

from sec_risk_diff.store import Manifest


def _manifest(tmp_path) -> Manifest:
    return Manifest(tmp_path / "db" / "manifest.db")


def _filing(manifest: Manifest, accession="0000000001-24-000001", sha="a" * 64, **overrides):
    manifest.record_filing(**{
        "accession": accession, "cik": "0000000001", "form": "10-K", "filing_date": "2024-02-01",
        "report_date": "2023-12-31", "source_url": "https://example.test/x", "sha256": sha,
        "raw_path": Path("raw/x.htm"), **overrides,
    })


def test_record_filing_is_an_upsert_not_a_duplicate(tmp_path):
    manifest = _manifest(tmp_path)
    _filing(manifest, sha="a" * 64)
    _filing(manifest, sha="b" * 64)
    rows = manifest.list_filings()
    assert len(rows) == 1 and rows[0]["sha256"] == "b" * 64


def test_ensure_filing_never_overwrites_richer_metadata(tmp_path):
    manifest = _manifest(tmp_path)
    _filing(manifest)
    manifest.ensure_filing(accession="0000000001-24-000001", cik="0000000001", sha256="z" * 64, raw_path=Path("other.htm"))
    row = manifest.list_filings()[0]
    assert row["form"] == "10-K" and row["sha256"] == "a" * 64


def test_parse_round_trips_with_quality_flags(tmp_path):
    manifest = _manifest(tmp_path)
    _filing(manifest)
    flags = [{"code": "FULL_TEXT_SHORT", "severity": "warn", "detail": "x"}]
    manifest.record_parse(
        accession="0000000001-24-000001", parser_version="1", raw_sha256="r", text_sha256="t", text_chars=10,
        item1a_status="found", item1a_start=1, item1a_end=9, flags=flags,
    )
    parse = manifest.get_parse("0000000001-24-000001")
    assert parse["item1a_status"] == "found" and json.loads(parse["quality_flags"]) == flags
    assert manifest.get_parse("missing") is None


def test_needs_index_is_true_only_when_something_changed(tmp_path):
    manifest = _manifest(tmp_path)
    acc = "0000000001-24-000001"
    assert manifest.needs_index(acc, "text-v1", "hash-256") is True  # never indexed

    manifest.record_index(accession=acc, embedder="hash-256", chunk_count=4, text_sha256="text-v1")
    assert manifest.needs_index(acc, "text-v1", "hash-256") is False  # identical input, skip
    assert manifest.needs_index(acc, "text-v2", "hash-256") is True  # the text changed
    assert manifest.needs_index(acc, "text-v1", "ollama:nomic-embed-text") is True  # different embedder


def test_listing_joins_filing_parse_and_index_state(tmp_path):
    manifest = _manifest(tmp_path)
    _filing(manifest)
    row = manifest.list_filings()[0]
    assert row["item1a_status"] is None and row["embedder"] is None  # ingested, not yet parsed or indexed

    manifest.record_parse(
        accession="0000000001-24-000001", parser_version="1", raw_sha256="r", text_sha256="t", text_chars=10,
        item1a_status="found", item1a_start=1, item1a_end=9, flags=[],
    )
    manifest.record_index(accession="0000000001-24-000001", embedder="hash-256", chunk_count=3, text_sha256="t")
    row = manifest.list_filings()[0]
    assert row["item1a_status"] == "found" and row["chunk_count"] == 3


def test_state_survives_reopening_the_file(tmp_path):
    _filing(_manifest(tmp_path))
    assert len(_manifest(tmp_path).list_filings()) == 1

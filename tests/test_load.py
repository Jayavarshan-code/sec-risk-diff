import json

import pytest

from sec_risk_diff import load


def make_filing(tmp_path, cik="0000000001", acc="0000000001-26-000001", text_sha="t1", risks=2, company=True, parsed_extra=None, with_risks_file=True):
    raw = tmp_path / "raw"
    proc = tmp_path / "processed"
    (raw / cik / acc).mkdir(parents=True, exist_ok=True)
    (proc / cik / acc).mkdir(parents=True, exist_ok=True)
    (raw / cik / acc / "doc.htm").write_text("<html/>")
    (raw / cik / acc / "doc.htm.meta.json").write_text(json.dumps(
        {"url": "https://x/doc.htm", "accession": acc, "form": "10-K", "filing_date": "2026-02-01", "report_date": "2025-12-31"}))
    if company:
        (raw / cik / "company.json").write_text(json.dumps({"cik": cik, "name": "Example Corp", "tickers": ["EXM", "EXM-P"]}))
    item = {"status": "found", "start": 10, "end": 500, "detail": "", "full_text_chars": 1000, "text_sha256": text_sha,
            "raw_sha256": "r1", "parser_version": "3", "quality_flags": [{"code": "X", "severity": "warn", "detail": "d"}]}
    item.update(parsed_extra or {})
    (proc / cik / acc / "item1a.json").write_text(json.dumps(item))
    if with_risks_file:
        (proc / cik / acc / "risks.json").write_text(json.dumps({"risks": [
            {"index": i, "category": "Cat", "heading": f"Heading {i}.", "body": f"Body {i}", "start": 20 + i * 100, "end": 90 + i * 100, "signature": "bold"}
            for i in range(risks)]}))
    return raw, proc


def test_a_filing_is_loaded_with_company_risks_and_flags(conn, tmp_path):
    raw, proc = make_filing(tmp_path)
    (res,) = load.load_all(conn, proc, raw)
    assert (res.action, res.risks) == (load.INSERTED, 2)
    assert conn.execute("SELECT name, ticker FROM companies").fetchone() == ("Example Corp", "EXM")
    f = conn.execute("SELECT form, report_date::text, text_sha256, item1a_status, quality_flags FROM filings").fetchone()
    assert f[:4] == ("10-K", "2025-12-31", "t1", "found") and f[4][0]["code"] == "X"
    rows = conn.execute("SELECT idx, heading, start_offset, end_offset FROM risks ORDER BY idx").fetchall()
    assert rows == [(0, "Heading 0.", 20, 90), (1, "Heading 1.", 120, 190)]


def test_loading_twice_changes_nothing(conn, tmp_path):
    raw, proc = make_filing(tmp_path)
    load.load_all(conn, proc, raw)
    ids = conn.execute("SELECT id FROM risks ORDER BY id").fetchall()
    (res,) = load.load_all(conn, proc, raw)
    assert res.action == load.UNCHANGED
    assert conn.execute("SELECT id FROM risks ORDER BY id").fetchall() == ids  # same rows, not recreated


def test_changed_text_replaces_the_risks(conn, tmp_path):
    raw, proc = make_filing(tmp_path, risks=2)
    load.load_all(conn, proc, raw)
    raw, proc = make_filing(tmp_path, text_sha="t2", risks=3)
    (res,) = load.load_all(conn, proc, raw)
    assert (res.action, res.risks) == (load.UPDATED, 3)
    assert conn.execute("SELECT count(*) FROM risks").fetchone()[0] == 3
    assert conn.execute("SELECT text_sha256 FROM filings").fetchone()[0] == "t2"


def test_new_parser_version_with_same_text_reloads(conn, tmp_path):
    raw, proc = make_filing(tmp_path)
    load.load_all(conn, proc, raw)
    raw, proc = make_filing(tmp_path, parsed_extra={"parser_version": "4"})
    assert load.load_all(conn, proc, raw)[0].action == load.UPDATED


def test_reload_is_refused_when_analysis_points_at_the_old_risks(conn, tmp_path):
    raw, proc = make_filing(tmp_path, acc="0000000001-25-000001", text_sha="a")
    make_filing(tmp_path, acc="0000000001-26-000001", text_sha="b")
    load.load_all(conn, proc, raw)
    old, new = "0000000001-25-000001", "0000000001-26-000001"
    rid = conn.execute("SELECT id FROM risks WHERE accession = %s AND idx = 0", (new,)).fetchone()[0]
    run = conn.execute("INSERT INTO analysis_runs (old_accession, new_accession, model, prompt_sha256) VALUES (%s,%s,'m','h') RETURNING id", (old, new)).fetchone()[0]
    conn.execute("INSERT INTO alignments (run_id, label, new_risk_id, score, ratio) VALUES (%s,'new',%s,0,0)", (run, rid))
    conn.commit()
    raw, proc = make_filing(tmp_path, acc=new, text_sha="changed")
    with pytest.raises(load.LoadError, match="analysis results already refer"):
        load.load_filing(conn, proc / "0000000001" / new, raw)
    conn.rollback()
    assert conn.execute("SELECT count(*) FROM risks WHERE accession = %s", (new,)).fetchone()[0] == 2  # nothing lost


def test_company_without_a_company_file_still_loads(conn, tmp_path):
    raw, proc = make_filing(tmp_path, company=False)
    load.load_all(conn, proc, raw)
    assert conn.execute("SELECT name, ticker FROM companies").fetchone() == (None, None)


def test_a_later_company_file_fills_in_missing_name_without_erasing_it(conn, tmp_path):
    raw, proc = make_filing(tmp_path, company=False)
    load.load_all(conn, proc, raw)
    raw, proc = make_filing(tmp_path, company=True, text_sha="t2")
    load.load_all(conn, proc, raw)
    assert conn.execute("SELECT name FROM companies").fetchone()[0] == "Example Corp"
    raw, proc = make_filing(tmp_path, company=False, text_sha="t3")
    (raw / "0000000001" / "company.json").unlink(missing_ok=True)
    load.load_all(conn, proc, raw)
    assert conn.execute("SELECT name FROM companies").fetchone()[0] == "Example Corp"  # not wiped


def test_filing_without_risks_loads_with_zero_risks(conn, tmp_path):
    raw, proc = make_filing(tmp_path, with_risks_file=False)
    (res,) = load.load_all(conn, proc, raw)
    assert (res.action, res.risks) == (load.INSERTED, 0)


def test_missing_raw_download_is_an_error_not_a_guess(conn, tmp_path):
    raw, proc = make_filing(tmp_path)
    (raw / "0000000001" / "0000000001-26-000001" / "doc.htm.meta.json").unlink()
    with pytest.raises(load.LoadError, match="raw download is missing"):
        load.load_all(conn, proc, raw)


def test_discover_finds_only_parsed_filings(tmp_path):
    raw, proc = make_filing(tmp_path)
    (proc / "0000000001" / "empty-acc").mkdir()
    assert [p.name for p in load.discover(proc)] == ["0000000001-26-000001"]

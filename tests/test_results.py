import copy

import pytest

from sec_risk_diff import results
from test_load import make_filing
from sec_risk_diff import load


def two_filings(conn, tmp_path):
    # Same risks in both years, except the new year edits risk 0 and adds risk 2.
    raw, proc = make_filing(tmp_path, acc="0000000001-25-000001", text_sha="a", risks=2)
    make_filing(tmp_path, acc="0000000001-26-000001", text_sha="b", risks=3)
    load.load_all(conn, proc, raw)
    return "0000000001-25-000001", "0000000001-26-000001"


def finding(old_i, new_i, label, **kw):
    f = {"label": label, "old_index": old_i, "new_index": new_i, "heading": "h", "status": "verified",
         "model": "scripted", "summary": "Something changed.", "significance": "low", "error": "",
         "evidence": [{"side": "new", "quote": "q", "verified": True, "start": 5, "end": 6, "reason": "ok"},
                      {"side": "new", "quote": "bad", "verified": False, "start": None, "end": None, "reason": "not found"}]}
    f.update(kw)
    return f


def report(old, new, findings):
    return {"old": old, "new": new, "model": "scripted", "findings": findings}


def test_report_becomes_run_alignments_findings_and_evidence(conn, tmp_path):
    old, new = two_filings(conn, tmp_path)
    run_id, created = results.save_report(conn, report(old, new, [finding(None, 2, "new")]))
    assert created
    # every risk of both filings is aligned, not just the analysed one
    labels = conn.execute("SELECT label, count(*) FROM alignments WHERE run_id = %s GROUP BY label ORDER BY label", (run_id,)).fetchall()
    assert sum(n for _, n in labels) == 3 and ("new", 1) in labels
    status, summary = conn.execute("SELECT status, summary FROM findings").fetchone()
    assert (status, summary) == ("verified", "Something changed.")
    assert conn.execute("SELECT verified, count(*) FROM evidence GROUP BY verified ORDER BY verified").fetchall() == [(False, 1), (True, 1)]
    assert conn.execute("SELECT model, params->>'findings' FROM analysis_runs").fetchone() == ("scripted", "1")


def test_importing_the_same_report_twice_changes_nothing(conn, tmp_path):
    old, new = two_filings(conn, tmp_path)
    r = report(old, new, [finding(None, 2, "new")])
    first, created1 = results.save_report(conn, r)
    second, created2 = results.save_report(conn, copy.deepcopy(r))
    assert (created1, created2) == (True, False) and first == second
    assert conn.execute("SELECT count(*) FROM analysis_runs").fetchone()[0] == 1


def test_a_changed_report_is_a_new_run(conn, tmp_path):
    old, new = two_filings(conn, tmp_path)
    a, _ = results.save_report(conn, report(old, new, [finding(None, 2, "new")]))
    b, created = results.save_report(conn, report(old, new, [finding(None, 2, "new", summary="Different.")]))
    assert created and a != b


def test_unloaded_filings_are_reported_clearly(conn, tmp_path):
    with pytest.raises(results.ReportImportError, match="db load"):
        results.save_report(conn, report("nope-1", "nope-2", []))


def test_a_finding_that_matches_no_alignment_rolls_everything_back(conn, tmp_path):
    old, new = two_filings(conn, tmp_path)
    with pytest.raises(results.ReportImportError, match="matches no alignment"):
        results.save_report(conn, report(old, new, [finding(None, 2, "new"), finding(7, 9, "modified")]))
    conn.rollback()
    assert conn.execute("SELECT count(*) FROM analysis_runs").fetchone()[0] == 0  # not half-imported
    assert conn.execute("SELECT count(*) FROM findings").fetchone()[0] == 0


def test_a_partial_report_is_refused(conn, tmp_path):
    old, new = two_filings(conn, tmp_path)
    r = report(old, new, [finding(None, 2, "new")])
    r["complete"] = False
    with pytest.raises(results.ReportImportError, match="partial"):
        results.save_report(conn, r)
    assert conn.execute("SELECT count(*) FROM analysis_runs").fetchone()[0] == 0


def test_changes_are_stored_with_the_finding_and_read_back(conn, tmp_path):
    old, new = two_filings(conn, tmp_path)
    ch = [{"type": "added", "description": "New AI paragraph.", "old_quote": "", "new_quote": "q", "status": "verified", "reason": ""},
          {"type": "removed", "description": "Dropped.", "old_quote": "x", "new_quote": "", "status": "unverified", "reason": "still in the new risk"}]
    results.save_report(conn, report(old, new, [finding(None, 2, "new", changes=ch)]))
    assert conn.execute("SELECT changes FROM findings").fetchone()[0] == ch


def test_a_report_without_changes_still_imports(conn, tmp_path):
    old, new = two_filings(conn, tmp_path)
    results.save_report(conn, report(old, new, [finding(None, 2, "new")]))
    assert conn.execute("SELECT changes FROM findings").fetchone()[0] == []

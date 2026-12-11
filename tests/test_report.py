from sec_risk_diff import report as rp
from sec_risk_diff.report import EvidenceRow, FindingRow, ReportData


def ev(verified=True, quote="The Company orders components well ahead of demand.", side="new"):
    return EvidenceRow(side, quote, verified, 10 if verified else None, 60 if verified else None, "ok" if verified else "quote not found in the risk text")


def f(label="modified", heading="Heading", status="verified", sig="low", evidence=None, summary="It changed.", error=""):
    return FindingRow(label, heading, "Business Risks", status, sig, summary, error, evidence if evidence is not None else [ev()])


def data(findings):
    return ReportData("Apple Inc. (AAPL)", "2025-09-27", "2026-09-26", "ACC-OLD", "ACC-NEW", "ollama:qwen3:8b",
                      {"unchanged": 5, "modified": 20, "new": 1, "removed": 0}, findings)


def test_sections_put_unverified_first_then_significance_high_to_low():
    d = data([f(heading="low one", sig="low"), f(heading="bad", status="unverified", sig="high"), f(heading="high one", sig="high"),
              f(heading="mid", sig="medium"), f(heading="unrated", sig=None)])
    titles = [t for t, _ in rp.sections(d)]
    assert titles == ["Needs review: not fully verified", "High significance", "Medium significance", "Low significance", "Unrated"]
    assert [x.heading for x in rp.sections(d)[0][1]] == ["bad"]  # a high-significance finding that failed verification is NOT shown as high


def test_within_a_section_new_then_removed_then_modified():
    d = data([f("modified", "m"), f("removed", "r"), f("new", "n")])
    assert [x.label for x in rp.sections(d)[0][1]] == ["new", "removed", "modified"]


def test_empty_groups_are_omitted():
    assert rp.sections(data([])) == []


def test_markdown_shows_counts_note_spans_and_flags_unverified_quotes():
    d = data([f(), f(status="partial", evidence=[ev(), ev(False, "An invented sentence that is not in the filing.")])])
    md = rp.render_markdown(d)
    assert "20 modified, 1 new, 0 removed, 5 unchanged" in md and "ollama:qwen3:8b" in md
    assert "summaries and significance ratings are written by the model" in md.lower()
    assert "ACC-NEW characters 10-60" in md and "verified" in md
    assert "~~An invented sentence that is not in the filing.~~" in md and "NOT VERIFIED (quote not found in the risk text)" in md
    assert "## Needs review" in md and "5 risks were at least 98.5% identical" in md and "short deletion can slip" in md


def test_html_escapes_everything_that_came_from_a_filing_or_a_model():
    evil = "<script>alert(1)</script> & \"quotes\""
    d = data([f(heading=evil, summary=evil, evidence=[ev(quote=evil), ev(False, quote=evil)], error=evil, status="error")])
    page = rp.render_html(d)
    assert "<script>" not in page
    assert page.count("&lt;script&gt;alert(1)&lt;/script&gt; &amp; &quot;quotes&quot;") >= 4
    d.company = evil
    assert "<script>" not in rp.render_html(d)


def test_html_is_a_complete_themed_page():
    page = rp.render_html(data([f()]))
    assert page.startswith("<!doctype html>") and "prefers-color-scheme:dark" in page and "name=viewport" in page
    assert "<blockquote>" in page and "class=ok" in page


def test_error_findings_say_the_analysis_failed():
    d = data([f(status="error", error="Could not reach Ollama", evidence=[], summary="")])
    assert "Analysis failed:** Could not reach Ollama" in rp.render_markdown(d)
    assert "Analysis failed:</strong> Could not reach Ollama" in rp.render_html(d)


def test_load_report_reads_a_saved_run_from_the_database(conn, tmp_path):
    from sec_risk_diff import load, results
    from test_load import make_filing
    raw, proc = make_filing(tmp_path, acc="0000000001-25-000001", text_sha="a", risks=2)
    make_filing(tmp_path, acc="0000000001-26-000001", text_sha="b", risks=3)
    load.load_all(conn, proc, raw)
    finding = {"label": "new", "old_index": None, "new_index": 2, "heading": "h", "status": "verified", "model": "m",
               "summary": "A new risk appeared.", "significance": "high", "error": "",
               "evidence": [{"side": "new", "quote": "q" * 30, "verified": True, "start": 5, "end": 35, "reason": "ok"}]}
    run_id, _ = results.save_report(conn, {"old": "0000000001-25-000001", "new": "0000000001-26-000001", "model": "m", "findings": [finding]})
    d = rp.load_report(conn, run_id)
    assert d.company == "Example Corp (EXM)" and (d.old_period, d.new_period) == ("2025-12-31", "2025-12-31")
    assert sum(d.counts.values()) == 3 and d.counts["new"] == 1
    (x,) = d.findings
    assert (x.label, x.heading, x.significance, x.evidence[0].start) == ("new", "Heading 2.", "high", 5)
    import pytest
    with pytest.raises(LookupError):
        rp.load_report(conn, 999999)


def test_changes_are_shown_with_their_confirmation_state():
    from sec_risk_diff import report as rp

    ch = [{"type": "added", "description": "New AI paragraph.", "old_quote": "", "new_quote": "q", "status": "verified", "reason": ""},
          {"type": "removed", "description": "Dropped <b>x</b>.", "old_quote": "x", "new_quote": "", "status": "unverified", "reason": "still in the new risk"}]
    f = rp.FindingRow("modified", "Heading", "Cat", "partial", "medium", "Summary.", "", [], ch)
    data = rp.ReportData("Co (T)", "2025", "2026", "a", "b", "m", {"unchanged": 0, "modified": 1, "new": 0, "removed": 0}, [f])
    md = rp.render_markdown(data)
    assert "**added**, confirmed: New AI paragraph." in md
    assert "**removed**, NOT CONFIRMED (still in the new risk)" in md
    page = rp.render_html(data)
    assert "<strong>added</strong>, <span class=ok>confirmed</span>: New AI paragraph." in page
    assert "Dropped &lt;b&gt;x&lt;/b&gt;." in page and "<b>x</b>" not in page  # model text is escaped

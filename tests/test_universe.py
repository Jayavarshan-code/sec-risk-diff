import json
from types import SimpleNamespace

import httpx
import pytest

from sec_risk_diff import universe
from sec_risk_diff.embed import OllamaEmbedder
from sec_risk_diff.ingest.edgar import Filing, UnknownTickerError
from sec_risk_diff.universe import Company

TICKERS = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 1652044, "ticker": "GOOGL", "title": "Alphabet Inc."},
    "2": {"cik_str": 1652044, "ticker": "GOOG", "title": "Alphabet Inc."},
    "3": {"cik_str": 789019, "ticker": "MSFT", "title": "MICROSOFT CORP"},
}


# ---- choosing companies ---------------------------------------------------------------------

def test_all_means_one_company_per_cik_in_edgars_order():
    cs = universe.select_universe(TICKERS)
    assert [c.ticker for c in cs] == ["AAPL", "GOOGL", "MSFT"]          # GOOG is the same company as GOOGL
    assert cs[0] == Company("0000320193", "AAPL", "Apple Inc.")


def test_limit_and_offset_take_a_slice_so_a_huge_list_can_be_done_in_stages():
    assert [c.ticker for c in universe.select_universe(TICKERS, limit=2)] == ["AAPL", "GOOGL"]
    assert [c.ticker for c in universe.select_universe(TICKERS, offset=1, limit=5)] == ["GOOGL", "MSFT"]


def test_named_tickers_keep_the_order_given_ignore_case_and_dedupe_share_classes():
    cs = universe.select_universe(TICKERS, ["msft", "goog", "GOOGL", "AAPL"])
    assert [c.ticker for c in cs] == ["MSFT", "GOOG", "AAPL"]


def test_an_unknown_ticker_is_an_error_not_a_silent_skip():
    with pytest.raises(UnknownTickerError):
        universe.select_universe(TICKERS, ["AAPL", "NOPE"])


def test_ticker_files_allow_comments_and_any_whitespace():
    assert universe.read_ticker_file("# batch\nAAPL MSFT\n\n  GOOGL  # alphabet\n") == ["AAPL", "MSFT", "GOOGL"]
    assert universe.read_ticker_file("") == []


# ---- progress file --------------------------------------------------------------------------

def test_the_latest_line_for_a_company_wins(tmp_path):
    p = tmp_path / "p.jsonl"
    universe.append_progress(p, {"cik": "1", "status": "error"})
    universe.append_progress(p, {"cik": "2", "status": "ok"})
    universe.append_progress(p, {"cik": "1", "status": "ok"})
    assert {k: v["status"] for k, v in universe.read_progress(p).items()} == {"1": "ok", "2": "ok"}
    assert universe.read_progress(tmp_path / "missing.jsonl") == {}


# ---- running a batch ------------------------------------------------------------------------

def filing(cik, n):
    return Filing(cik, f"{cik}-2{n}-000001", "10-K", f"202{n}-02-01", f"202{n}-01-01", "doc.htm")


class FakeClient:
    def __init__(self, fail=(), none=()):
        self.fail, self.none, self.calls = set(fail), set(none), []

    def latest_10ks(self, ticker=None, n=2, *, cik=None):
        self.calls.append(cik)
        if cik in self.fail:
            raise httpx.ConnectError("boom")
        return [] if cik in self.none else [filing(cik, i) for i in range(n)]

    def company_info(self, cik):
        return {"cik": cik, "name": f"Name {cik}", "tickers": [] if cik.endswith("04") else [f"T{cik[-2:]}"]}

    def tickers_json(self):
        return {"0": {"cik_str": 4, "ticker": "xyz", "title": "Four"}}

    def download(self, f):
        return self.raw[f.cik] if hasattr(self, "raw") else None


class FakeManifest:
    def __init__(self):
        self.recorded = []

    def record_filing(self, **kw):
        self.recorded.append(kw["accession"])


def fake_process(raw_path, processed_dir, *, manifest=None):
    return SimpleNamespace(item1a=SimpleNamespace(status="found"), segmentation=SimpleNamespace(risks=[1, 2, 3]),
                           flags=[SimpleNamespace(severity="warn", code="few_risks")])


def make(tmp_path, client):
    raw = tmp_path / "raw"
    client.download = lambda f: _write_raw(raw, f)
    return dict(client=client, manifest=FakeManifest(), n=2, raw_dir=raw, processed_dir=tmp_path / "proc",
                progress_path=tmp_path / "progress.jsonl", process=fake_process, say=lambda s: None)


def _write_raw(raw, f):
    p = raw / f.cik / f.accession / f.primary_document
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"<html>x</html>")
    return p


CS = [Company(f"00000000{i:02d}", f"T{i}", f"Co {i}") for i in range(1, 5)]


def test_a_batch_records_each_company_and_writes_company_json(tmp_path):
    kw = make(tmp_path, FakeClient(none={CS[1].cik}))
    counts = universe.run_batch(CS[:3], **kw)
    assert counts == {"ok": 2, "no_10k": 1, "error": 0, "skipped": 0}
    rows = universe.read_progress(kw["progress_path"])
    assert rows[CS[0].cik]["filings"][0] == {"accession": f"{CS[0].cik}-20-000001", "report_date": "2020-01-01",
                                             "item1a": "found", "risks": 3, "flags": ["warn:few_risks"]}
    assert rows[CS[1].cik]["status"] == "no_10k"
    info = json.loads((kw["raw_dir"] / CS[0].cik / "company.json").read_text())
    assert info["name"] == f"Name {CS[0].cik}"
    assert len(kw["manifest"].recorded) == 4          # 2 filings x 2 companies


def test_one_failing_company_does_not_stop_the_batch_and_is_retried_on_rerun(tmp_path):
    client = FakeClient(fail={CS[0].cik})
    kw = make(tmp_path, client)
    assert universe.run_batch(CS[:3], **kw) == {"ok": 2, "no_10k": 0, "error": 1, "skipped": 0}
    assert "ConnectError" in universe.read_progress(kw["progress_path"])[CS[0].cik]["detail"]
    client.fail.clear(); client.calls.clear()
    assert universe.run_batch(CS[:3], **kw) == {"ok": 1, "no_10k": 0, "error": 0, "skipped": 2}
    assert client.calls == [CS[0].cik]                # only the failed one was fetched again


def test_finished_companies_are_skipped_without_any_request(tmp_path):
    client = FakeClient()
    kw = make(tmp_path, client)
    universe.run_batch(CS[:2], **kw)
    client.calls.clear()
    assert universe.run_batch(CS[:2], **kw)["skipped"] == 2 and client.calls == []


def test_the_batch_stops_after_several_failures_in_a_row(tmp_path):
    client = FakeClient(fail={c.cik for c in CS})
    kw = make(tmp_path, client)
    said = []
    kw["say"] = said.append
    counts = universe.run_batch(CS, max_consecutive_errors=2, **kw)
    assert counts["error"] == 2 and len(client.calls) == 2 and "stopping" in said[-1]


def test_a_success_resets_the_failure_streak(tmp_path):
    client = FakeClient(fail={CS[0].cik, CS[2].cik})
    kw = make(tmp_path, client)
    counts = universe.run_batch(CS, max_consecutive_errors=2, **kw)
    assert counts["error"] == 2 and counts["ok"] == 2 and len(client.calls) == 4   # never reached two in a row


def test_company_names_match_across_spacing_and_corporate_suffixes():
    assert universe.name_key("Exxon Mobil Corp") == universe.name_key("ExxonMobil Holdings Corp") == "exxonmobil"
    assert universe.name_key("Apple Inc.") != universe.name_key("Apple Hospitality REIT")
    assert universe.name_key(None) == ""


def test_a_ticker_that_moved_to_a_new_cik_is_found_by_company_name():
    class C:
        def tickers_json(self):
            return {"0": {"cik_str": 2115436, "ticker": "XOM", "title": "ExxonMobil Holdings Corp"}}
    assert universe._ticker_from_list(C(), "0000034088", "EXXON MOBIL CORP") == "XOM"
    assert universe._ticker_from_list(C(), "0000034088", "SOMETHING ELSE INC") is None
    assert universe._ticker_from_list(C(), "0000034088", None) is None


# ---- backfilling names ----------------------------------------------------------------------

def test_backfill_sets_missing_names_and_tickers_and_leaves_the_rest(conn, tmp_path):
    conn.execute("INSERT INTO companies (cik, ticker, name) VALUES ('0000000001', NULL, NULL), ('0000000002', 'KEEP', 'Kept Inc.'),"
                 " ('0000000003', 'HALF', NULL), ('0000000004', NULL, NULL)")
    conn.commit()
    fixed = universe.backfill_companies(conn, FakeClient(), tmp_path)
    assert [c.cik for c in fixed] == ["0000000001", "0000000003", "0000000004"]
    assert dict(conn.execute("SELECT cik, ticker FROM companies").fetchall())["0000000004"] == "XYZ"   # from the ticker list, upper-cased
    rows = dict((r[0], r[1:]) for r in conn.execute("SELECT cik, ticker, name FROM companies").fetchall())
    assert rows["0000000001"] == ("T01", "Name 0000000001")
    assert rows["0000000002"] == ("KEEP", "Kept Inc.")                       # complete rows are never touched
    assert rows["0000000003"] == ("HALF", "Name 0000000003")                 # an existing ticker is kept (COALESCE order)
    assert json.loads((tmp_path / "0000000001" / "company.json").read_text())["name"] == "Name 0000000001"


# ---- embeddings on the CPU ------------------------------------------------------------------

def test_cpu_only_embedding_asks_ollama_for_zero_gpu_layers(monkeypatch):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]] * len(seen[-1]["input"])})

    t = httpx.MockTransport(handler)
    OllamaEmbedder(transport=t, cpu_only=True).embed(["a", "b"])
    OllamaEmbedder(transport=t, cpu_only=False).embed(["a"])
    assert seen[0]["options"] == {"num_gpu": 0} and "options" not in seen[1]
    monkeypatch.setenv("OLLAMA_EMBED_CPU", "1")
    assert OllamaEmbedder(transport=t).cpu_only is True
    monkeypatch.setenv("OLLAMA_EMBED_CPU", "")
    assert OllamaEmbedder(transport=t).cpu_only is False


# ---- reparsing ------------------------------------------------------------------------------

def test_reparse_visits_every_raw_document_but_not_the_sidecars(tmp_path):
    for cik, acc in (("1", "A-1"), ("1", "A-2"), ("2", "B-1")):
        d = tmp_path / cik / acc
        d.mkdir(parents=True)
        (d / "doc.htm").write_text("x")
        (d / "doc.htm.meta.json").write_text("{}")
    (tmp_path / "1" / "company.json").write_text("{}")                      # a file at company level is not a filing
    assert [p.parent.name for p in universe.raw_filings(tmp_path)] == ["A-1", "A-2", "B-1"]


def test_reparse_counts_outcomes_and_survives_a_broken_file(tmp_path):
    for acc in ("A-1", "A-2", "A-3"):
        d = tmp_path / "1" / acc
        d.mkdir(parents=True)
        (d / "doc.htm").write_text("x")
    seen = []

    def process(path, processed_dir, *, manifest=None):
        seen.append(path.parent.name)
        if path.parent.name == "A-2":
            raise ValueError("bad html")
        status = "found" if path.parent.name == "A-1" else "not_found"
        return SimpleNamespace(item1a=SimpleNamespace(status=status), segmentation=SimpleNamespace(risks=[1, 2]) if status == "found" else None)

    lines = []
    counts = universe.reparse_all(tmp_path, tmp_path / "out", manifest=None, process=process, say=lines.append)
    assert seen == ["A-1", "A-2", "A-3"] and counts == {"found": 1, "not_required": 0, "not_found": 1, "error": 1}
    assert any("error ValueError" in l for l in lines) and any("found, 2 risks" in l for l in lines)

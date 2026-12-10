import json

import httpx
import pytest

from sec_risk_diff.config import MissingUserAgentError, sec_user_agent
from sec_risk_diff.ingest.edgar import (
    EdgarClient,
    Filing,
    UnknownTickerError,
    resolve_cik,
    select_filings,
)

TICKERS = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corp"},
}

SUBMISSIONS = {
    "cik": "320193",
    "filings": {
        "recent": {
            "accessionNumber": ["0000320193-23-000106", "0000320193-23-000077", "0000320193-22-000108", "0000320193-22-000050", "0000320193-21-000105"],
            "form": ["10-K", "10-Q", "10-K", "10-K/A", "10-K"],
            "filingDate": ["2023-11-03", "2023-08-04", "2022-10-28", "2022-12-01", "2021-10-29"],
            "reportDate": ["2023-09-30", "2023-07-01", "2022-09-24", "2022-09-24", "2021-09-25"],
            "primaryDocument": ["aapl-20230930.htm", "aapl-20230701.htm", "aapl-20220924.htm", "aapl-20220924a.htm", "aapl-20210925.htm"],
        }
    },
}


def test_resolve_cik_pads_to_ten_digits_and_ignores_case():
    assert resolve_cik(TICKERS, "aapl") == "0000320193"


def test_resolve_cik_unknown_ticker_raises():
    with pytest.raises(UnknownTickerError):
        resolve_cik(TICKERS, "NOPE")


def test_select_filings_only_exact_10k_newest_first():
    filings = select_filings(SUBMISSIONS, form="10-K", limit=2)
    assert [f.accession for f in filings] == ["0000320193-23-000106", "0000320193-22-000108"]
    # the 10-Q and the 10-K/A amendment must never be mixed in
    assert all(f.form == "10-K" for f in filings)


def test_filing_url_uses_integer_cik_and_dashless_accession():
    filing = select_filings(SUBMISSIONS, limit=1)[0]
    assert filing.url == "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm"


def _client(tmp_path, handler, **kwargs):
    return EdgarClient(
        "Test Runner test@example.com",
        raw_dir=tmp_path,
        min_interval=0,
        backoff=0,
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


def test_every_request_carries_the_configured_user_agent(tmp_path):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["user-agent"])
        return httpx.Response(200, json=TICKERS)

    client = _client(tmp_path, handler)
    assert client.ticker_to_cik("MSFT") == "0000789019"
    assert seen == ["Test Runner test@example.com"]


def test_download_stores_raw_bytes_with_checksum_and_is_cached(tmp_path):
    calls = []
    body = b"<html>filing</html>"

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=body)

    client = _client(tmp_path, handler)
    filing = Filing("0000320193", "0000320193-23-000106", "10-K", "2023-11-03", "2023-09-30", "aapl-20230930.htm")

    path = client.download(filing)
    assert path.read_bytes() == body
    meta = json.loads(path.with_name(path.name + ".meta.json").read_text())
    assert meta["bytes"] == len(body) and len(meta["sha256"]) == 64 and meta["url"] == filing.url

    assert client.download(filing) == path  # second call reuses the stored copy
    assert len(calls) == 1


def test_retries_transient_errors_then_succeeds(tmp_path):
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(503) if attempts["n"] < 3 else httpx.Response(200, json=TICKERS)

    client = _client(tmp_path, handler)
    assert client.ticker_to_cik("AAPL") == "0000320193"
    assert attempts["n"] == 3


def test_gives_up_after_the_retry_limit(tmp_path):
    client = _client(tmp_path, lambda r: httpx.Response(503), retries=2)
    with pytest.raises(httpx.HTTPStatusError):
        client.ticker_to_cik("AAPL")


def test_latest_10ks_by_cik_skips_the_ticker_lookup_and_pads_the_cik(tmp_path):
    urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, json=SUBMISSIONS)

    filings = _client(tmp_path, handler).latest_10ks(cik="320193", n=2)
    assert [f.accession for f in filings] == ["0000320193-23-000106", "0000320193-22-000108"]
    assert urls == ["https://data.sec.gov/submissions/CIK0000320193.json"]  # padded, and no company_tickers.json call


def test_latest_10ks_needs_exactly_one_of_ticker_or_cik(tmp_path):
    client = _client(tmp_path, lambda r: httpx.Response(200, json=SUBMISSIONS))
    with pytest.raises(ValueError):
        client.latest_10ks()
    with pytest.raises(ValueError):
        client.latest_10ks("AAPL", cik="320193")


def test_cli_explains_an_empty_result_in_terms_of_company_reorganisations(monkeypatch, capsys):
    """Real case: the ticker XOM now points at a new holding company that has
    no 10-K yet; the 10-Ks are under the predecessor's CIK."""
    from sec_risk_diff import cli, config

    class FakeClient:
        def __init__(self, *args, **kwargs): pass
        def latest_10ks(self, ticker=None, n=2, *, cik=None): return []
        def close(self): pass

    monkeypatch.setattr(cli, "EdgarClient", FakeClient)
    monkeypatch.setattr(config, "sec_user_agent", lambda *a, **k: "Test Runner test@example.com")
    monkeypatch.setattr(cli, "Manifest", lambda path: type("M", (), {"close": lambda self: None})())
    assert cli.main(["fetch", "XOM"]) == 1
    err = capsys.readouterr().err
    assert "No 10-K filings found for XOM" in err and "predecessor" in err and "--cik" in err
    assert cli.main(["fetch"]) == 2  # neither ticker nor --cik


def test_user_agent_is_required_and_must_look_like_contact_info(tmp_path, monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(MissingUserAgentError):
        sec_user_agent(env_file=None)

    monkeypatch.setenv("SEC_USER_AGENT", "no contact info here")
    with pytest.raises(MissingUserAgentError):
        sec_user_agent(env_file=None)

    monkeypatch.setenv("SEC_USER_AGENT", "Your Name your.email@example.com")  # the .env.example placeholder
    with pytest.raises(MissingUserAgentError):
        sec_user_agent(env_file=None)

    monkeypatch.setenv("SEC_USER_AGENT", "Jane Doe jane@company.test")
    assert sec_user_agent(env_file=None) == "Jane Doe jane@company.test"

"""Stage 1: find a company's 10-Ks on EDGAR and store the raw documents.

Endpoints used (all public, no key; verify against the SEC's current
developer docs if one stops working):
  - https://www.sec.gov/files/company_tickers.json   ticker -> CIK
  - https://data.sec.gov/submissions/CIK##########.json   filing list
  - https://www.sec.gov/Archives/edgar/data/<cik>/<accession>/<document>

Raw documents are stored untouched, with a sidecar recording where they
came from and their SHA-256, so every later stage is reproducible and every
citation can be traced back to bytes that never changed.
"""

import hashlib
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_nodash}/{accession}-index.htm"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_nodash}/{document}"


def parse_index_documents(html: str) -> list[tuple[str, str]]:
    """(document name, type) for each row of a filing's index page, e.g. ("wfc-20251231.htm", "EX-13")."""
    out = []
    for row in re.finditer(r"<tr[^>]*>(.*?)</tr>", html, re.S):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row.group(1), re.S)
        if len(cells) < 4:
            continue
        link = re.search(r'<a href="[^"]*/([^"/]+)"', cells[2])
        kind = re.sub(r"<[^>]+>|&nbsp;", " ", cells[3]).strip()
        if link and kind:
            out.append((link.group(1), kind))
    return out


class UnknownTickerError(LookupError):
    pass


@dataclass(frozen=True)
class Filing:
    cik: str  # 10 digits, zero-padded
    accession: str  # with dashes, e.g. 0000320193-23-000106
    form: str
    filing_date: str  # YYYY-MM-DD
    report_date: str  # period end, YYYY-MM-DD
    primary_document: str

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(
            cik_int=int(self.cik),
            accession_nodash=self.accession.replace("-", ""),
            document=self.primary_document,
        )


def resolve_cik(tickers_json: dict, ticker: str) -> str:
    """Ticker -> 10-digit CIK. Pure function so it can be tested offline."""
    wanted = ticker.strip().upper()
    for entry in tickers_json.values():
        if str(entry.get("ticker", "")).upper() == wanted:
            return str(entry["cik_str"]).zfill(10)
    raise UnknownTickerError(f"No company with ticker '{ticker}' in EDGAR's ticker list")


def _filings_in_block(block: dict, cik: str, form: str) -> list[Filing]:
    """Filings of exactly `form` from one columnar block of a submissions payload."""
    rows = zip(
        block["accessionNumber"],
        block["form"],
        block["filingDate"],
        block["reportDate"],
        block["primaryDocument"],
    )
    return [
        Filing(cik=cik, accession=acc, form=f, filing_date=fd, report_date=rd, primary_document=doc)
        for acc, f, fd, rd, doc in rows
        if f == form
    ]


def select_filings(submissions: dict, *, form: str = "10-K", limit: int = 2) -> list[Filing]:
    """Newest `limit` filings of exactly `form` from a submissions payload's
    `recent` block.

    Exact match on purpose: "10-K/A" (an amendment, often partial) and
    "10-K405"/"10-KT" are different documents and are not silently mixed in.
    `recent` is *not* always enough: it holds about a year for a company that
    files thousands of documents a year (JPMorgan), so a short result must be
    topped up from the older pages (see EdgarClient.latest_10ks).
    """
    cik = str(submissions["cik"]).zfill(10)
    filings = _filings_in_block(submissions["filings"]["recent"], cik, form)
    filings.sort(key=lambda x: x.filing_date, reverse=True)
    return filings[:limit]


class EdgarClient:
    """Polite EDGAR client: identifies itself, rate-limits, retries."""

    def __init__(
        self,
        user_agent: str,
        *,
        raw_dir: Path,
        min_interval: float = 0.2,  # <= 5 requests/second, under the SEC's 10/s cap
        retries: int = 3,
        backoff: float = 2.0,  # seconds before the first retry, doubling each time
        transport: httpx.BaseTransport | None = None,
    ):
        self.raw_dir = Path(raw_dir)
        self.min_interval = min_interval
        self.retries = retries
        self.backoff = backoff
        self._last_request = 0.0
        self._submissions_cache: dict[str, dict] = {}
        self._tickers_cache: dict | None = None
        self._client = httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=30.0,
            follow_redirects=True,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _get(self, url: str) -> httpx.Response:
        for attempt in range(1, self.retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
            response = self._client.get(url)
            if response.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                time.sleep(self.backoff * 2 ** (attempt - 1))
                continue
            response.raise_for_status()
            return response
        raise RuntimeError("unreachable")  # the loop always returns or raises

    def tickers_json(self) -> dict:
        """EDGAR's ticker list, fetched once per client (a batch resolves many tickers)."""
        if self._tickers_cache is None:
            self._tickers_cache = self._get(TICKERS_URL).json()
        return self._tickers_cache

    def ticker_to_cik(self, ticker: str) -> str:
        return resolve_cik(self.tickers_json(), ticker)

    def _submissions(self, cik: str) -> dict:
        """The company's submissions payload, fetched once per client."""
        if cik not in self._submissions_cache:
            self._submissions_cache[cik] = self._get(SUBMISSIONS_URL.format(cik=cik)).json()
        return self._submissions_cache[cik]

    def company_info(self, cik: str) -> dict:
        """Name and tickers as EDGAR lists them (no extra request after latest_10ks)."""
        cik = str(cik).zfill(10)
        payload = self._submissions(cik)
        return {"cik": cik, "name": payload.get("name") or None, "tickers": payload.get("tickers") or []}

    def latest_10ks(self, ticker: str | None = None, n: int = 2, *, cik: str | None = None) -> list[Filing]:
        """By ticker, or directly by CIK. A ticker resolves to the company's
        *current* record: after a holding-company reorganisation that is a
        new CIK with no 10-K history, and the older 10-Ks sit under the
        predecessor's CIK, which only `cik=` can reach."""
        if (ticker is None) == (cik is None):
            raise ValueError("give exactly one of ticker or cik")
        cik = str(cik).zfill(10) if cik is not None else self.ticker_to_cik(ticker)
        submissions = self._submissions(cik)
        filings = select_filings(submissions, form="10-K", limit=n)
        # Older filings live on separate pages, listed newest first. Every
        # filing on a page is older than everything already found, so stop as
        # soon as there are enough.
        for page in submissions["filings"].get("files", []):
            if len(filings) >= n:
                break
            block = self._get(SUBMISSIONS_PAGE_URL.format(name=page["name"])).json()
            found = _filings_in_block(block, cik, "10-K")
            found.sort(key=lambda x: x.filing_date, reverse=True)
            filings.extend(found[: n - len(filings)])
        return filings

    def download_exhibits(self, cik: str, accession: str, *, kinds: tuple[str, ...] = ("EX-13",)) -> list[Path]:
        """Fetch the exhibits of a filing whose Item 1A only points to them (an annual report, exhibit 13).

        They are stored under raw/<cik>/<accession>/exhibits/, untouched and with a sidecar like the main
        document, so a later parse can use them with no network. Returns the files now stored."""
        index = self._get(INDEX_URL.format(cik_int=int(cik), accession_nodash=accession.replace("-", ""), accession=accession)).text
        folder = self.raw_dir / cik / accession / "exhibits"
        stored = []
        for name, kind in parse_index_documents(index):
            if not any(kind == k or kind.startswith(k + ".") for k in kinds) or not name.lower().endswith((".htm", ".html")):
                continue
            path = folder / name
            if not path.exists():
                url = ARCHIVE_URL.format(cik_int=int(cik), accession_nodash=accession.replace("-", ""), document=name)
                content = self._get(url).content
                folder.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                path.with_name(name + ".meta.json").write_text(json.dumps({
                    "url": url, "accession": accession, "type": kind, "sha256": hashlib.sha256(content).hexdigest(),
                    "bytes": len(content), "fetched_at": datetime.now(timezone.utc).isoformat()}, indent=2))
            stored.append(path)
        return stored

    def raw_path(self, filing: Filing) -> Path:
        return self.raw_dir / filing.cik / filing.accession / filing.primary_document

    def download(self, filing: Filing) -> Path:
        """Fetch the primary document once; later calls reuse the stored copy."""
        path = self.raw_path(filing)
        if path.exists():
            return path
        content = self._get(filing.url).content
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        meta = {
            "url": filing.url,
            "accession": filing.accession,
            "form": filing.form,
            "filing_date": filing.filing_date,
            "report_date": filing.report_date,
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
        path.with_name(path.name + ".meta.json").write_text(json.dumps(meta, indent=2))
        return path

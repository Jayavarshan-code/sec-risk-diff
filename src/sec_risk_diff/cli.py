import argparse
import hashlib
import json
import sys
from pathlib import Path

from sec_risk_diff import config
from sec_risk_diff.embed import EmbeddingError, HashingEmbedder, OllamaEmbedder
from sec_risk_diff.index import VectorIndex
from sec_risk_diff.ingest.edgar import EdgarClient
from sec_risk_diff.pipeline import index_filing, process_filing
from sec_risk_diff.store import Manifest


def _embedder(name: str):
    return HashingEmbedder() if name == "hash" else OllamaEmbedder()


def _load_index(embedder) -> VectorIndex:
    if VectorIndex.exists(config.INDEX_DIR):
        return VectorIndex.load(config.INDEX_DIR)
    return VectorIndex(embedder.name)


def _fetch(args: argparse.Namespace) -> int:
    client = EdgarClient(config.sec_user_agent(), raw_dir=config.RAW_DIR)
    manifest = Manifest(config.MANIFEST_PATH)
    try:
        if (args.ticker is None) == (args.cik is None):
            print("error: give either a ticker or --cik", file=sys.stderr)
            return 2
        filings = client.latest_10ks(args.ticker, n=args.n, cik=args.cik)
        if not filings:
            print(
                f"No 10-K filings found for {args.ticker or args.cik}.\n"
                "If the company reorganised under a new holding company, the ticker now points at the new "
                "record, and the older 10-Ks are filed under the predecessor's CIK. Look the predecessor up "
                "on sec.gov and run: fetch --cik <predecessor CIK>",
                file=sys.stderr,
            )
            return 1
        for filing in filings:
            raw_path = client.download(filing)
            manifest.record_filing(
                accession=filing.accession, cik=filing.cik, form=filing.form, filing_date=filing.filing_date,
                report_date=filing.report_date, source_url=filing.url,
                sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(), raw_path=raw_path,
            )
            processed = process_filing(raw_path, config.PROCESSED_DIR, manifest=manifest)
            print(f"{filing.accession}  period {filing.report_date}  filed {filing.filing_date}")
            print(f"  item 1A: {processed.item1a.status} ({processed.item1a.detail})")
            _print_segmentation(processed.segmentation)
            for flag in processed.flags:
                print(f"  [{flag.severity}] {flag.code}: {flag.detail}")
            print(f"  processed: {processed.out_dir}")
    finally:
        client.close()
        manifest.close()
    return 0


def _extract(args: argparse.Namespace) -> int:
    manifest = Manifest(config.MANIFEST_PATH)
    try:
        processed = process_filing(Path(args.path), config.PROCESSED_DIR, manifest=manifest)
    finally:
        manifest.close()
    print(f"item 1A: {processed.item1a.status} ({processed.item1a.detail})")
    _print_segmentation(processed.segmentation, indent="")
    for flag in processed.flags:
        print(f"[{flag.severity}] {flag.code}: {flag.detail}")
    print(f"processed: {processed.out_dir}")
    return 0 if processed.item1a.status == "found" else 1


def _print_segmentation(segmentation, indent: str = "  ") -> None:
    if segmentation is None:
        return
    print(f"{indent}risks:    {len(segmentation.risks)} in {len(segmentation.categories)} categories "
          f"({segmentation.mode} mode, heading styles {segmentation.heading_styles or 'none'})")
    for note in segmentation.notes:
        print(f"{indent}note:     {note}")


def _risks(args: argparse.Namespace) -> int:
    matches = sorted(config.PROCESSED_DIR.glob(f"*/{args.accession}/risks.json"))
    if not matches:
        print(f"error: no risks.json for accession {args.accession}; run `fetch` or `extract` first", file=sys.stderr)
        return 2
    data = json.loads(matches[0].read_text(encoding="utf-8"))
    print(f"{len(data['risks'])} risks, {len(data['categories'])} categories, styles {data['heading_styles']}")
    for note in data["notes"]:
        print(f"note: {note}")
    current = object()
    for risk in data["risks"]:
        if risk["category"] != current:
            current = risk["category"]
            print(f"[{current}]")
        print(f"  {risk['index'] + 1:3d}. ({len(risk['body']):6d} chars) {risk['heading'][:args.width]}")
    return 0


def _index(args: argparse.Namespace) -> int:
    embedder = _embedder(args.embedder)
    manifest = Manifest(config.MANIFEST_PATH)
    try:
        index = _load_index(embedder)
        total = 0
        for row in manifest.list_filings():
            if row["item1a_status"] is None:
                continue
            out_dir = config.PROCESSED_DIR / row["cik"] / row["accession"]
            outcome = index_filing(
                out_dir, embedder=embedder, index=index, manifest=manifest,
                report_date=row["report_date"], force=args.force,
            )
            total += outcome.chunks
            print(f"{row['accession']}: {outcome.reason} ({outcome.chunks} chunks)")
        index.save(config.INDEX_DIR)
        print(f"index now holds {len(index)} chunks ({embedder.name})")
    except EmbeddingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        manifest.close()
    return 0


def _search(args: argparse.Namespace) -> int:
    embedder = _embedder(args.embedder)
    if not VectorIndex.exists(config.INDEX_DIR):
        print("error: no index yet; run `index` first", file=sys.stderr)
        return 2
    index = VectorIndex.load(config.INDEX_DIR)
    if index.embedder_name != embedder.name:
        print(f"error: index was built with '{index.embedder_name}'; pass the matching --embedder", file=sys.stderr)
        return 2
    try:
        query_vector = embedder.embed([args.query])[0]
    except EmbeddingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for hit in index.search(query_vector, k=args.k):
        text = (config.PROCESSED_DIR / hit.metadata["cik"] / hit.metadata["accession"] / "full.txt").read_text(encoding="utf-8")
        snippet = text[hit.metadata["start"]:hit.metadata["end"]][:240].replace("\n", " ")
        print(f"{hit.score:.3f}  {hit.id}  [{hit.metadata['start']}:{hit.metadata['end']}]")
        print(f"       {snippet}")
    return 0


def _status(_: argparse.Namespace) -> int:
    manifest = Manifest(config.MANIFEST_PATH)
    try:
        rows = manifest.list_filings()
    finally:
        manifest.close()
    if not rows:
        print("manifest is empty")
    for row in rows:
        flags = [f["code"] for f in json.loads(row["quality_flags"])] if row["quality_flags"] else []
        indexed = f"{row['chunk_count']} chunks via {row['embedder']}" if row["embedder"] else "not indexed"
        risks = f"{row['risk_count']} risks" if row["risk_count"] is not None else "no risks split"
        print(f"{row['cik']} {row['accession']} {row['form'] or '?'} period {row['report_date'] or '?'} "
              f"| item1A {row['item1a_status'] or 'not parsed'} | {risks} | flags {flags or 'none'} | {indexed}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sec_risk_diff")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download a company's latest 10-Ks, parse them, record lineage")
    fetch.add_argument("ticker", nargs="?", help="stock ticker, e.g. AAPL (or use --cik)")
    fetch.add_argument("--cik", help="SEC company ID, for a predecessor company a ticker no longer reaches")
    fetch.add_argument("-n", type=int, default=2, help="how many recent 10-Ks (default 2)")
    fetch.set_defaults(func=_fetch)

    extract = sub.add_parser("extract", help="parse an already-downloaded raw filing (offline)")
    extract.add_argument("path", help="path under data/raw/<cik>/<accession>/")
    extract.set_defaults(func=_extract)

    index = sub.add_parser("index", help="chunk, embed and index every parsed filing")
    index.add_argument("--embedder", choices=["ollama", "hash"], default="ollama",
                       help="ollama = real semantic model (ollama pull nomic-embed-text); hash = offline word-overlap baseline")
    index.add_argument("--force", action="store_true", help="re-embed even if unchanged")
    index.set_defaults(func=_index)

    search = sub.add_parser("search", help="query the index (sanity check that retrieval works)")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--embedder", choices=["ollama", "hash"], default="ollama")
    search.set_defaults(func=_search)

    risks = sub.add_parser("risks", help="list the individual risks found in a parsed filing, by category")
    risks.add_argument("accession")
    risks.add_argument("--width", type=int, default=100, help="how many characters of each heading to show")
    risks.set_defaults(func=_risks)

    status = sub.add_parser("status", help="show what has been ingested, parsed and indexed")
    status.set_defaults(func=_status)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except config.MissingUserAgentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

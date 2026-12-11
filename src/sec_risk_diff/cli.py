import argparse
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from sec_risk_diff import config
from sec_risk_diff.align import MATCH_MIN, UNCHANGED, UNCHANGED_MIN_RATIO, align as align_risks, summarize
from sec_risk_diff import backup as backups
from sec_risk_diff import db as database
from sec_risk_diff import load as loader
from sec_risk_diff import ask as asking
from sec_risk_diff import analysis_eval, chat as chatting, chat_store, classify
from sec_risk_diff import answer_eval
from sec_risk_diff import search as searching
from sec_risk_diff import rag_eval, rag_index, retrieve
from sec_risk_diff import report as reports
from sec_risk_diff import results
from sec_risk_diff.analyze import analyze
from sec_risk_diff.evaluate import AnswerKeyError, evaluate
from sec_risk_diff.llm import GeminiLLM, LLMError, OllamaLLM


def make_llm(args: argparse.Namespace):
    """`--model gemini-...` uses the hosted Gemini API; anything else is a local Ollama model."""
    if args.model.startswith("gemini"):
        return GeminiLLM(args.model, config.gemini_api_key())
    return OllamaLLM(args.model, config.ollama_base_url(), num_ctx=args.num_ctx)
from sec_risk_diff.segment import Risk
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
        info = client.company_info(filings[0].cik)
        company_file = config.RAW_DIR / info["cik"] / "company.json"
        company_file.parent.mkdir(parents=True, exist_ok=True)
        company_file.write_text(json.dumps(info, indent=2), encoding="utf-8")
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


def _load_risks(accession: str) -> list[Risk] | None:
    found = sorted(config.PROCESSED_DIR.glob(f"*/{accession}/risks.json"))
    if not found:
        print(f"error: no risks.json for accession {accession}; run `fetch` or `extract` first", file=sys.stderr)
        return None
    data = json.loads(found[0].read_text(encoding="utf-8"))
    return [Risk(**r) for r in data["risks"]]


def _analyze(args: argparse.Namespace) -> int:
    old_dir = next(iter(sorted(config.PROCESSED_DIR.glob(f"*/{args.old}"))), None)
    new_dir = next(iter(sorted(config.PROCESSED_DIR.glob(f"*/{args.new}"))), None)
    old = _load_risks(args.old)
    new = _load_risks(args.new)
    if old is None or new is None:
        return 2
    old_text = (old_dir / "full.txt").read_text(encoding="utf-8")
    new_text = (new_dir / "full.txt").read_text(encoding="utf-8")
    matches = align_risks(old, new)
    llm = make_llm(args)
    todo = [m for m in matches if m.label != UNCHANGED]
    print(f"{len(todo)} changed risks to analyse with {llm.name}"
          + (f" (first {args.limit})" if args.limit else ""))
    started = time.monotonic()
    out = Path(args.out) if args.out else config.DATA_DIR / "reports" / f"{args.new}_vs_{args.old}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    collected = []

    def save(complete: bool) -> None:
        out.write_text(json.dumps({"old": args.old, "new": args.new, "model": llm.name, "complete": complete,
                                   "findings": [f.to_dict() for f in collected]}, indent=2), encoding="utf-8")

    def progress(finding, done, total) -> None:
        collected.append(finding)
        save(False)  # after every risk: a stall or crash later never loses what is done
        print(f"[{done}/{total}] {finding.label} {finding.status} ({time.monotonic() - started:.0f}s) {finding.heading[:70]}", flush=True)

    try:
        findings = analyze(matches, old_filing_text=old_text, new_filing_text=new_text, llm=llm,
                           limit=args.limit, on_finding=progress)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    save(True)
    counts: dict[str, int] = {}
    for f in findings:
        counts[f.status] = counts.get(f.status, 0) + 1
    print(f"done in {time.monotonic() - started:.0f}s: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
    print(f"wrote {out}")
    return 0


def _db(args: argparse.Namespace) -> int:
    if args.action in ("backup", "restore"):
        try:
            if args.action == "backup":
                path = backups.backup(config.DATA_DIR / "backups")
                print(f"wrote {path} ({path.stat().st_size:,} bytes)")
            else:
                if not args.file or not args.into:
                    print("error: restore needs --file <dump> and --into <database name>", file=sys.stderr)
                    return 2
                backups.restore(Path(args.file), args.into, replace=args.replace)
                print(f"restored {args.file} into database '{args.into}'")
        except backups.BackupError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0
    try:
        with database.connect() as conn:
            if args.action == "migrate":
                applied = database.migrate(conn)
                print(f"applied migrations: {applied}" if applied else "schema is up to date")
            if args.action == "load":
                for res in loader.load_all(conn, config.PROCESSED_DIR, config.RAW_DIR):
                    print(f"{res.accession}: {res.action} ({res.risks} risks)")
            counts = database.table_counts(conn)
    except database.DatabaseNotConfigured as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (database.MigrationError, loader.LoadError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # connection refused, bad password, missing tables...
        print(f"error: could not use the database ({exc.__class__.__name__}); is the container running and migrated?", file=sys.stderr)
        return 2
    print("rows: " + ", ".join(f"{t} {n}" for t, n in counts.items()))
    return 0


def _rag_index(args: argparse.Namespace) -> int:
    try:
        recipes = [rag_index.parse_recipe(spec) for spec in args.recipes]
        with database.connect() as conn:
            for acc, cik in conn.execute("SELECT accession, cik FROM filings WHERE item1a_status = 'found' ORDER BY accession").fetchall():
                text = (config.PROCESSED_DIR / cik / acc / "full.txt").read_text(encoding="utf-8")
                n = rag_index.build_chunks(conn, acc, text, max_chars=args.max_chars)
                print(f"{acc}: {n} chunks")
            conn.commit()
            for spec, (embedder, header) in zip(args.recipes, recipes):
                started = time.monotonic()
                done = rag_index.embed_missing(conn, embedder, header=header)
                print(f"recipe {spec}: embedded {done} new chunks in {time.monotonic() - started:.0f}s")
            print("rows: " + ", ".join(f"{t} {n}" for t, n in database.table_counts(conn).items()))
    except (ValueError, EmbeddingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _rag_search(args: argparse.Namespace) -> int:
    embedder, header = rag_index.parse_recipe(args.recipe)
    recipe = rag_index.recipe_name(embedder, header)
    try:
        with database.connect() as conn:
            ciks = None
            if args.ticker:
                rows = conn.execute("SELECT cik FROM companies WHERE upper(ticker) = upper(%s)", (args.ticker,)).fetchall()
                if not rows:
                    print(f"error: no company with ticker {args.ticker} in the database", file=sys.stderr)
                    return 2
                ciks = [r[0] for r in rows]
            qv = embedder.embed_queries([args.query])[0]
            if args.method == "vector":
                hits = retrieve.vector_search(conn, qv, recipe, k=args.k, ciks=ciks)
            elif args.method == "keyword":
                hits = retrieve.keyword_search(conn, args.query, k=args.k, ciks=ciks)
            else:
                hits = retrieve.hybrid_search(conn, args.query, qv, recipe, k=args.k, ciks=ciks)
    except EmbeddingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for h in hits:
        print(f"{h.score:.3f}  {h.ticker or h.cik} {h.report_date}  risk {h.risk_idx + 1}  [{h.start}:{h.end}]")
        print(f"       {h.heading[:150]}")
    if not hits:
        print("no matches")
    return 0


def _rag_eval(args: argparse.Namespace) -> int:
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"]
    rows = []
    try:
        with database.connect() as conn:
            def run(label, search):
                m = rag_eval.evaluate_retrieval(questions, search)
                rows.append((label, m))

            run("keyword (no embeddings)", lambda q: retrieve.keyword_search(conn, q["question"], k=10, ciks=[q["cik"]]))
            for spec in args.recipes:
                embedder, header = rag_index.parse_recipe(spec)
                recipe = rag_index.recipe_name(embedder, header)
                vectors = dict(zip((q["id"] for q in questions), embedder.embed_queries([q["question"] for q in questions])))
                run(f"{spec} / vector", lambda q: retrieve.vector_search(conn, vectors[q["id"]], recipe, k=10, ciks=[q["cik"]]))
                run(f"{spec} / hybrid", lambda q: retrieve.hybrid_search(conn, q["question"], vectors[q["id"]], recipe, k=10, ciks=[q["cik"]]))
                for lam in args.rerank_lams if spec == args.rerank_recipe else ():
                    def reranked(q, lam=lam):
                        pool = retrieve.vector_search(conn, vectors[q["id"]], recipe, k=30, ciks=[q["cik"]])
                        found = searching.fetch_vectors(conn, [h.chunk_id for h in pool], recipe)
                        return searching.mmr(pool, found, np.asarray(vectors[q["id"]], dtype=np.float32), 10, lam)
                    run(f"{spec} / vector+mmr {lam}", reranked)
    except (ValueError, EmbeddingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{len(questions)} questions\n")
    print(f"{'setup':34} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'recall@5':>9} {'MRR':>6}  misses")
    for label, m in rows:
        print(f"{label:34} {m.hit[1]:6.2f} {m.hit[3]:6.2f} {m.hit[5]:6.2f} {m.recall_at_5:9.2f} {m.mrr:6.2f}  {len(m.misses)}")
    if args.show_misses:
        for label, m in rows:
            print(f"misses [{label}]: {', '.join(m.misses) or 'none'}")
    return 0


def _answer_eval(args: argparse.Namespace) -> int:
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    cases = key["cases"]
    if args.only:
        cases = [c for c in cases if c["id"] in args.only]
    embedder, header = rag_index.parse_recipe(args.recipe)
    recipe = rag_index.recipe_name(embedder, header)
    llm = make_llm(args)
    try:
        conn = database.connect()
    except database.DatabaseNotConfigured as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    with conn:
        searcher = searching.Searcher(conn, embedder, recipe, mode=args.mode, filing=args.filing, rerank=args.rerank)

        def new_session(ticker):
            session = chatting.ChatSession(llm, lambda q, k: [], k=args.k, history_turns=args.history, ticker=ticker, searcher=searcher)
            session.search = lambda question, k: searcher(question, k, session.ticker)
            return session

        try:
            results = answer_eval.run_cases(cases, new_session, time.monotonic)
        except EmbeddingError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    print(f"model {llm.name}, mode {args.mode}, k {args.k}, {len(cases)} cases from {args.key}\n")
    print(answer_eval.format_results(results))
    if args.out:
        Path(args.out).write_text(json.dumps([dataclasses.asdict(r) for r in results], indent=1), encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


def _chunk_sweep(args: argparse.Namespace) -> int:
    from sec_risk_diff import chunk_sweep

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"]
    settings = [tuple(int(x) for x in s.split(":")) for s in args.settings]
    embedder, header = rag_index.parse_recipe(args.recipe)
    try:
        with database.connect() as conn:
            rows = chunk_sweep.sweep(conn, questions, embedder, settings, config.PROCESSED_DIR, header=header)
    except (ValueError, EmbeddingError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{len(questions)} questions, recipe {args.recipe}; chunks are re-made in memory, the database is not changed\n")
    print(f"{'max:overlap':>12} {'chunks':>7} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'recall@5':>9} {'MRR':>6}")
    for r in rows:
        m = r.metrics
        print(f"{r.max_chars}:{r.overlap_chars:>4} {r.chunks:>7} {m.hit[1]:6.2f} {m.hit[3]:6.2f} {m.hit[5]:6.2f} {m.recall_at_5:9.2f} {m.mrr:6.2f}")
    return 0


def _import_report(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.file).read_text(encoding="utf-8"))
    try:
        with database.connect() as conn:
            run_id, created = results.save_report(conn, report)
    except results.ReportImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"run {run_id}: " + ("imported" if created else "already imported, nothing changed"))
    return 0


def _report(args: argparse.Namespace) -> int:
    try:
        with database.connect() as conn:
            run_id = args.run
            if run_id is None:
                row = conn.execute("SELECT max(id) FROM analysis_runs").fetchone()
                if row[0] is None:
                    print("error: no analysis runs in the database; run `analyze` then `import-report`", file=sys.stderr)
                    return 2
                run_id = row[0]
            data = reports.load_report(conn, run_id)
    except LookupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out_dir = Path(args.out) if args.out else config.DATA_DIR / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.format in ("md", "both"):
        path = out_dir / f"report-{run_id}.md"
        path.write_text(reports.render_markdown(data), encoding="utf-8")
        print(f"wrote {path}")
    if args.format in ("html", "both"):
        path = out_dir / f"report-{run_id}.html"
        path.write_text(reports.render_html(data), encoding="utf-8")
        print(f"wrote {path}")
    return 0


def _ask(args: argparse.Namespace) -> int:
    embedder, header = rag_index.parse_recipe(args.recipe)
    recipe = rag_index.recipe_name(embedder, header)
    llm = make_llm(args)
    try:
        with database.connect() as conn:
            ciks = None
            if args.ticker:
                ciks = [r[0] for r in conn.execute("SELECT cik FROM companies WHERE upper(ticker) = upper(%s)", (args.ticker,))]
                if not ciks:
                    print(f"error: no company with ticker {args.ticker} in the database", file=sys.stderr)
                    return 2
            searcher = searching.Searcher(conn, embedder, recipe, mode=args.mode, filing=args.filing, rerank=args.rerank)
            hits = searcher(args.question, args.k, args.ticker)
            if searcher.last_scope:
                print(f"(searched: {searcher.last_scope})")
        result = asking.answer_question(args.question, hits, llm)
    except EmbeddingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"[{result.status}] {result.answer}")
    if result.error:
        print(f"error: {result.error}")
    for c in result.claims:
        mark = (f"verified, {c.accession} characters {c.start}-{c.end}" + (f"; {c.reason}" if c.reason not in ("", "ok") else "")
                if c.verified else f"NOT VERIFIED ({c.reason})")
        print(f"  - {c.text}\n    [{c.passage}] \"{asking.format_quote(c.quote)}\" ({mark})")
    print("sources:")
    print("\n".join(asking.format_sources(result.sources)))
    return 0 if result.status in (asking.ANSWERED, asking.REFUSED) else 1


def _chat(args: argparse.Namespace) -> int:
    embedder, header = rag_index.parse_recipe(args.recipe)
    recipe = rag_index.recipe_name(embedder, header)
    llm = make_llm(args)
    try:
        conn = database.connect()
    except database.DatabaseNotConfigured as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    with conn:
        def ciks_for(ticker):
            return [r[0] for r in conn.execute("SELECT cik FROM companies WHERE upper(ticker) = upper(%s)", (ticker,))]

        def resolve(ticker: str) -> bool:
            found = bool(ciks_for(ticker))
            conn.commit()  # a read opens a transaction; do not sit in it while waiting for the user
            return found

        searcher = searching.Searcher(conn, embedder, recipe, mode=args.mode, filing=args.filing, rerank=args.rerank)
        session = chatting.ChatSession(llm, lambda q, k: [], k=args.k, history_turns=args.history, ticker=args.ticker,
                                       searcher=searcher)
        session.search = lambda question, k: searcher(question, k, session.ticker)
        if args.ticker and not resolve(args.ticker):
            print(f"error: no company with ticker {args.ticker} in the database", file=sys.stderr)
            return 2
        save = None
        if not args.no_save:
            conversation_id = chat_store.start_conversation(conn, llm.name, args.ticker)
            save = lambda index, turn: chat_store.save_turn(conn, conversation_id, index, turn)
            print(f"(saving this conversation as number {conversation_id}; use --no-save to turn that off)")
        return chatting.run_chat(session, save=save, resolve_ticker=resolve)


def _analysis_eval(args: argparse.Namespace) -> int:
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    path = next(iter(sorted(config.PROCESSED_DIR.glob(f"*/{key['new']}/full.txt"))), None)
    if path is None:
        print(f"error: filing {key['new']} is not processed", file=sys.stderr)
        return 2
    try:
        result = analysis_eval.evaluate_analysis(report, key, path.read_text(encoding="utf-8"))
    except analysis_eval.ReviewKeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{args.report} (model {report.get('model')}), scored against {args.key}")
    print(analysis_eval.format_result(result))
    return 0


def _candidate_eval(args: argparse.Namespace) -> int:
    from sec_risk_diff.analyze import build_candidates

    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    old_dir = next(iter(sorted(config.PROCESSED_DIR.glob(f"*/{key['old']}"))), None)
    new_dir = next(iter(sorted(config.PROCESSED_DIR.glob(f"*/{key['new']}"))), None)
    old, new = _load_risks(key["old"]), _load_risks(key["new"])
    if old is None or new is None:
        return 2
    old_text = (old_dir / "full.txt").read_text(encoding="utf-8")
    new_text = (new_dir / "full.txt").read_text(encoding="utf-8")
    by_new = {}
    for m in align_risks(old, new):
        if m.label != UNCHANGED and m.new is not None:
            by_new[m.new.index] = build_candidates(
                m, old_text[m.old.start:m.old.end] if m.old else "", new_text[m.new.start:m.new.end])
    try:
        result = analysis_eval.candidate_ranks(key, by_new, new_text)
    except analysis_eval.ReviewKeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(analysis_eval.format_ranks(result))
    return 0


def _classify_eval(args: argparse.Namespace) -> int:
    import numpy as np

    rows = []
    for path in sorted(Path(args.keys).glob("*.json")):
        if path.name == "rag_questions.json":
            continue
        rows += classify.load_labelled(path, config.PROCESSED_DIR, path.stem.split("_")[0])
    if args.high_only:
        rows = [r for r in rows if r["confidence"] == "high"]
    X = np.array([r["features"] for r in rows])
    y = [r["label"] for r in rows]
    groups = [r["group"] for r in rows]
    names = [r["name"] for r in rows]
    ratio = [r["char_ratio"] for r in rows]
    print(f"{len(rows)} labelled pairs ({y.count('unchanged')} unchanged, {y.count('modified')} modified) "
          f"from {len(set(groups))} companies" + (" (high-confidence only)" if args.high_only else ""))
    results = {
        "fixed rule, 98% identical": classify.fixed_rule(ratio, y, groups, names, 0.98),
        "one cutoff, re-tuned per fold": classify.evaluate_threshold_loco(ratio, y, groups, names),
        "own model (12 features)": classify.evaluate_loco(X, y, groups, names),
    }
    print("\nTested on a company the method never saw (leave-one-company-out):\n")
    print(f"{'method':32} {'held out':10} {'n':>3} {'acc':>5} {'bal.acc':>8} {'unch.prec':>10} {'unch.recall':>12}")
    fmt = lambda v: "  n/a" if v is None else f"{v:5.2f}"  # noqa: E731
    for method, per_group in results.items():
        for g, s in per_group.items():
            print(f"{method:32} {g:10} {s.n:3d} {s.accuracy:5.2f} {s.balanced_accuracy:8.2f} {fmt(s.unchanged_precision):>10} {fmt(s.unchanged_recall):>12}")
        print()
    if args.errors:
        for method, per_group in results.items():
            print(f"errors, {method}:")
            for e in per_group["all"].errors:
                print(f"  {e}")
    final = classify.train(X, y)
    print("what the model looks at (standardised weights toward 'unchanged'):")
    for name, w in final.explain()[:6]:
        print(f"  {w:+.2f}  {name}")
    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        final.save(out)
        print(f"saved {out}")
    return 0


def _align(args: argparse.Namespace) -> int:
    old = _load_risks(args.old)
    new = _load_risks(args.new)
    if old is None or new is None:
        return 2
    matches = align_risks(old, new, match_min=args.match_min)
    counts = summarize(matches)
    print(f"{len(old)} old risks, {len(new)} new risks -> "
          + ", ".join(f"{n} {label}" for label, n in counts.items()))
    for m in matches:
        if m.label == UNCHANGED and not args.all:
            continue
        old_h = m.old.heading[:args.width] if m.old else "-"
        new_h = m.new.heading[:args.width] if m.new else "-"
        print(f"{m.label:9} score {m.score:.2f} text {m.ratio:.2f} | old: {old_h}")
        print(f"{'':9} {'':23} | new: {new_h}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    old = _load_risks(key["old_accession"])
    new = _load_risks(key["new_accession"])
    if old is None or new is None:
        return 2
    matches = align_risks(old, new, match_min=args.match_min, unchanged_min_ratio=args.unchanged_ratio)
    try:
        report = evaluate(key, matches, len(old), len(new))
    except AnswerKeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"pairing: {report.pairing_correct}/{report.pairing_total} correct")
    print(f"label:   {report.label_correct}/{report.label_total} correct (unchanged vs modified, on correctly paired risks)")
    print(f"         {report.high_correct}/{report.high_total} on high-confidence key entries only")
    for d in report.disagreements:
        print(f"  {d.kind} old={d.old} new={d.new}: key says {d.expected}, got {d.got} [{d.confidence}] {d.note}")
    return 0 if not report.disagreements else 1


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

    align_cmd = sub.add_parser("align", help="match two filings' risks and label each unchanged/modified/new/removed")
    align_cmd.add_argument("old", help="accession of the earlier filing")
    align_cmd.add_argument("new", help="accession of the later filing")
    align_cmd.add_argument("--match-min", type=float, default=MATCH_MIN, help="minimum similarity to pair two risks")
    align_cmd.add_argument("--width", type=int, default=90)
    align_cmd.add_argument("--all", action="store_true", help="also list unchanged risks")
    align_cmd.set_defaults(func=_align)

    db_cmd = sub.add_parser("db", help="Postgres: migrate, load, status, backup, restore")
    db_cmd.add_argument("action", choices=["migrate", "load", "status", "backup", "restore"])
    db_cmd.add_argument("--file", help="restore: the dump file to read")
    db_cmd.add_argument("--into", help="restore: database to restore into (created if missing)")
    db_cmd.add_argument("--replace", action="store_true", help="restore: allow overwriting the live database")
    db_cmd.set_defaults(func=_db)

    ragi = sub.add_parser("rag-index", help="chunk loaded filings and embed the chunks into Postgres")
    ragi.add_argument("--recipes", nargs="+", default=["nomic+prefix+header"],
                      help="embedding recipes, e.g. nomic nomic+prefix+header hash (see rag_index.parse_recipe)")
    ragi.add_argument("--max-chars", type=int, default=2400)
    ragi.set_defaults(func=_rag_index)

    rags = sub.add_parser("rag-search", help="search the chunks (vector, keyword or hybrid)")
    rags.add_argument("query")
    rags.add_argument("-k", type=int, default=5)
    rags.add_argument("--ticker", help="limit to one company")
    rags.add_argument("--method", choices=["vector", "keyword", "hybrid"], default="hybrid")
    rags.add_argument("--recipe", default="nomic+prefix+header")
    rags.set_defaults(func=_rag_search)

    rage = sub.add_parser("rag-eval", help="score retrieval on the labelled questions, across embedding recipes")
    rage.add_argument("--questions", default="eval/rag_questions.json")
    rage.add_argument("--recipes", nargs="+", default=["hash", "hash+header", "nomic", "nomic+header", "nomic+prefix", "nomic+prefix+header"])
    rage.add_argument("--show-misses", action="store_true")
    ans = sub.add_parser("answer-eval", help="run a question set through the full pipeline and score the answers")
    ans.add_argument("--key", default="eval/answer_questions.json")
    ans.add_argument("--only", nargs="*", help="run only these case ids")
    ans.add_argument("--model", default="qwen3:8b")
    ans.add_argument("--num-ctx", type=int, default=16384)
    ans.add_argument("-k", type=int, default=4)
    ans.add_argument("--history", type=int, default=3)
    ans.add_argument("--recipe", default="nomic+prefix+header")
    ans.add_argument("--mode", choices=searching.MODES, default="vector")
    ans.add_argument("--filing", default="all")
    ans.add_argument("--rerank", action="store_true")
    ans.add_argument("--out", help="write per-case results as JSON")
    ans.set_defaults(func=_answer_eval)
    sweep = sub.add_parser("chunk-sweep", help="score retrieval at several chunk sizes without touching the database")
    sweep.add_argument("--questions", default="eval/rag_questions.json")
    sweep.add_argument("--recipe", default="nomic+prefix+header")
    sweep.add_argument("--settings", nargs="+", default=["800:100", "1200:150", "1800:200", "2400:200", "4000:200"],
                       help="max_chars:overlap_chars pairs")
    sweep.set_defaults(func=_chunk_sweep)
    rage.add_argument("--rerank-recipe", default="nomic+prefix+header", help="recipe to also score with reranking")
    rage.add_argument("--rerank-lams", nargs="*", type=float, default=[0.9, 0.7, 0.5], help="MMR relevance weights to try")
    rage.set_defaults(func=_rag_eval)

    imp = sub.add_parser("import-report", help="store an analyze report (JSON) in Postgres")
    imp.add_argument("file")
    imp.set_defaults(func=_import_report)

    rep = sub.add_parser("report", help="write a readable report for an analysis run (default: the latest)")
    rep.add_argument("run", nargs="?", type=int)
    rep.add_argument("--format", choices=["md", "html", "both"], default="both")
    rep.add_argument("--out", help="directory for the report files")
    rep.set_defaults(func=_report)

    askp = sub.add_parser("ask", help="answer a question from the filings, with verified quotes (RAG)")
    askp.add_argument("question")
    askp.add_argument("--ticker", help="limit to one company")
    askp.add_argument("-k", type=int, default=4, help="passages to give the model")
    askp.add_argument("--model", default="qwen3:8b")
    askp.add_argument("--num-ctx", type=int, default=16384, help="model context window; smaller is faster")
    askp.add_argument("--recipe", default="nomic+prefix+header")
    askp.add_argument("--mode", choices=searching.MODES, default="vector", help="vector (default; best on our questions), keyword, or hybrid")
    askp.add_argument("--filing", default="all", help="all, latest, previous, or a year such as 2025 (default: all, or what the question says)")
    askp.add_argument("--rerank", action="store_true", help="drop near-duplicate passages (off by default; did not help in our tests)")
    askp.set_defaults(func=_ask)

    ae = sub.add_parser("analysis-eval", help="score an analyze report against a hand review (quotes, claims, key changes)")
    ae.add_argument("report", help="findings JSON written by analyze")
    ae.add_argument("--key", default="eval/apple_review.json")
    ae.set_defaults(func=_analysis_eval)
    chat_cmd = sub.add_parser("chat", help="ask questions in a conversation; follow-ups work and every quote is checked")
    chat_cmd.add_argument("--ticker", help="start limited to one company (change with /ticker)")
    chat_cmd.add_argument("--model", default="qwen3:4b")
    chat_cmd.add_argument("--num-ctx", type=int, default=8192, help="model context window; the passages need about 4000 tokens")
    chat_cmd.add_argument("-k", type=int, default=4, help="passages to give the model")
    chat_cmd.add_argument("--history", type=int, default=3, help="earlier turns used to understand a follow-up (0 turns it off)")
    chat_cmd.add_argument("--recipe", default="nomic+prefix+header")
    chat_cmd.add_argument("--mode", choices=searching.MODES, default="vector", help="vector (default; best on our questions), keyword, or hybrid")
    chat_cmd.add_argument("--filing", default="all", help="all, latest, previous, or a year such as 2025 (default: all, or what the question says)")
    chat_cmd.add_argument("--rerank", action="store_true", help="drop near-duplicate passages (off by default; did not help in our tests)")
    chat_cmd.add_argument("--no-save", action="store_true", help="do not save the conversation in the database")
    chat_cmd.set_defaults(func=_chat)
    cev = sub.add_parser("candidate-eval", help="rank of each reviewed key change among the candidates shown to the model (no model needed)")
    cev.add_argument("--key", default="eval/apple_review.json")
    cev.set_defaults(func=_candidate_eval)
    ce = sub.add_parser("classify-eval", help="compare the fixed 98% rule with our own model, leave-one-company-out")
    ce.add_argument("--keys", default="eval", help="folder of answer keys")
    ce.add_argument("--high-only", action="store_true", help="use only high-confidence key entries")
    ce.add_argument("--errors", action="store_true", help="list every mistake")
    ce.add_argument("--save", help="save a model trained on all pairs to this path")
    ce.set_defaults(func=_classify_eval)

    analyze_cmd = sub.add_parser("analyze", help="explain each changed risk with a local LLM; every quote is verified against the filing")
    analyze_cmd.add_argument("old", help="accession of the earlier filing")
    analyze_cmd.add_argument("new", help="accession of the later filing")
    analyze_cmd.add_argument("--model", default="qwen3:8b", help="Ollama chat model")
    analyze_cmd.add_argument("--num-ctx", type=int, default=16384, help="model context window; smaller is faster")
    analyze_cmd.add_argument("--limit", type=int, help="only analyse the first N changed risks")
    analyze_cmd.add_argument("--out", help="where to write the findings JSON")
    analyze_cmd.set_defaults(func=_analyze)

    evaluate_cmd = sub.add_parser("evaluate", help="score alignment against a hand-labelled answer key")
    evaluate_cmd.add_argument("key", help="path to an eval/*.json answer key")
    evaluate_cmd.add_argument("--match-min", type=float, default=MATCH_MIN)
    evaluate_cmd.add_argument("--unchanged-ratio", type=float, default=UNCHANGED_MIN_RATIO)
    evaluate_cmd.set_defaults(func=_evaluate)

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

# sec-risk-diff: working summary

What changed in a company's 10-K risk factors (Item 1A) between two years, where every claim carries a quote that code has verified exists verbatim in the filing.

**Design rule:** code does everything it can do exactly. The LLM only judges *why a change matters*, and only on risks that changed. Code then checks the model's evidence. LLM temperature is 0 everywhere, so answers stay factual and repeatable; the verifier, not the temperature, is what stops invented quotes.

## Pipeline: what, why, when

| # | Stage | Module | Why it exists | When it runs |
|---|---|---|---|---|
| 1 | Acquire | `ingest/edgar.py`, `fetch`, `ingest-universe` | Get the real 10-K from EDGAR (rate-limited, User-Agent from `.env`). `ingest-universe` does many companies, resumable, with a progress log. | Once per filing |
| 2 | Store raw | `ingest/`, manifest.db | Keep the untouched HTML with a SHA-256 so every later result traces to bytes. | With fetch |
| 3 | Parse | `extract`, `reparse` | Turn HTML into canonical text `full.txt`. All offsets refer to this file. Parser version 4. | Once per filing; `reparse` redoes all offline |
| 4 | Quality gate | quality flags | Refuse to trust filings that parsed badly. | With extract |
| 5 | Segment | `risks` | Split Item 1A into individual risks (heading + body). | Once per filing |
| 6 | Load | `db load`, `backfill-companies` | Put companies, filings, risks into Postgres. Updates a filing in place when only the parser version changed. | After segmenting |
| 7 | Chunk | `chunk.py` | A risk is one chunk when it fits (max 2,400 characters), else overlapping pieces (200). Every chunk is an exact slice with offsets. | `rag-index` |
| 8 | Embed | `embed.py` (`nomic-embed-text`) | 768-dim vectors. `OLLAMA_EMBED_CPU=1` keeps the GPU idle. | `rag-index` |
| 9 | Retrieve | `retrieve.py`, `search.py` | Vector (default), keyword (Postgres full text) or hybrid (reciprocal rank fusion, k = 60). Filters by company and filing; balanced retrieval across named companies; optional MMR rerank (off) and `--expand` (widen a hit toward its whole risk). | `rag-search`, `ask`, `chat` |
| 10 | Align | `align.py` | Pair each risk with its new-year version (TF-IDF cosine, greedy, match threshold 0.35). Unchanged when text similarity is at least 98.5%. Pure code. | `align` |
| 11 | Analyse | `analyze.py` | Code picks the changed candidates; the model picks ids and types and says why they matter, with quotes. | `analyze` |
| 12 | Verify | `verify.py` | Reject any quote not found verbatim inside the cited risk. | Every claim |
| 13 | Report | `import-report`, `report` | Findings and evidence in Postgres; Markdown/HTML, "needs review" first. | After analyse |
| 14 | Ask / chat / agent | `ask.py`, `chat.py`, `agent/` | Questions over filings; each quote verified against its cited passage, re-attributed when it is in another retrieved passage. Multi-turn chat keeps history in Postgres. | On demand |

Supporting: `backup.py`, `classify.py` + `features.py` (own model), `evaluate.py`, `rag_eval.py`, `chunk_sweep.py`, `answer_eval.py`, `synth_questions.py` (measurement).

## Storage

- **Files** (`data/`, gitignored): raw HTML, `full.txt`, `risks.json`, `company.json`.
- **SQLite** `manifest.db`: lineage.
- **Postgres 16 + pgvector** (Docker, port 5443): companies, filings, risks, chunks (+ full-text column), embeddings (HNSW cosine), analysis runs, alignments, findings, evidence, chat history. CHECK constraints enforce that verified evidence has offsets.
- **Loaded now:** 61 companies, 118 filings, 3,128 risks, 5,219 chunks. See [DATA_COVERAGE.md](DATA_COVERAGE.md).

## Measured results (one labeller throughout; see caveats)

**Alignment vs hand-labelled keys:** Apple pairing 28/28, label 27/27; Microsoft 24/26 and 20/22; JPMorgan 44/44 and 39/41; Exxon 24/24 and 22/24. "Unchanged" threshold 0.985 gets 87/91 labelled pairs (0.98 got 84/91). Details and remaining misses in [DATA_COVERAGE.md](DATA_COVERAGE.md).

**Analysis** (`qwen3:4b`, code-picked candidates; [ANALYSIS_QUALITY.md](ANALYSIS_QUALITY.md)): Apple 21/21 analyses verified, quotes 61/61, claims 49/49, key changes found 13/15 (87%), "new risk" mislabels 2/20. Microsoft 17/17, quotes 47/47, claims 40/40, key changes 11/13 (85%), mislabels 2/14. Every quote is checked by code; a real quote used for a wrong conclusion is not caught by the verifier.

**Retrieval** ([RAG_QUALITY.md](RAG_QUALITY.md)): on 103 paraphrased questions across 57 companies, `nomic+prefix+header` vector gets hit@1 0.83 (0.75-0.89), hybrid 0.72, keyword 0.55; on 351 generated sentences the order reverses (hybrid 0.65, keyword 0.66, vector 0.59). The default is therefore `auto`: a question phrased as a question goes to vector, a statement or keywords to hybrid, keyword if the embedder is down. MMR rerank gives no gain. Chunk size 2,400:200 is kept: smaller sizes are not clearly better on 351 questions (ranges include zero), 4,000 is clearly worse.

**Answers** (`answer-eval`, 16 cases, `qwen3:8b`): plain pipeline and agent both pass 9-10 of 16, with 14-15 of 18-19 quotes verified. The agent did not beat plain `ask`; it helps on the multi-company comparison. A bug found by this run (a question about a company we do not hold was answered from other companies' filings) is fixed in code, not yet re-run with a model.

**Latency** (warm, Colab T4, `qwen3:8b`): about 9 s per question (tunnel 1.9 s, embedding 0.6 s, pgvector 0.06 s, model 6.1 s).

**Own model:** logistic regression, 12 features, leave-one-company-out on 91 pairs; it did not beat the simple rule at the time (0.85 vs 0.92 at the old 98% threshold). Not wired into `align`.

**Tests:** 619 passed, offline. The verifier, loader, retrieval fusion, report, ask and the agent were checked by deliberately breaking the code and confirming a test fails.

## Known problems

- **Parsing:** Intel segments poorly and is flagged. General Electric and Wells Fargo now parse (GE through a run-in heading rule, Wells Fargo by reading its annual-report exhibit with `fetch-exhibits`); both need `rag-index` on the GPU for their newest chunks.
- **Short additions inside long risks labelled "unchanged":** `judge.py` (model says whether an edit is substantive, code verifies its quote at a real edit) is built and unit-tested, but not measured: it needs about 30 hand-labelled pairs and the GPU. The agent works around the problem by excerpting the two most-edited "unchanged" risks.
- **Answer failures not diagnosed with a model:** `latest-msft` (refused though answerable), `aapl-notice`, `aapl-tariffs`, `multi-regulation`, the multi-turn follow-up rewrite.
- **Evaluation limits:** all keys and the 73 paraphrased questions were written by one labeller (the paraphrased set's gold is correct by construction, so similar risks of one company can mark a right hit wrong); the auto-mode rule separates the two question sets by construction and has not been checked on real users' queries; the chunk-size sweep on the 103 questions failed on a tunnel timeout.
- Only the primary document (and, for pointer filings, exhibit 13) is fetched; 10-Q, 20-F, 8-K are not supported.

## The agent (LangGraph)

Built: `python -m sec_risk_diff agent`. A fixed graph (route, retrieve or changes, answer, verify, repair) where rules route, code retrieves and verifies, and the model only writes and repairs the answer. Handles lookups, cross-company questions, "what changed" for up to 3 companies, "which filings", and asks which company when a change question names none. Details, limits and what was and was not checked: [AGENT.md](AGENT.md).

**Since built:** `auto` search mode, quotes taken from a risk's title verified at the title's offset, and a refusal for companies we do not hold. **Not yet done:** the router is rules only; the agent has no answer cache.

## Status and next

The 10-K project is wrapped. What a continuation would do, in order: (1) on the GPU, `rag-index` for Wells Fargo and GE, `answer-eval` to confirm the unknown-company fix, then diagnose the open answer failures; (2) hand-label about 30 near-identical pairs (`judge-candidates`) and measure the judge; (3) 10-Q support (design agreed: content kind full/delta/none, threads); (4) a company-wide change overview computed from the alignments.

# sec-risk-diff: working summary

What changed in a company's 10-K risk factors (Item 1A) between two years, where every claim carries a quote that code has verified exists verbatim in the filing.

**Design rule:** code does everything it can do exactly. The LLM only judges *why a change matters*, and only on risks that changed. Code then checks the model's evidence.

## Pipeline: what, why, when

| # | Stage | Module | Why it exists | When it runs |
|---|---|---|---|---|
| 1 | Acquire | `ingest/edgar.py`, `fetch` | Get the real 10-K from EDGAR (rate-limited, User-Agent from `.env`). | Once per filing |
| 2 | Store raw | `ingest/`, manifest.db | Keep the untouched HTML with a SHA-256 so every later result traces to bytes. | With fetch |
| 3 | Parse | `extract` | Turn HTML into canonical text `full.txt`. All offsets everywhere refer to this file. | Once per filing |
| 4 | Quality gate | quality flags | Refuse to trust filings that parsed badly (e.g. Exxon). | With extract |
| 5 | Segment | `risks` | Split Item 1A into individual risks (heading + body). | Once per filing |
| 6 | Load | `db load` | Put filings, risks into Postgres so they can be queried and joined. | After segmenting |
| 7 | Chunk | `chunk.py` | Risks are split into ≤2,400-char overlapping pieces with exact offsets so embeddings stay focused. | `rag-index` |
| 8 | Embed | `embed.py` (`nomic-embed-text`) | Turn chunks into 768-dim vectors for meaning-based search. | `rag-index` |
| 9 | Retrieve | `retrieve.py` | Vector, keyword, or hybrid (RRF) search over pgvector/Postgres FTS. | `rag-search`, `ask` |
| 10 | Align | `align.py` | Pair each risk in the old year with its new-year version (TF-IDF cosine, greedy). Label unchanged / modified / new / removed. Pure code, no LLM. | `align` |
| 11 | Analyse | `analyze.py` (`qwen3:8b` via Ollama) | For changed risks only, say what changed and why it matters, with quotes. | `analyze` |
| 12 | Verify | `verify.py` | Reject any quote not found verbatim inside the cited risk. Whitespace/quote-style tolerant; case and paraphrase are not. | Every claim |
| 13 | Report | `import-report`, `report` | Store findings and evidence; render Markdown/HTML, "needs review" first. | After analyse |
| 14 | Ask | `ask.py` | Question answering over filings; each claim's quote verified against its cited passage. Refuses when nothing is retrieved. | On demand |

Supporting: `backup.py` (pg_dump / pg_restore, refuses to overwrite the live DB without `--replace`), `classify.py` + `features.py` (own model, below), `evaluate.py` / `rag_eval.py` (measurement).

## Storage

- **Files** (`data/`, gitignored): raw HTML, `full.txt`, `risks.json`, `company.json`.
- **SQLite** `manifest.db`: lineage.
- **Postgres 16 + pgvector** (Docker, port 5443): companies, filings, risks, chunks (+ full-text column), embeddings (HNSW cosine), analysis runs, alignments, findings, evidence. CHECK constraints enforce that verified evidence has offsets and unverified has none.

## Measured results (honest)

**Alignment vs hand-labelled keys** (one labeller, not independently reviewed):

| Company | Pairing | Label |
|---|---|---|
| Apple | 28/28 | 25/27 |
| Microsoft | 24/26 | 19/22 |
| JPMorgan | 44/44 | 39/41 |

The 98%-identical rule misses short factual additions (e.g. "Ukraine" → "Ukraine and the Middle East") and over-flags cosmetic modal rewording.

**Retrieval** (30 questions, company-filtered): keyword hit@1 0.80; hashing embedder 0.60 vector; `nomic-embed-text` 0.93–0.97 hit@1, hit@5 1.00. Real embeddings clearly beat word overlap. Differences between nomic variants (prefix, header, hybrid) are 1–2 questions of 30, i.e. noise. The question set is easy (heading-level gold, company-filtered); a harder set is needed.

**Own model** (logistic regression in NumPy, 12 explainable features, leave-one-company-out, 91 pairs: 14 unchanged / 77 modified): accuracy 0.85 vs **0.92 for the untuned 98% rule**. The learned model does **not** beat the simple rule. Likely cause: only 14 "unchanged" examples. It is not wired into `align`.

**Tests:** 303 passed (includes mutation-tested verifier, loader, retrieval fusion, report, ask).

## Not yet done / known problems

- The full Apple analysis (21 changed risks) has **not** completed with the real model. Only one real finding exists (Apple risk 0, verified, summary vague). `qwen3:8b` summary quality is unmeasured. Earlier runs took hours (unbounded generation + CPU contention); now capped (`num_predict` 900, 300 s timeout) with per-risk progress and partial saves.
- Microsoft page footers ("22 Item 1A") leak into risk text, causing small false differences.
- Exxon segmentation is wrong (flagged by the quality gate).
- Segmentation accuracy across companies is unmeasured beyond the three keyed pairs.

## Next: the agent (LangChain / LangGraph)

Goal: a conversational agent that answers questions like "What new risks did Apple add this year, and how did tariff language change?" by choosing tools, not by a fixed script.

**Be honest about the starting point:** the system is plain Python functions. Wrapping them as tools is thin and low-risk; the value of LangGraph is the control flow (routing, retry on failed verification, state), not the wrapping.

**Tools** (thin wrappers over existing functions):
- `search_filings(query, ticker, year, k)` → `hybrid_search` / `vector_search`
- `get_risk(accession, risk_index)` → risk text and offsets from Postgres
- `compare_years(ticker, old, new)` → alignment + stored findings
- `verify_quote(quote, accession, risk_index)` → `verify_quote`

**LangGraph graph:** `route → retrieve → (compare | answer) → verify → respond`, with a loop from `verify` back to `answer` (max 2 retries) when any quote fails. State carries the question, retrieved hits, draft claims, and verification results. A claim that never verifies is dropped or flagged, never presented as fact.

**LangChain's role:** a retriever over pgvector and the chat-model wrapper (Ollama `qwen3:8b` first; a Claude API backend only if a key is supplied).

**Rules the agent must keep:** the verifier is the gate (no unverified claim reaches the answer as fact); refuse when retrieval is empty; the agent's answers are evaluated on a fixed question set before anyone trusts it.

**Suggested order:** (1) finish and judge the Apple analysis; (2) build a harder retrieval question set; (3) tools + single-step graph; (4) add the verify/retry loop; (5) evaluate agent answers vs the existing `ask` baseline.

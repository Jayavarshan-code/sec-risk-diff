# sec-risk-diff

What changed in a company's 10-K risk factors between two years, with every
claim backed by a verbatim quote from the filing.

**Status:** ingestion, preprocessing, **risk segmentation**, **year-over-year
alignment**, **quote verification** and **LLM analysis** are built. Segmentation
has been run on real filings from 8 companies; alignment is scored against a
hand-labelled Apple FY2025 to FY2026 answer key. The report is not started.
190 tests, all offline (the model is faked in tests).

## Pipeline

```
1 Acquire   EDGAR -> latest 10-Ks, polite client (identified, rate-limited, retried)      done
2 Store     raw bytes untouched + SHA-256 + source URL; lineage in the manifest            done
3 Parse     HTML -> canonical clean text (style kept per line) -> locate Item 1A           done
4 Validate  quality gate: encoding damage, truncated docs, section/segmentation sanity     done
5 Segment   Item 1A -> individual risks, categories, offsets, using the HTML's styling     done
6 Chunk     paragraph-aware, overlapping, exact character offsets                          done
7 Embed     Ollama model (semantic) or hashing baseline (offline)                          done
8 Index     in-memory cosine index with metadata filters, saved to disk                    done
9 Align     match each risk to last year's; label unchanged / modified / new / removed    done
10 Analyse  local LLM explains each changed risk and cites quotes                          done
11 Verify   code checks every quote exists verbatim in the cited risk, with exact offsets   done
12 Report   readable year-over-year report                                                  todo
```

Design rule: code does everything it can do exactly. The LLM only does
judgment, and only on risks that changed.

## Segmentation results on real filings

| Company | Risks | Categories | Flags |
|---|---|---|---|
| Apple FY2026 / FY2025 | 28 / 27 | 5 / 5 | none |
| Microsoft | 26 | 7 | none |
| JPMorgan | 43 | 12 | none |
| Coca-Cola | 42 | 7 | none |
| Tesla | 40 | 4 | none |
| Walmart | 24 | 4 | none |
| Nvidia | 24 | 4 | `RISK_VERY_LARGE`: one 26,594-char risk, probably genuinely one long factor, needs a human look |
| Exxon (FY2025 / FY2024) | 8 / 8 | 0 | `RISK_HEADINGS_SHORT`: format not suited, see limits |

Counts are what the segmenter found, **not** verified against a hand-labelled
answer key. I read the headings, categories and sizes for each and they look
right, but precision and recall are still unmeasured. That is the next job.

## What real filings taught us

Synthetic fixtures passed every time; real filings found things they could not.

- **Page footers inside the risk text** (`Apple Inc. | 2026 Form 10-K | 7`).
  They would pollute every chunk and, as the page number changes yearly,
  show up as false "modified" risks. Removed by `strip_page_furniture`.
- **The same style means different things in different filings.** Apple:
  bold italic = a risk, bold = a category. Microsoft: bold = a risk,
  bold italic = a sub-section *of* a risk. A rule keyed on style alone was
  right for one and wrong for the other. What stays constant is the *form*:
  a risk heading is a full sentence ("... could adversely affect ..."); a
  category or sub-section label is a short phrase with no closing
  punctuation. Segmentation is built on that.
- **Microsoft starts many risks with a bold sentence inside a normal
  paragraph**, sometimes with the closing period *not* bold. Handled.
- **JPMorgan repeats a "Part I" running header on every page**, and uses one
  style for both categories and risks. A repeated label is dropped as page
  furniture; a short label above a risk heading is a category.
- **Microsoft's categories are plain ALL-CAPS lines with no bold at all.**
- **A ticker points at the company's *current* record.** `XOM` now resolves
  to a holding company formed in 2026 with no 10-K yet; the 10-Ks are under
  the predecessor's CIK. `fetch --cik 0000034088` reaches them.
- **EDGAR's "recent filings" list is not always enough.** For JPMorgan it
  holds 26,395 rows but only about a year, so last year's 10-K was missing and
  `fetch` quietly returned one filing. Older filings sit on separate pages;
  `latest_10ks` now walks them newest-first and stops as soon as it has enough.
- **Quality flags caught what unit tests did not:** an oversized risk
  (Microsoft, before the fix; now Nvidia) and topic-label headings (Exxon).

Each of these is now a regression test, and each rule was mutation-tested
(break the rule, confirm a test fails).

## Setup

```
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
copy .env.example .env      # put YOUR name and email in SEC_USER_AGENT
ollama pull nomic-embed-text   # only for real (semantic) embeddings
```

The SEC requires automated clients to identify themselves. The code refuses
to run `fetch` without a real-looking `SEC_USER_AGENT` and never fills one in.

## Use

```
python -m sec_risk_diff fetch <TICKER> -n 2        # download, parse, segment, quality-check, record lineage
python -m sec_risk_diff fetch --cik <CIK> -n 2     # same, for a predecessor company a ticker no longer reaches
python -m sec_risk_diff extract <raw-path>         # re-parse a stored filing, offline
python -m sec_risk_diff risks <accession>          # list the risks found, by category
python -m sec_risk_diff index [--embedder hash]    # chunk + embed + index (hash = offline baseline)
python -m sec_risk_diff search "ransomware" -k 3   # sanity-check retrieval
python -m sec_risk_diff status                     # what is ingested, parsed, segmented, flagged, indexed
python -m sec_risk_diff align <old> <new>          # label each risk unchanged/modified/new/removed (no LLM)
python -m sec_risk_diff evaluate eval/apple_fy2025_fy2026.json   # score alignment against the answer key
python -m sec_risk_diff analyze <old> <new> [--limit N]          # local LLM + verified quotes -> data/reports/
python -m sec_risk_diff ingest-universe --tickers-file universe/batch1.txt   # many companies, resumable (--all --limit N --offset M)
python -m sec_risk_diff reparse                    # parse every downloaded filing again, offline
python -m sec_risk_diff backfill-companies         # fill missing company names and tickers from EDGAR
python -m sec_risk_diff db load                    # put companies, filings, risks into Postgres
python -m sec_risk_diff rag-index                  # chunk + embed (OLLAMA_EMBED_CPU=1 keeps the GPU idle)
python -m sec_risk_diff chat                       # multi-turn chat over the filings (--mode, --filing, --expand)
python -m sec_risk_diff ask "..." --ticker AAPL    # one question, quotes verified
python -m sec_risk_diff rag-eval / chunk-sweep / answer-eval / rag-synth   # measure retrieval, chunk size, answers; make questions
python -m sec_risk_diff agent                      # the LangGraph agent: routes, retrieves, verifies, repairs (--once "question")
python -m pytest                                   # 600 tests, offline
```

## Align, verify, analyse

**Alignment (`align.py`)** is pure code. It scores every old/new risk pair by
TF-IDF word overlap, pairs them one-to-one best-first above a 0.35 cutoff, and
calls a pair `unchanged` if the normalised text is at least 98% identical,
otherwise `modified`. It cannot tell a cosmetic edit from a dropped fact, and it
cannot match a risk that was reworded beyond recognition; those are the limits
of word overlap.

**Evaluation (`evaluate.py`, `eval/`)** scores alignment against a hand-labelled
key. On Apple FY2025 to FY2026 (28 risk decisions, one labeller):
pairing 28/28, unchanged-vs-modified 25/27. The two misses sit just above the
98% cutoff: one drops a fact ("typically up to 150 days"), one adds three list
items. Do not tune the cutoff on this one pair; more labelled pairs are needed.

**Verification (`verify.py`)** is what makes a claim count. A quote is verified
only if the same words, in the same order and case, are found inside the risk
it is attributed to. Whitespace, curly-versus-straight quotes and dash styles
are ignored; case, ellipses and paraphrase are not. A verified quote comes with
an exact character span into `full.txt`.

**Analysis (`analyze.py`, `llm.py`)** sends only changed risks to a model, with
the exact inserted and deleted passages found by code. Each finding records
the model that produced it and is `verified` only if every quote verified;
otherwise it is `partial`, `unverified` or `error`, and is kept but flagged.
There is deliberately no mock model in the product. Tests script their own
fakes, including ones that lie.

## Data layout

```
data/raw/<cik>/<accession>/<doc>.htm          untouched original + .meta.json (URL, SHA-256, time)
data/processed/<cik>/<accession>/full.txt     canonical text; ALL offsets refer to this file
data/processed/<cik>/<accession>/item1a.txt   the risk-factors section (only if found)
data/processed/<cik>/<accession>/risks.json   the individual risks, categories, offsets, mode, notes
data/processed/<cik>/<accession>/item1a.json  status, offsets, quality flags, hashes, parser version
data/manifest.db                              lineage: filings, parses, segmentations, what was embedded
data/index/                                   vectors.npy + meta.json
```

Re-running is safe: parsing is deterministic, and embedding is skipped when
the manifest shows the same text was already embedded with the same model.

## How segmentation works (`segment.py`)

- **Sentence mode (normal).** The risk level is the style whose headings are
  most often full sentences. A heading sentence in that style starts a risk.
  A short label directly above a risk heading is a category; a label above
  body text is a sub-heading and stays in the body. A bold lead-in sentence
  inside a paragraph is a risk heading. A label repeated 3+ times is a
  running header and is dropped. ALL-CAPS short lines count as labels.
- **Structural mode (fallback)** when a filing has fewer than 3 heading
  sentences: a heading followed by body is a risk, a heading followed by a
  heading is a category.
- Every risk carries offsets into `full.txt`, so a quote can be located and
  verified. Every line of the section is accounted for exactly once (checked
  on the real Apple filings: 122 of 122 and 106 of 106 lines).

## Quality flags

`error` blocks indexing; `warn` and `info` do not.

| Flag | Severity | Meaning |
|---|---|---|
| `ITEM_1A_NOT_FOUND` | error | heading or end boundary not located; reason recorded |
| `ENCODING_SUSPECT` | error | more than 0.1% mis-decoded characters |
| `ITEM_1A_NOT_REQUIRED` | info | filing says risk factors are not required (small companies) |
| `SEGMENTED_STRUCTURALLY` | info | fewer than 3 heading sentences; roles inferred from layout only |
| `FULL_TEXT_SHORT` | warn | document much shorter than a real 10-K |
| `ITEM_1A_SHORT` / `ITEM_1A_LARGE_SHARE` | warn | section suspiciously small / most of the document |
| `RISKS_NONE` / `RISKS_FEW` | warn | no / fewer than 5 risks detected |
| `RISK_HEADINGS_SHORT` | warn | median heading under 45 chars: topic labels, not risk statements |
| `RISK_VERY_LARGE` | warn | a single risk over 20,000 chars: a heading may have been missed |
| `RISK_EMPTY_BODY`, `RISK_STYLES_MIXED`, `CATEGORY_LOOKS_LIKE_RISK` | warn | structural oddities |

Thresholds are heuristics (`QualityThresholds`); expect to tune them. A filing
with no risks still gets its text indexed, but the alignment stage must refuse
a filing that has no `risks.json`.

## Known limits

- **Loaded: 61 companies; parsed: 114 of 118 filings.** General Electric and
  Wells Fargo are not parsed (Wells Fargo's risk factors are in an exhibit).
  Intel segments poorly and is flagged. See
  [docs/DATA_COVERAGE.md](docs/DATA_COVERAGE.md) for the full list.
- **Hand-labelled alignment keys exist for 4 companies** (Apple, Microsoft,
  JPMorgan, Exxon), all written by one labeller. The other companies are
  checked only by counts that look sensible. Assume the next company will
  break at least one assumption.
- Exxon-style bold run-in labels are now segmented (8 to 24 risks), but only
  when the standard rules find fewer than 8 risks.
- Risk headings are assumed to be sentences. A filer that writes headings
  without closing punctuation falls back to structural mode.
- A ticker resolves to the company's current record; after a reorganisation
  older 10-Ks need `--cik` of the predecessor (the message explains this).
- Item 1A is located by heading text; risk factors incorporated by reference
  from an exhibit come back as `not_found` with a reason, never a guess.
- Page-footer removal assumes the page number is at the start or end of a
  short line and climbs by about one. Footers without a number are not
  removed. Five or more short identical lines with a climbing edge number
  ("Step 1" ... "Step 5") would be removed by mistake.
- Only the primary filing document is fetched (no exhibits; no 10-Q, 20-F or 8-K).
- The hashing embedder measures word overlap, not meaning; it cannot match a
  risk reworded between years. Use a real embedder for alignment.
- The vector index is brute-force cosine in memory: right for thousands of
  vectors, wrong for millions.
- Chunking/embedding/indexing now runs on real filings (see PROJECT_SUMMARY).

## Database, RAG, report, ask

See [docs/PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md) for the full pipeline (also [docs/AGENT.md](docs/AGENT.md), [docs/DATA_COVERAGE.md](docs/DATA_COVERAGE.md), [docs/RAG_QUALITY.md](docs/RAG_QUALITY.md), [docs/ANALYSIS_QUALITY.md](docs/ANALYSIS_QUALITY.md)), commands (`db`, `rag-index`, `rag-search`, `rag-eval`, `import-report`, `report`, `ask`, `classify-eval`), measured results, known problems and the LangGraph agent plan. Requires Postgres with pgvector (`DATABASE_URL` in `.env`).

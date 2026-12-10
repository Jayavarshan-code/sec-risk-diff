# sec-risk-diff

What changed in a company's 10-K risk factors between two years, with every
claim backed by a verbatim quote from the filing.

**Status:** ingestion and preprocessing are built and have been run on two
real filings (Apple's last two 10-Ks): Item 1A was found and extracted
correctly in both. Segmenting risks, aligning years, LLM analysis,
verification and the report are not started. 77 tests, all offline.

## What the first real filings taught us

Synthetic fixtures passed; real filings found things they could not:

- **Page footers inside the risk text** (`Apple Inc. | 2026 Form 10-K | 7`,
  12-15 per section). They would have polluted every chunk and, because the
  page number changes yearly, shown up as false "modified" risks. Fixed by
  `strip_page_furniture`; removal was checked line by line against the real
  filings (only footers and the `<title>` line went).
- **The document `<title>` leaked into the first line** of the text. Removed.
- **Risk headings are styled, not marked up.** Apple's category headings
  are bold; individual risk headings are bold italic, set on a `<span>`. The
  plain-text conversion discards that, so **segmentation must read style
  from the HTML**, not guess from the text. This is the next design step.
- The 2026 risk section is about 27% longer than 2025's (86k vs 68k chars),
  which is the kind of change this tool exists to explain.

## Pipeline

```
1 Acquire   EDGAR -> latest 10-Ks, polite client (identified, rate-limited, retried)      done
2 Store     raw bytes untouched + SHA-256 + source URL; lineage in the manifest            done
3 Parse     HTML -> canonical clean text -> locate Item 1A (never fails silently)          done
4 Validate  quality gate: encoding damage, truncated docs, wrong section size              done
5 Segment   Item 1A -> individual risks (needs real filings to tune)                       todo
6 Chunk     paragraph-aware, overlapping, exact character offsets                          done
7 Embed     Ollama model (semantic) or hashing baseline (offline)                          done
8 Index     in-memory cosine index with metadata filters, saved to disk                    done
-- the engine: align years -> LLM on changed risks -> verify quotes -> report --           todo
```

Design rule: code does everything it can do exactly. The LLM only does
judgment, and only on risks that changed.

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
python -m sec_risk_diff fetch <TICKER> -n 2        # download, parse, quality-check, record lineage
python -m sec_risk_diff extract <raw-path>         # re-parse a stored/hand-placed filing, offline
python -m sec_risk_diff index [--embedder hash]    # chunk + embed + index (hash = offline baseline)
python -m sec_risk_diff search "ransomware" -k 3   # sanity-check retrieval
python -m sec_risk_diff status                     # what is ingested, parsed, flagged, indexed
python -m pytest                                   # 62 tests, offline
```

## Data layout

```
data/raw/<cik>/<accession>/<doc>.htm          untouched original + .meta.json (URL, SHA-256, time)
data/processed/<cik>/<accession>/full.txt     canonical text; ALL offsets refer to this file
data/processed/<cik>/<accession>/item1a.txt   the risk-factors section (only if found)
data/processed/<cik>/<accession>/item1a.json  status, offsets, quality flags, hashes, parser version
data/manifest.db                              lineage: filings, parses, what was embedded and with what
data/index/                                   vectors.npy + meta.json
```

Re-running is safe: parsing is deterministic, and embedding is skipped when
the manifest shows the same text was already embedded with the same model.

## Quality flags

`error` blocks indexing; `warn` and `info` do not.

| Flag | Severity | Meaning |
|---|---|---|
| `ITEM_1A_NOT_FOUND` | error | heading or end boundary not located; reason recorded |
| `ENCODING_SUSPECT` | error | more than 0.1% mis-decoded characters |
| `ITEM_1A_NOT_REQUIRED` | info | filing says risk factors are not required (small companies) |
| `FULL_TEXT_SHORT` | warn | document much shorter than a real 10-K |
| `ITEM_1A_SHORT` | warn | section suspiciously small |
| `ITEM_1A_LARGE_SHARE` | warn | section is most of the document (end boundary missed?) |

Thresholds are heuristics set before seeing real data (`QualityThresholds`).
Expect to tune them.

## Known limits

- Page-footer removal assumes the page number is at the start or end of a
  short repeating line and climbs by about one. Footers without a number,
  and repeated headers like "Table of Contents", are not removed. Five or
  more short identical lines with a climbing edge number (e.g. "Step 1"
  ... "Step 5") would be removed by mistake.
- Verified on one company's filings so far. Other issuers format differently.
- Item 1A is located by heading text; unusual formatting or risk factors
  incorporated by reference from an exhibit come back as `not_found` with a
  reason, never a guess.
- Only the primary filing document is fetched.
- The hashing embedder measures word overlap, not meaning; it cannot match a
  risk that was reworded between years. Use a real embedder for alignment.
- The vector index is brute-force cosine in memory: right for thousands of
  vectors, wrong for millions.
- Not yet checked: duplicate filings (same hash under two accessions) and
  near-duplicate boilerplate chunks.

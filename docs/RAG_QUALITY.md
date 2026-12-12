# RAG quality: what we measured and what we chose

Retrieval is scored on 30 questions (`eval/rag_questions.json`) with known gold risks, using
`rag-eval`, `chunk-sweep` and `answer-eval`. The question set was written by one reviewer.

## What the pipeline does

1. **Chunk** by whole risk (max 2400 characters, 200 overlap for long risks). Every chunk is an exact slice of the filing with offsets.
2. **Embed** with `nomic-embed-text` (768 dimensions) in pgvector. Recipe `nomic+prefix+header`: task prefixes plus a context header (company, period, category, risk heading) that is embedded but never stored as evidence.
3. **Search** in one of three modes. Vector is the default.
4. **Answer** with a model that must give an exact quote per claim; code verifies each quote against the passage it cites. If the quote is not there but sits word for word in another retrieved passage, it is verified there and the slip is shown ("cited [1] but the quote is in [3]"). Altered quotes stay unverified.

## Search mode (`rag-eval`, hit@k = right risk in the top k)

| Setup | hit@1 | hit@3 | recall@5 | MRR |
|---|---|---|---|---|
| keyword only | 0.80 | 0.83 | 0.83 | 0.83 |
| hash embedder, vector | 0.60 | 0.67 | 0.69 | 0.68 |
| hash embedder, hybrid | 0.73 | 0.87 | 0.79 | 0.81 |
| nomic+prefix+header, **vector** | **0.97** | **1.00** | 0.98 | **0.98** |
| nomic+prefix+header, hybrid (RRF) | 0.93 | 0.97 | 0.98 | 0.95 |

**Decision:** vector is the default. Hybrid helps a weak embedder a lot but does not beat nomic vector search here; the 0.93 against 0.97 is one question out of 30, so it is noise, not a proven loss. Hybrid stays available (`--mode hybrid`) for questions that hinge on an exact term. We have not measured such questions separately.

## Search mode on more questions (103 paraphrased, 351 generated)

The 30-question set above is small. Two larger sets show that the best mode depends on how the question is phrased.

| Set | vector | hybrid | keyword |
|---|---|---|---|
| 103 paraphrased questions (`eval/rag_questions_v2.json`, 30 hand-made + 73 written in different words from the risk) hit@1 | **0.83** (0.75-0.89) | 0.72 | 0.55 |
| 351 generated questions (sentences taken from the filings) hit@1 | 0.59 | 0.65 | **0.66** |

On the paraphrased set hybrid loses 0.117 to vector (wins 2 vs 14, p=0.004); on the generated set hybrid beats vector (+0.060, p=0.010). Labels of the paraphrased set are built by construction (the risk each question was written from, plus the same-heading risk in the other year), so a company with two similar risks can count a right hit as wrong. Only the `nomic+prefix+header` recipe has embeddings for all companies; the other recipes' vector rows in that run are not valid.

**Decision: `auto` is the default.** `choose_mode` (search.py) sends a question phrased as a question (starts with a question word or ends with "?") to vector and anything else (a pasted sentence, keywords) to hybrid; with no embedder it falls back to keyword. On the two sets it equals the best fixed mode (paraphrased 0.835, generated 0.647 against 0.652 for hybrid). The rule separates these two sets by construction; it is not yet checked on real users' queries. Choosing the best mode per question would score about 0.86 and 0.81, which a simple rule cannot reach.

## Reranking (maximal marginal relevance, 30 candidates down to 10)

| lambda | hit@1 | recall@5 | MRR |
|---|---|---|---|
| none | 0.97 | 0.98 | 0.98 |
| 0.9 | 0.97 | 0.97 | 0.98 |
| 0.7 | 0.97 | 0.97 | 0.98 |
| 0.5 | 0.97 | **0.79** | 0.98 |

**Decision:** off by default. It never improved a score, and at lambda 0.5 it drops the same risk's other-year copy, which is exactly what a year-over-year question needs.

## Chunk size (`chunk-sweep`, rebuilt in memory, database untouched)

| max:overlap | chunks | hit@1 | hit@3 | recall@5 | MRR |
|---|---|---|---|---|---|
| 800:100 | 887 | 0.97 | 0.97 | 0.91 | 0.97 |
| 1200:150 | 601 | 0.97 | 0.97 | 0.92 | 0.97 |
| 1800:200 | 422 | 0.97 | 0.97 | 0.96 | 0.97 |
| **2400:200** (current) | 319 | 0.97 | 1.00 | 0.98 | 0.98 |
| 4000:200 | 235 | 0.97 | 1.00 | 1.00 | 0.98 |

On 351 generated questions (5,219 chunks at 2400:200): hit@1 0.62 / 0.63 / 0.59 / 0.60 / 0.53 for 800:100, 1200:150, 1800:200, 2400:200 and 4000:200. Against 2400:200 the differences for 800:100 (+0.020) and 1200:150 (+0.028) have ranges that include zero (p=0.44 and 0.17); only 4000:200 is clearly worse (-0.071, p<0.001). Recall@5 favours smaller chunks (0.83 vs 0.78), not tested for significance. A rerun on the 103 paraphrased questions failed on a tunnel timeout and is still to do.

**Decision:** keep 2400. Top-1 is the same everywhere. Larger chunks recall more, but 4000 makes the model prompt longer. Caveat: recall@5 counts chunks, so several small chunks of one risk fill the top five and lower the score by construction; this table does not measure answer quality at small sizes.

## How many passages (`-k`)

hit@3 is 1.00 with the current setup, so retrieval needs only about three passages. The default `-k 4` gives the model one spare. Whether a larger k improves answers is not measured; `answer-eval -k 6` can test it.

## Filing and company choice

- The question's own words choose the filing: "latest" or "most recent" picks each company's newest, "last year" or "previous" the one before, a single year picks that year. Mentioning both periods (a comparison) means no filter. `--filing` overrides the words.
- A question naming two or three companies gets passages from each in turn, so one company cannot crowd out the others. An explicit `--ticker` overrides names in the question.
- Only companies with a ticker and name in the database can be recognised by name (three of the eight have them).

## Latency (one question on a Colab T4 with `qwen3:8b`, warm)

About 9 s: tunnel round trip 1.9 s, question embedding 0.6 s, pgvector search 0.06 s, model answer 6.1 s (about 4,000 prompt tokens in, 225 out). The first call after a Colab restart took about 65 s because the model had to load. Chunk size is not the bottleneck; the model's output is.

## What is not measured yet

- `answer-eval` (16 cases: factual, multi-company, should-decline, and one follow-up conversation) is built and tested but has not been run against a real model yet.
- Whether answers are good summaries, not just verified quotes. Only a person can judge that.
- Hybrid search on exact-term questions; chunk size effects on answer quality; keyword-only fallback when embeddings are down.

## Scoring change and what is still to run

- **Risk-level scoring.** Ranked chunks are now collapsed to distinct risks before hit@k, recall@5 and MRR, so a long risk split into several chunks cannot push other risks out of the top 5. The chunk-size table above used chunk-level scoring and should not be read as proof that small chunks are worse; it must be re-run.
- **Paired comparison.** Reports now show a 95% range on hit@1, wins and losses against a baseline on the same questions, an exact sign test, a bootstrap interval for the difference, and a breakdown by question group.
- **Generated questions.** `rag-synth` writes `eval/rag_synth.json`: 351 known-item questions across 59 companies (236 from the start of a risk, 115 from 2,400+ characters into long risks), each with exact gold answers by string match. They favour word overlap, so they complement the hand-written set.
- **`--expand`.** Widens each retrieved chunk toward its whole risk (an exact slice, so quotes verify). Off by default until measured. The "in-ctx@4" column counts how often the exact answer sentence is inside the four passages the model reads.
- **Not yet run.** `rag-eval` on the generated set, the repeated chunk-size sweep and the expand comparison are waiting for GPU time (on CPU the embedding of one batch took about 94 minutes). No numbers are claimed here for them.

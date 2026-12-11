# Analysis quality: what we measured and what we decided

Setting: Apple FY2025 vs FY2026 10-K, 21 changed risks, local model `qwen3:4b` on a 4 GB GPU.
Reviewer: one person (the model-assisted author), not independent. Treat the numbers as a baseline, not a certificate.

## How quality is measured

| Measure | What it counts | Who decides |
|---|---|---|
| Quote validity | Quotes that appear word for word in the cited risk | Code |
| Claims confirmed | Claimed changes whose quote exists, whose type fits the edit, and where an "added" claim is really absent from the old text (and "removed" absent from the new) | Code |
| Key-change recall | Phrases a hand review says a good finding must mention (`eval/apple_review.json`) | Code, against the hand review |
| Semantic review | Is the description true, and is the main change captured? | A reader, by hand |

Run it: `analysis-eval data/reports/<report>.json`.

Important: "claims confirmed" means the checks passed. It does not mean the description is right.

## The four versions

| | v1 first run | v2 structured changes | v4 code-chosen candidates |
|---|---|---|---|
| Findings fully verified | 19 of 21 | 8 of 21 | **21 of 21** |
| Quote validity | 97% | 87% | **100%** |
| Claims confirmed | n/a | 79% | **100%** |
| Key changes found (of 15) | 12 | 13 | 12 |
| Runtime | 14 min | 41 min | **8 min** |
| My semantic review (of 21) | 12 correct, 5 wrong detail, 4 missed | not reviewed | **17 correct, 3 wrong or overstated detail, 1 missed** |

(A v3 run, same design with a prompt-label flaw, scored 100% quotes and 77% claims. A v5 run that asked for 3 to 5 changes and showed 10 candidates scored no better on recall and slightly worse on claims, so it was reverted.)

## Later versions (v6, v7) and a second company

All runs use `qwen3:4b`, `--num-ctx 4096`, and are scored with `analysis-eval` against a hand-written key.

| Apple (15 key changes) | v4 | v6 ranking + wording rule | v7 + program pick |
|---|---|---|---|
| Findings verified | 21 of 21 | 21 of 21 | **21 of 21** |
| Quote validity | 100% | 100% | **100%** (61/61) |
| Claims confirmed | 100% | 100% | **100%** (49/49) |
| Key changes found | 12 of 15 | 12 of 15 | **13 of 15 (87%)** |
| Modified risks called "a new risk" | 13 of 20 | 3 of 20 | **2 of 20** |

Still missed on Apple: tariff refunds (risk 1) and compute capacity (risk 5).

| Microsoft (13 key changes) | v6 | v7 |
|---|---|---|
| Findings verified | 17 of 17 | **17 of 17** |
| Quote validity | 100% (46/46) | **100%** (47/47) |
| Claims confirmed | 100% (39/39) | **100%** (40/40) |
| Key changes found | 10 of 13 (77%) | **11 of 13 (85%)** |
| Modified risks called "a new risk" | 3 of 14 | 2 of 14 |

Still missed on Microsoft: proprietary hardware (risk 0) and the child-safety / age-assurance addition (risk 8).

What changed after v4:

- **Program pick.** If the model skips the program's top-ranked edit in a modified risk, that edit is added to the finding and labelled `source: program`, with exact verified quotes. This is what lifted Apple from 12 to 13 and Microsoft from 10 to 11.
- **Ranking.** Net new text, standalone numbers and short modal flips rank higher. These rules were tuned on Apple; on Microsoft the key phrases ranked 1.7 on average (Apple 1.8), so they carried over.
- **Page footers.** Microsoft's footers ("22 PART I Item 1A") ranked as top edits because they look like numbers. Footers and page-number swaps of 3 or fewer are now ignored. A real change of a bare number by 3 or less with no unit would also be ignored.
- **Wording.** The prompt tells the model never to call a change in a modified risk "a new risk".

Caveats: both answer keys were written by one reviewer (the assistant), and the Microsoft key was written partly from the program's candidate list, so "never a candidate: 0" for Microsoft is partly circular. A second person should check both keys. The 8B comparison has not been run.

## What changed between v1 and v4

1. **Code finds the changes; the model only chooses and labels them.** Every real edit becomes a candidate with the exact old and new sentences. Boilerplate ("materially adversely affect the Company's business...", plurals, punctuation) is filtered in code.
2. **Quotes come from code.** The model returns an id and a type; it cannot misquote.
3. **Every claim is checked.** The type must fit the edit (a "removed" claim cannot point at an added sentence), and "added"/"removed" claims are tested against the other year's text.
4. **One retry** when a pick fails, with the problems and the allowed types spelled out. The better answer is kept.
5. **Smaller prompts**: about 3,800 characters instead of 7,000 to 17,000, so a 4096 context is enough.

## What is still wrong (v4)

- Risk 2 (trade): the model calls an expansion a "new risk" and misses the new warning about uncollectable tariff refunds.
- Risk 5: the summary spends itself on boilerplate and trivia.
- Risk 13: one claim says the definition was "expanded" when the quoted sentence was largely unchanged.
- Risk 17: misses that governments can impose restrictions "with limited or no notice".
- Wording: new sentences inside an existing risk are often described as "a new risk".
- Recall is still about 80% by the key-phrase measure. The remaining misses are about *selection* (which candidate the model picks), which is the judgement a small model does least well.

## Decision on fine-tuning: not yet

Reasons:
- The failures that remain are few and specific. Fixes in code (ranking, wording rules) are cheaper than training.
- There are 21 reviewed examples. Fine-tuning needs hundreds, and a model fine-tuned on one reviewer's judgement inherits that reviewer's mistakes.
- Retrieval, alignment and verification already carry the factual weight; the model's job is now narrow.

When fine-tuning becomes worth it: if a larger hosted or 8B model clearly beats the 4B on the same review, and you want the 4B to match it. Then build training data by running the stronger model on many company pairs, correcting its output by hand, and fine-tune the 4B with LoRA on a free GPU (Kaggle or Colab). Hold out whole companies for testing.

## Next actions, in order

1. ~~Label more filings~~ Done for Microsoft (see above). Still useful: a person other than the author checks both keys.
2. ~~Fix the "new risk" wording and re-rank~~ Done (v6, v7).
3. Compare `qwen3:8b` on the same pipeline. The comparison run was started but had not finished when this was written (the 8B does not fit a 4 GB GPU; use Kaggle or Colab).
4. Only then decide on fine-tuning.

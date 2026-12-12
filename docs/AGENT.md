# The agent (LangGraph)

`python -m sec_risk_diff agent` (chat) or `agent --once "question"`. Built on LangGraph; install with `pip install -e ".[agent]"`.

## Why a fixed graph and not a model that picks tools

Code does everything it can do exactly; the model writes and fixes the answer, nothing else. Every claim reaches the user through the `verify` node because no edge leads around it, so "a quote is shown as verified only if code found it word for word" holds by construction. Local 4B/8B models are also unreliable at choosing tools and arguments in a free loop, and a loop costs several model calls (about 6 s each on the T4) where this graph costs one or two. The price is less flexibility: a question outside the routes goes to the closest route or is refused.

## Flow

```
route -> smalltalk | filings | clarify | unknown_company | refuse   answered without a model
      -> retrieve -> answer -> verify -> done             lookup, cross-company
      -> changes  -> answer -> verify -> done             what changed (one or more companies)
                              verify -> repair -> answer  at most 2 retries
```

| Node | Who | What it does |
|---|---|---|
| `route` | rules | smalltalk, filings_info, compare_years (one company + change words), compare_multi (2+ companies + change words), cross_company, clarify (change words, no company, no topic), unknown_company ("What does Peloton say ..." when Peloton is not loaded), lookup, refuse |
| `unknown_company` | code | refuses with "I have no filings for X"; found by `search.unknown_subject`. Found by testing: such a question was answered, with verified quotes, from other companies' filings |
| `clarify` | code | "Which company do you mean?" with examples; no model call |
| `retrieve` | code | `Searcher` (auto mode by default: vector for a question, hybrid for a statement; balanced across named companies), then fit to the prompt budget |
| `changes` | code | per company (max 3): align the two latest filings; passages = topic search in those two filings, new risks, the changed wording of modified risks (newer excerpt, then matching older excerpt), the two most-edited "unchanged" risks, removed risks |
| `answer` | model, temperature 0 | claims, each with a passage number and a quote |
| `verify` | code | checks every quote word for word; re-attributes a wrongly numbered citation |
| `repair` | model | sends the failed quotes back, at most twice |

An answer is `answered` only if every claim verified; `partial` or `unverified` answers keep failed claims flagged NOT VERIFIED. Nothing retrieved, a model that says the passages do not answer, or a company with fewer than two parsed filings gives a refusal. Every turn prints its steps.

## Fitting the prompt

- **Budget.** Passages are added in rank order until about 9,000 tokens (4 characters per token); the passage that crosses the limit is cut to an exact prefix if 200+ tokens remain. With several companies each gets an equal share, so one cannot crowd out the others.
- **Excerpts around the change.** For a modified risk the model sees the stretch of the new risk with the most changed wording (up to 1,800 characters, trimmed to sentence edges) and the matching stretch of the old risk, not the first 2,500 characters. Every passage is an exact slice of the filing, so quotes verify and keep their offsets.
- **Background.** The model also gets a code-made summary of what changed (counts, headings). It is marked as not quotable.

## What testing found

- A 40-character clause added to a 4,000-character risk scores above 98.5% similarity, so the alignment calls the risk `unchanged` and the first version of the agent never showed it to the model. Fix: the two most-edited "unchanged" risks are excerpted too, and the summary tells the model that unchanged risks can hide small edits. This does not fix the labelling rule itself.
- A topic-search hit at the start of a modified risk used to hide the excerpt containing the change; overlapping slices of one filing are now merged into one exact slice.

## Tools

`agent/tools.py` has the toolbox (`DbToolbox` over Postgres, replaced by a fake in tests) and `langchain_tools()`, which exposes `search_filings`, `list_filings`, `compare_years` and `verify_quote` as LangChain tools. The graph calls the toolbox directly; the LangChain wrappers are for other agents.

## Checked, and not checked

- Checked: 73 tests for the agent (scripted fake model, plus a throwaway Postgres for the database toolbox and end-to-end runs); 25 deliberately broken variants of the graph, router and excerpt code were each caught by a test; the "which companies" and "fewer than two filings" routes ran against the real database.
- **Not checked: any run with a real model.** Answer quality, how often repair succeeds, the `rewrite_question` step with a real model and latency are unmeasured; they need the GPU. The router is rules only; whether it misroutes real questions is not measured.

## Limits

- At most 3 companies per comparison; the answer says when more were named.
- "What changed" compares a company's two latest parsed filings only.
- A change question with a topic but no company ("how did tariff risks change?") is answered from search, not by alignment.
- A company-wide "what changed across everything loaded" overview is not built.
- Passages are capped by the budget, so very long risks are shown as excerpts.
- The 98.5% unchanged rule still mislabels short additions in long risks; the agent only works around it.

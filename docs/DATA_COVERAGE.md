# Data coverage and parsing quality

What is loaded, how well it parsed, and what is known to be wrong. Numbers are from the database and the parser (version 4) on 2026-12-12.

## What is loaded

- **61 companies, 118 filings, 3,128 risks, 5,219 chunks** (each embedded with `nomic-embed-text`, recipe `nomic+prefix+header`).
- 8 original companies (Apple, Microsoft, JPMorgan, Coca-Cola, Exxon, Walmart, Nvidia, Tesla) plus a first batch of 53 large companies (`universe/batch1.txt`), newest two 10-Ks each. Every company now has two filings loaded (Coca-Cola, Nvidia, Tesla and Walmart got their second 10-K), so each can be compared year over year.
- This is a staged slice of EDGAR, not all of it. EDGAR lists about 10,000 tickers and about 6,000 filers; running everything would take hours to days and tens of gigabytes. The batch tool is resumable (`ingest-universe --all --limit N --offset M`), so the rest can be loaded in stages.

## Parsing result on the 122 downloaded filings

- **120 found** their Item 1A and were segmented into risks (3,291 risks, 5,520 chunks in the database).
- **2 not found:** Wells Fargo (2 filings).
  - Wells Fargo's Item 1A points to the Annual Report (an exhibit). The pipeline fetches only the main document, so the risk text is not available. The status says so and gives the reason.
  - General Electric now parses (17 risks a year in four groups). Its "RISK FACTORS." heading is a capitalised run-in heading with no "Item 1A" label, so the parser has a second fallback that finds that heading and stops at the next capitalised run-in title. Its all-caps group titles ("STRATEGIC RISKS.") become categories, their introduction paragraphs and page footers ("2019 Form 10-K 12") are dropped. A full reparse changed no other company's risks.
- **Poorly segmented, flagged, not to be trusted year over year:** Intel (16 risks one year, 7 the next; bulleted lead-ins with mixed italic and bold styling; none matched). Honeywell carries `RISK_EMPTY_BODY` and `RISK_VERY_LARGE`.

## Parser changes in version 4

| Change | Effect |
|---|---|
| Bold lead-ins with a colon or no closing punctuation are accepted when fewer than 8 risks were otherwise found and the relaxed result finds more | Exxon 8 to 24 risks, Chevron 3 to 16, IBM 5 to 25. Every filing stored before kept the same risk count. |
| Only labels before the first risk are promoted to risks | Promoting every label split Microsoft's sub-headings (23 to 31); restricted, Microsoft is back to 23 and 26. |
| Cross-reference fallback: when Item 1A only points to a "Risk Factors" section elsewhere in the document, use that section | McDonald's 25, Morgan Stanley 23, Citigroup 24, Honeywell 25 risks. Flagged `ITEM_1A_CROSS_REFERENCE`. |
| Exhibit pointers are reported as such ("points to another document") | Wells Fargo is reported clearly instead of as a generic failure. |
| "Unchanged" threshold 98% to 98.5% | See below. |

## Alignment against hand-labelled keys

| Company | Pairing | Label | High-confidence label |
|---|---|---|---|
| Apple | 28/28 | 27/27 | 24/24 |
| Microsoft | 24/26 | 20/22 | 15/15 |
| JPMorgan | 44/44 | 39/41 | 28/28 |
| Exxon (new) | 24/24 | 22/24 | 20/20 |

- **Threshold study** on 91 hand-labelled pairs (14 unchanged): 0.98 gives 84/91; 0.985 to 0.988 gives 87/91. Leave-one-company-out gives 86/91 against 84/91, never worse on any company. Adopted 0.985.
- **Still wrong:** very short additions inside long risks stay "unchanged" (Exxon: "or impede", "national, or supranational"; Microsoft: one added word, "inference").
- **Caveat:** every key was written by one labeller (the assistant), from headings and word-level diffs. Nothing was independently reviewed. Exxon pairs below similarity 0.95 were not diffed one by one.

## Survey of the other 49 new companies (no hand key)

All 49 first-batch companies not hand-keyed were aligned automatically and the counts checked for sense. They look plausible (for example Caterpillar 26 unchanged and 1 modified, Cisco 37 modified), but plausible counts are not a measured accuracy. Companies worth a closer look: AMD (44 to 42 risks, 3 removed, 1 new), Amazon and Pfizer (flagged `SEGMENTED_STRUCTURALLY`).

## Backlog (decided to wait)

- Follow Item 1A pointers into exhibits of the same filing (Wells Fargo; possibly other banks and 40-F filers).
- Investigate GE's filing.
- Leave Intel flagged and out of year-over-year comparison until the segmenter handles bulleted lead-ins without breaking other companies.
- New forms (10-Q, 20-F, 8-K Item 1.05): not started. A 10-Q usually restates only changed risks, so "missing" must not mean "removed".

# Writing eval questions for FinPilot (v2)

Put your questions in `evalsets/v2/human.jsonl`, one JSON object per line. Target: 15-20 questions.

## What is in the corpus

2,000 news articles dated 2009-10-07 to 2023-12-16. Articles are tagged with 6 tickers (1,475 are AA / Alcoa; also A / Agilent, AADR, AACG, AAL, AAAU), but many articles discuss other companies (earnings round-ups, option activity, Zacks screens). Only ask about things you have seen in the corpus.

Articles per ticker tag and year (first chunk of each article). Note the gap: **no AA articles from 2015 to 2019**, which makes questions about Alcoa in those years good unanswerable candidates (still verify: other articles may mention Alcoa).

| Ticker | Years (articles) |
|---|---|
| AA | 2009 (5), 2010 (77), 2011 (108), 2012 (238), 2013 (231), 2014 (100), 2020 (35), 2021 (167), 2022 (321), 2023 (193) |
| A | 2022 (75), 2023 (293) |
| AADR | 2010-2018 (1-15 per year), 2023 (1) |
| AACG | 2018 (9), 2019 (14), 2020 (1), 2021 (14), 2022 (9), 2023 (2) |
| AAL | 2023 (25) |
| AAAU | 2023 (7) |

## Tools

```bash
# find candidate articles (BM25 ranking)
python -m finpilot.eval.find_chunks search "Alcoa aluminum price guidance" --ticker AA --year 2021
# read a whole article or one chunk
python -m finpilot.eval.find_chunks article 1066
python -m finpilot.eval.find_chunks show 1066_12
# list EVERY chunk that states the answer: use this to fill in gold
python -m finpilot.eval.find_chunks exact "1.04 billion" --and "GoDaddy"
# check your file
python -m finpilot.eval.evalset evalsets/v2
```

## Template

```json
{"id": "h01", "question": "...", "type": "single_fact", "gold": [["123_0", "123_1"]], "answer": "...", "source": "human", "notes": ""}
```

| Field | Rule |
|---|---|
| `id` | `h01`, `h02`, ... unique |
| `type` | `single_fact`, `multi_doc` or `unanswerable` |
| `gold` | a list of **groups**. One group per fact the answer needs; each group lists **every** chunk that states that fact. `single_fact`: one group. `multi_doc`: one group per article-level fact (at least 2, from different articles). `unanswerable`: `[]`. |
| `answer` | short reference answer with the key number or name (`null` for unanswerable) |
| `source` | always `"human"` |
| `notes` | optional: anything tricky about the question |

## Target mix (15-20 questions)

| Type | How many | What it tests |
|---|---|---|
| Paraphrased single-fact | 6-8 | A fact in one chunk, asked the way an analyst would ask, not with the article's words. |
| Multi-document | 5-6 | Needs facts from 2+ different articles: compare two quarters or years, two companies, or before/after an event. |
| Unanswerable | 4-6 | Sounds answerable and is inside 2009-2023, but the corpus does not contain the answer. |

## Rules

1. **Paraphrase.** Do not reuse 4 or more consecutive words from the chunk, except names and standard terms ("Zacks Consensus Estimate", a fund's name). Write as a user would ask, e.g. "Did GoDaddy's sales beat expectations at the start of 2023?" rather than "What were GoDaddy's Q1 2023 total revenues..."
2. **Self-contained.** Name the company and the period. Never write "the article", "the excerpt" or "this report".
3. **Answer from the text, not the title.** Check the fact is in a chunk's text (`show`). Titles are indexed but the answer must be in the body.
4. **Complete gold.** After finding one chunk, run `exact` on the answer (the number or name) to find every other chunk stating it: overlapping neighbors, republished copies, near-duplicate articles. Add all of them to the group.
5. **One clear answer.** Avoid lists of more than 3 items, opinions, or values that need a date the question does not give (e.g. a stock price "now").
6. **Multi-document:** each group must come from a different article, and the answer must need all groups. A good pattern: "How did Alcoa's Q3 2019 revenue compare with Q3 2018?" with one group per quarter's report.
7. **Unanswerable, made hard.** Prefer near misses over dates outside the corpus:
   - right company, period not covered ("Alcoa's Q2 2015 revenue" if no article reports it),
   - a metric the articles never give (e.g. a company's R&D spend),
   - a false premise ("Why did Agilent cut its dividend in 2021?" if it did not).

   Verify absence with `search` and `exact` on several phrasings, and note what you checked in `notes`.
8. Run the validator until it reports no errors. Warnings about shared word runs mean you may have copied wording: reword unless the run is a name.

## Examples

```json
{"id": "h01", "question": "Did GoDaddy's sales come in above or below what analysts expected for the first quarter of 2023?", "type": "single_fact", "gold": [["157_0"]], "answer": "Above: $1.04 billion vs. the $1.03 billion consensus.", "source": "human", "notes": "paraphrase of a01"}
{"id": "h02", "question": "<compare a fact across two articles>", "type": "multi_doc", "gold": [["<article A chunks>"], ["<article B chunks>"]], "answer": "<both facts and the comparison>", "source": "human", "notes": ""}
{"id": "h03", "question": "What was Agilent's research and development spending in fiscal 2022?", "type": "unanswerable", "gold": [], "answer": null, "source": "human", "notes": "checked: exact 'research and development' --and Agilent; search 'Agilent R&D expense 2022'"}
```

(h01 and h03 are illustrations only: h03's absence has not been verified. Write your own.)

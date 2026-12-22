# FinPilot

A RAG question-answering system over financial news and SEC filings that answers with verified citations and refuses when the sources do not support an answer.

- **Corpus:** 27,679 chunks from two sources (see [Corpus](#corpus)):
  - **news:** 2,000 articles (9,520 chunks) from a subset of the [FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID) dataset, dated 2009-10-07 to 2023-12-16.
  - **sec:** 193 10-K and 10-Q filings (18,159 chunks) of 16 companies, one or more per GICS sector, periods of report 2021-01-03 to 2023-12-31 (filed 2021-02-22 to 2024-02-23), from SEC EDGAR.
- **Stack:** BM25 + `BAAI/bge-small-en-v1.5` embeddings in PostgreSQL/pgvector (HNSW), RRF fusion, `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker, Claude Haiku 4.5 for answers, FastAPI service.
- **Every number in this README comes from a file in [`results/`](results/)**, which stores the raw output of each eval run together with the command, git commit and date. Numbers that have not been re-run would be marked "not yet run".

## Architecture

```mermaid
flowchart LR
    A[FNSPID news CSV] --> B["Chunking<br/>200 words, 50 overlap"]
    S[SEC EDGAR 10-K / 10-Q] --> P["Parse HTML into sections<br/>drop repeated paragraphs"]
    P --> B
    B --> C["Contextual header<br/>[date | ticker] title (| section) + chunk"]
    C --> D["Embeddings<br/>bge-small-en-v1.5, 384-d"]
    D --> E[("PostgreSQL + pgvector<br/>HNSW per source, cosine")]
    C --> F["BM25 index<br/>(in memory)"]
    Q([Question]) --> G
    E --> G["Hybrid retrieval<br/>BM25 top-50 + dense top-50<br/>fused with RRF (k=60)"]
    F --> G
    G --> H["Cross-encoder rerank<br/>top-30 → top-k"]
    H --> I["Claude answer<br/>cites [chunk_id] per claim"]
    I --> J{"Citation check<br/>cited ⊆ retrieved?"}
    J --> K["Answer + citations<br/>or refusal"]
```

| Stage | Code |
|---|---|
| Load and filter FNSPID | `finpilot/ingest/download_data.py` |
| Download SEC filings / parse into sections | `finpilot/ingest/sec_download.py`, `sec_parse.py` |
| Chunking + contextual header (news / SEC) | `finpilot/ingest/build_corpus.py`, `build_sec_corpus.py` |
| Embeddings | `finpilot/ingest/build_embeddings.py [--source sec]` |
| Load into pgvector, HNSW indexes | `finpilot/ingest/load_pg.py`, `build_hnsw.py`, schema in `db/init.sql` |
| Corpus counts per source / ticker / section | `finpilot/ingest/corpus_stats.py` |
| BM25 / dense (exact, numpy) / dense (HNSW) | `finpilot/retrieval/bm25.py`, `dense.py`, `dense_pg.py` |
| Hybrid (RRF) and rerank | `finpilot/retrieval/hybrid.py`, `rerank.py` |
| Answer generation + citation check | `finpilot/generation/rag.py` |
| HTTP API (`/health`, `/search`, `/ask`), with ticker / source / date filters | `finpilot/api/app.py`, tests in `tests/` |
| Evals | `finpilot/eval/` |

## Corpus

Counts come from [`results/corpus_stats_with_sec.txt`](results/corpus_stats_with_sec.txt) (`python -m finpilot.ingest.corpus_stats`). Before the SEC filings were added, Alcoa (AA) news made up 7,168 of 9,520 chunks (75%); it is now 8,318 of 27,679 (30%).

| Source | Documents | Chunks | Dates |
|---|---|---|---|
| news (FNSPID) | 2,000 articles | 9,520 | published 2009-10-07 to 2023-12-16 |
| sec (EDGAR 10-K, 10-Q) | 193 filings | 18,159 | periods 2021-01-03 to 2023-12-31, filed 2021-02-22 to 2024-02-23 |

| Ticker | Sector | news chunks | sec chunks |
|---|---|---|---|
| AA (Alcoa) | Materials | 7,168 | 1,150 |
| A (Agilent) | Health Care | 1,936 | 1,149 |
| GS | Financials | 0 | 2,826 |
| AAL | Industrials | 94 | 1,951 |
| KO | Consumer Staples | 0 | 1,323 |
| CAT | Industrials | 0 | 1,275 |
| COP | Energy | 0 | 1,205 |
| PLD | Real Estate | 0 | 959 |
| WMT | Consumer Staples | 0 | 934 |
| NEE | Utilities | 0 | 916 |
| JNJ | Health Care | 0 | 887 |
| MSFT | Information Technology | 0 | 872 |
| GOOGL | Communication Services | 0 | 816 |
| AMZN | Consumer Discretionary | 0 | 733 |
| V | Financials | 0 | 732 |
| AAPL | Information Technology | 0 | 431 |
| AADR, AACG, AAAU (ETF / other news tags) | – | 322 | 0 |

The ticker column is the tag in the source data. Many news articles tagged AA discuss other companies.

**SEC filings.** For each company, every 10-K and 10-Q whose period of report falls in 2021–2023 (3 annual and 9 quarterly reports; JNJ has 4 annual reports because its fiscal 2020 ended on 2021-01-03).
- **Sections kept:** 10-K Items 1, 1A, 1C, 3, 7, 7A. 10-Q Part I Items 2 and 3, and Part II Items 1 and 1A.
- **Item 8 is skipped** (financial statements and notes), because it would outweigh everything else.
- **Short sections are dropped.** A section under 20 words is usually a one-line cross-reference ("see Note 11") and is not kept. That is why GS, V and NEE have no market-risk section and AMZN 10-Qs have no legal proceedings section. JNJ and GS 10-Qs have no Item 1A at all. Per-filing table: [`results/sec_parse_sections.txt`](results/sec_parse_sections.txt).
- **Section chunks:** MD&A 11,725 (65%), risk factors 3,664, business 2,054, other sections 716.
- **Repeated boilerplate is dropped.** A paragraph of 30+ words that already appeared word for word in an earlier filing of the same company is skipped. For example, many 10-Qs repeat the full 10-K risk factors. This keeps 2,695,373 of 3,809,745 parsed words (70.7%).
- **Chunks and IDs:** chunks never cross a section boundary. IDs are `sec_<accession>_<n>`, so they do not depend on row order. News IDs (`<article row>_<n>`) are unchanged.
- **Header:** each SEC chunk is indexed with `[filed date | ticker] <company> <form> for period ended <date> | <section>`.

## Results

All retrieval numbers below were produced on a 4-core CPU container with no GPU. Latencies are from single runs unless stated and include query encoding and first-query warm-up; treat them as relative, not as production numbers.

### Retrieval

Eval set: the 20 answerable questions in `evalsets/rag_questions.jsonl`, each labeled with one gold chunk. Recall@k = share of questions whose gold chunk is in the top k. Unless a section says otherwise, the numbers in this README were measured on the **news-only corpus** (9,520 chunks), before SEC filings were added. Source: [`results/retrieval_recall_v1.txt`](results/retrieval_recall_v1.txt) (ef_search = 100).

| Method | Recall@5 | Recall@10 |
|---|---|---|
| BM25 | 65% | 75% |
| Dense (bge-small, pgvector HNSW) | 50% | 65% |
| Hybrid (BM25 + dense, RRF) | 70% | 85% |
| Hybrid + cross-encoder rerank | 75% | 90% |

With 20 questions, **one question is 5 percentage points**. Differences of 5 points should be read as one question, not as a trend (see the ef_search section for a concrete example).

Exact (numpy) dense search gives the same Recall@5/10 as pgvector HNSW on this set (50% / 65%, same file). The same eval run on a second machine (a local Mac, commit b5584c7) gives identical numbers: [`results/retrieval_recall_v1_local_mac.txt`](results/retrieval_recall_v1_local_mac.txt).

**Sanity check on title queries.** `evalsets/queries.jsonl` uses 200 article titles as queries; any chunk of that article counts as a hit. Because every chunk's contextual header contains its article title verbatim, these queries are close to trivial and only confirm that the indexes work. Sources: `results/title_queries_{bm25,dense,hybrid,rerank}.txt`.

| Method | Hit@5 | MRR@5 | Latency (ms/query) |
|---|---|---|---|
| BM25 | 0.985 | 0.969 | 33.6 |
| Dense (exact, numpy) | 0.995 | 0.967 | 119.9 |
| Hybrid | 0.995 | 0.986 | 75.3 |
| Hybrid + rerank | 1.000 | 0.998 | 1195.4 |

The reranker is the expensive step: it scores 30 (query, chunk) pairs with a cross-encoder on CPU.

### Retrieval on the news + SEC corpus

Same 20 questions, same code paths, on the 27,679-chunk corpus with no filters. Sources: [`results/retrieval_recall_v1_with_sec.txt`](results/retrieval_recall_v1_with_sec.txt) and, per question, [`results/gold_ranks_v1_news_vs_with_sec.txt`](results/gold_ranks_v1_news_vs_with_sec.txt).

| Method | Recall@5 news only → with SEC | Recall@10 news only → with SEC |
|---|---|---|
| BM25 | 65% → 70% | 75% → 75% |
| Dense (exact, numpy) | 50% → 50% | 65% → 65% |
| Dense (pgvector HNSW) | 50% → 50% | 65% → 65% |
| Hybrid | 70% → 70% | 85% → 90% |
| Hybrid + rerank | 75% → 75% | 90% → 90% |

**Nothing got worse, and the two increases are one question each**, so they are within noise:
- **BM25 Recall@5:** the "five stocks watched on January 10, 2013" question moved from rank 6 to 2. The likely cause is BM25's IDF, which is computed over the whole corpus: adding 18,159 SEC chunks changes every term's weight, so the same news chunks are ranked differently. This was not verified term by term.
- **Hybrid Recall@10:** the Expedia Q4 2022 question moved from rank 14 to 9, because its BM25 rank improved from 38 to 29.
- **The SEC chunks are distractors, but weak ones.** In exact dense search they push some gold chunks down a little (Expedia 27 → 37, Waters 24 → 26), never across the rank-10 line.

The v1 questions are all about news, so they cannot show whether retrieval works on SEC filings; the v2 eval set is meant to cover that.

### Ablation: contextual headers

Each chunk is indexed as `[date | ticker] title` + chunk text (the "contextual header"). The ablation rebuilds the corpus with `build_corpus --no-headers` (index the raw chunk text only), re-embeds it, loads it into a separate database, and re-runs the same retrieval eval. Sources: [`results/retrieval_recall_v1.txt`](results/retrieval_recall_v1.txt) and [`results/retrieval_recall_v1_noheaders.txt`](results/retrieval_recall_v1_noheaders.txt).

| Method | Recall@5 with headers | Recall@5 no headers | Recall@10 with headers | Recall@10 no headers |
|---|---|---|---|---|
| BM25 | 65% | 55% | 75% | 65% |
| Dense | 50% | 50% | 65% | 55% |
| Hybrid | 70% | 60% | 85% | 70% |
| **Hybrid + rerank** | 75% | 65% | **90%** | **70%** |

Headers raise rerank Recall@10 from 70% to 90% (4 of 20 questions); every method gains or stays equal. **Caveat:** the question generator (`finpilot/eval/make_rag_eval.py`) was shown each chunk's date and title and told to include the company name and time period, which is exactly the information the header adds. Part of this gain may therefore come from how the eval questions were written; it needs confirming on hand-written questions.

### Answers

Answer-level metrics come from `finpilot/eval/rag.py` (25 questions: 20 answerable, 5 unanswerable), one run with Claude Haiku 4.5 at temperature 0. Source: [`results/answer_eval_v1.txt`](results/answer_eval_v1.txt).

| Metric | Definition (denominator) | Value |
|---|---|---|
| Invalid citation rate | answers citing an ID that was not retrieved (all 25) | 0% (0/25) |
| Correct refusal rate | unanswerable questions refused (5) | 100% (5/5) |
| False refusal rate | answerable questions refused (20) | 10% (2/20) |
| Citation coverage | answered questions with at least one citation (18) | 100% (18/18) |
| Gold cited rate | answerable questions whose gold chunk is cited (20, refusals count as misses) | 60% (12/20) |
| Faithfulness | answered questions judged fully supported by the excerpts (18) | 100% (18/18) |

How to read these:
- **Both false refusals are label problems, not model errors** ([`results/answer_eval_v1_false_refusals.txt`](results/answer_eval_v1_false_refusals.txt)). In the Waters question the gold chunk never mentions Waters, and the question asks about Q4 2023 while the article (published 2023-02-15) reports Q4 2022, so refusing is correct. The other question's gold chunk never names the company it asks about.
- **Faithfulness is self-judged**: the judge is the same model (Haiku 4.5) that wrote the answers, so 100% is an upper bound, not an independent check.
- **Gold cited rate is strict**: with one gold chunk per question, citing a neighboring chunk that contains the same fact counts as a miss.
- **Refusals are easy here**: all 5 unanswerable questions are dated after the corpus ends.

### ANN trade-off: HNSW ef_search

`ef_search` is the size of the candidate list HNSW keeps while searching the graph: larger means closer to exact search, but slower. The ANN check compares pgvector's top-10 with exact numpy search on all 25 eval questions. Sources: [`results/ann_check_ef100.txt`](results/ann_check_ef100.txt), [`results/ann_check_ef400.txt`](results/ann_check_ef400.txt), [`results/ann_check_repeats.txt`](results/ann_check_repeats.txt), [`results/retrieval_recall_v1_ef400.txt`](results/retrieval_recall_v1_ef400.txt).

| ef_search | ANN recall@10 vs exact (mean / min) | Latency, ms/query (4 runs, incl. query encoding) | Gold Recall@5 / @10: dense · hybrid · rerank |
|---|---|---|---|
| 100 | 97.6% / 70% | 108.9, 99.5, 124.3, 123.8 | 50/65 · 70/85 · 75/90 |
| 400 | 100.0% / 100% | 163.3, 151.9, 158.7, 164.0 | 50/65 · 65/80 · 70/85 |

**Why 100 was kept.**
- At 100, HNSW is faster in every run (99.5–124.3 ms vs 151.9–164.0 ms).
- The worst ANN miss (70% overlap, on the unanswerable Bitcoin question) is a near-tie at the rank-10 boundary: all six swapped chunks have exact scores within 0.013 of the rank-10 cutoff (0.647).
- Dense gold recall is identical at 100 and 400.
- `ef_search` must also be ≥ the largest `k` requested (the hybrid pool of 50), so 100 leaves headroom.

**The 5-point hybrid/rerank difference is not evidence that 100 is better.** It is one question ([`results/ef_search_flip_analysis.txt`](results/ef_search_flip_analysis.txt)): its gold chunk is ranked 51st by exact dense search, one place outside the 50-candidate pool. At ef_search=100 the approximate search happened to return it as the 50th result, so RRF saw it in both lists and the reranker put it first. At ef_search=400 (exact) it falls out. That is luck at a pool boundary; the real lesson is that the pool size matters for chunks that only one retriever finds.

### HNSW with two sources

**The problem.** With SEC chunks in the table, a single HNSW index over all rows lost most of the true nearest neighbors for the (news) v1 questions. Exact search and the per-question gold ranks were unchanged, so the loss was in the index, not in the data.
- **Symptom:** the first rerun of the v1 eval with one index gave pgvector dense Recall@5/@10 of 25% / 30%, against 50% / 65% for exact search ([`results/retrieval_recall_v1_with_sec_single_hnsw.txt`](results/retrieval_recall_v1_with_sec_single_hnsw.txt)).
- **Cause:** news and SEC embeddings form two clusters, and the graph search can stay in the SEC cluster. On the worst question (Celsius option volume), HNSW missed all 10 true neighbors, news chunks with exact scores 0.724–0.824. It returned 10 SEC chunks that are not even in the exact top 30.

**The fix.** One partial HNSW index per source (`WHERE source = 'news'` / `'sec'`). An unfiltered query searches each source for its top k and merges the two lists by score (`finpilot/retrieval/dense_pg.py`); a source filter uses one index.

Comparison at ef_search = 100, all indexes rebuilt from scratch with `python -m finpilot.ingest.build_hnsw`. "Near-tie recall" also counts an HNSW result as correct when its score is within 0.01 of the exact rank-10 score, since swapping equal-score chunks is harmless. The SEC queries are 25 analyst-style questions in `evalsets/ann_queries_sec.txt`. They have no gold labels, because this check only compares approximate with exact search. Sources: `results/ann_check_with_sec_{single_m16,single_m32,persource_m16}_{v1,sec}.txt`.

| Index layout | v1 questions: ANN recall@10 mean / min | v1: near-tie recall mean / min | SEC queries: ANN recall@10 mean / min | Latency, ms/query (v1 / SEC, single run) |
|---|---|---|---|---|
| One index, m=16, ef_construction=64 (pgvector defaults) | 71.2% / 0% | 77.6% / 0% | 99.6% / 90% | 102.8 / 85.8 |
| One index, m=32, ef_construction=200 | 86.4% / 0% | 92.0% / 0% | 100% / 100% | 104.6 / 87.6 |
| **One index per source, m=16, ef_construction=64** | 93.2% / 40% | **99.2% / 80%** | 100% / 100% | 103.2 / 106.6 |

- A denser graph (m=32) helps, but still leaves questions with 0% overlap.
- Per-source indexes fix the news side. The remaining misses are mostly near-ties on the SEC side. On the worst question (the unanswerable Ford EV question), HNSW missed 6 SEC chunks scoring 0.653–0.667 against a rank-10 cutoff of 0.653. Four of the replacements score 0.643–0.649; two are outside the exact top 30.
- **Cost:** the per-source layout sends two queries, which made SEC-style questions about 20 ms slower in this single run.
- **Filters:** with filters on (ticker AA, AAPL, AA + sec, or a three-month date range), `dense_pg.search(k=50)` returned 50 rows in every case, using iterative scan plus the exact-scan fallback.

**Partitioning by source is also a natural fit:** most filtered queries ask for one source anyway, and a third source would get its own index.

## Design decisions and trade-offs

**Why hybrid retrieval.** BM25 is strong on exact tokens that dominate financial news (tickers, company names, quarters, numbers), while dense retrieval handles paraphrase. On this eval set BM25 alone beats dense (65% vs 50% Recall@5), but fusing both gets 70% / 85%, so they miss different questions. RRF (Reciprocal Rank Fusion) combines the two ranked lists using only ranks, `score = Σ 1 / (60 + rank)`, so the incompatible score scales of BM25 and cosine similarity never need to be normalized.

**Why contextual headers.** A 200-word chunk from the middle of an article often never names the company or the date ("the company said revenue rose 12%..."). Prepending `[date | ticker] title` to the indexed text lets BM25, the embedder and the reranker all see who and when. The raw chunk (without the header) is what the LLM gets as an excerpt, with date, ticker and title given on a separate line. See the ablation for the measured effect.

**Why a cross-encoder reranker.** The bi-encoder embeds query and chunk separately, so it can precompute chunk vectors and search millions in milliseconds, but it compresses each text into one vector before seeing the other. A cross-encoder reads the query and chunk together and attends across them, which is more accurate but must run once per candidate at query time. So it only reranks the top 30 from hybrid retrieval: Recall@10 goes from 85% to 90%, while latency on the title queries goes from 75.3 to 1195.4 ms/query on CPU.

**Why ef_search = 100.** See the ANN section: same dense recall as near-exact search on this set, lower latency, and above the hybrid pool size of 50.

**Why sections, and why tables as rows.** Chunking within a section means every chunk belongs to one topic (risk factors, MD&A, ...), and the section name in the header tells the retriever and the reader which part of the filing it comes from.
- **Data tables** are kept, one row per line as `cell | cell`, with the `$`, `%` and `)` cells that EDGAR splits off merged back into their numbers. For example: `iPhone (1) | $191,973 | 39% | $137,781 | (3)% | $142,381`.
- **Header rows** such as `$ in millions | 2021 | 2020` are kept on purpose. Without them the numbers lose their years. An earlier version deleted every line that repeated more than 5 times, which removed exactly these rows.
- **Layout tables** (one usable column) become plain text.
- **The trade-off:** a 200-word window can still split a table from its header row. Converting tables into sentences, or into one chunk per table, would fix that at the cost of more parsing code.

**Why drop repeated SEC paragraphs.** Paragraphs repeated word for word from an earlier filing of the same company made up 1,114,372 of 3,809,745 parsed words (29.3%; [`results/corpus_stats_with_sec.txt`](results/corpus_stats_with_sec.txt)). They are mostly 10-Qs that restate the 10-K risk factors. Keeping them would put the same sentence in chunks from many filings. That adds distractors and makes "list every chunk that states the answer" (v2 gold labels) unreliable. The cost: a 10-Q no longer shows a risk factor it repeated, so a question about "the risk factors in the Q2 2022 10-Q" can only be answered from the earlier filing. `build_sec_corpus --keep-duplicates` turns this off.

**Why per-source HNSW indexes.** See [HNSW with two sources](#hnsw-with-two-sources). Exact search was unaffected by adding SEC chunks, but a single approximate index was not. Splitting the index by source fixed it for about 20 ms of extra latency on SEC-style queries.

**Why refusal and citation checks.** In finance a confident wrong number is worse than no answer. The prompt tells the model to answer only from the excerpts, cite each claim as `[chunk_id]`, and say "I don't have enough information to answer." otherwise. After generation, every cited ID is checked against the IDs actually retrieved; any citation outside that set is reported as `invalid_citations` (a hallucinated or mistyped source).

**Why temperature 0 and the pinned SDK.** Answers and judge verdicts use `temperature=0` so eval runs are as repeatable as possible. `anthropic` 2.x sends API version `2026-10-21`, which rejects any request carrying `temperature`, so `requirements.txt` pins `anthropic>=1.17,<2`.

## How to run

Requirements: Python (tested with 3.13), Docker.

```bash
# 1. Start Postgres + pgvector (host port 5433; schema from db/init.sql is applied on first start)
docker compose up -d

# 2. Install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Build the corpus. Either place the article CSV at data/news.csv
#    (columns: date, ticker, title, text), or put a raw FNSPID export at
#    data/fnspid_part.csv and run: python -m finpilot.ingest.download_data
python -m finpilot.ingest.build_corpus
python -m finpilot.ingest.build_embeddings

# 3b. SEC filings. EDGAR requires a contact in the User-Agent:
#     put SEC_USER_AGENT="FinPilot research you@example.com" in .env
python -m finpilot.ingest.sec_download          # ~780 MB into data/sec/, reruns skip cached files
python -m finpilot.ingest.sec_parse             # per-filing section table; --samples 5 prints random excerpts
python -m finpilot.ingest.build_sec_corpus
python -m finpilot.ingest.build_embeddings --source sec

python -m finpilot.ingest.load_pg
python -m finpilot.ingest.build_hnsw            # per-source HNSW indexes (rebuild after a large load)
python -m finpilot.ingest.corpus_stats          # chunk counts per source, ticker and section

# 4. Retrieval evals (no API calls)
python -m finpilot.eval.retrieval_q          # Recall@5/10 on rag_questions.jsonl
python -m finpilot.eval.evaluate rerank      # Hit@5 / MRR@5 / latency on title queries (bm25|dense|hybrid|rerank)
HNSW_EF_SEARCH=100 python -m finpilot.eval.ann_check   # add --queries evalsets/ann_queries_sec.txt for SEC-style queries
python -m finpilot.eval.gold_ranks           # gold-chunk rank per question and method
python -m pytest tests -q                    # API filter tests (needs the corpus loaded)

# 5. Answer eval (calls the Claude API)
ant auth login   # or: export ANTHROPIC_API_KEY=...
python -m finpilot.eval.rag

# 6. API
uvicorn finpilot.api.app:app
curl localhost:8000/health
curl "localhost:8000/search?q=Alcoa+third+quarter+earnings&k=5&method=rerank"
curl "localhost:8000/search?q=iPhone+net+sales&k=5&method=hybrid&ticker=AAPL&source=sec&date_from=2022-01-01&date_to=2022-12-31"
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How did Alcoa perform in the third quarter of 2020?"}'
```

News chunk IDs (`<article row>_<chunk number>`) depend on the exact row order of `data/news.csv`; the eval gold labels only match a corpus built from the same file. SEC chunk IDs (`sec_<accession>_<chunk number>`) do not depend on row order. They do depend on the set of downloaded filings, because repeated paragraphs are dropped relative to earlier filings. A rebuilt corpus can be checked against `evalsets/queries.jsonl`, which maps 200 article titles to their chunk IDs.

`/ask` returns 503 if no Anthropic credentials are configured and 502 if the API call fails.

## Limitations

- **Small, auto-generated eval set.** The 20 answerable questions were written by Claude Haiku from a single chunk each, so their wording tends to copy the chunk, which favors lexical (BM25) matching. Some are awkward (one refers to "the excerpt"). Each question has exactly one gold chunk, although with 50-word overlap a neighboring chunk can also contain the answer, so recall may be underestimated. One question = 5 points.
- **Easy unanswerable questions.** The 5 unanswerable questions were hand-written and are all dated 2024–2025, after the corpus ends (2023-12-16), so a date mismatch alone gives them away.
- **Self-judged faithfulness, string-matched refusals.** The faithfulness judge is the same model that generates answers, and a refusal is detected by the substring "enough information".
- **News is a narrow subset of FNSPID.** 2,000 articles from a partial download; 1,475 of them are tagged with ticker AA (Alcoa), and only 6 tickers appear. Many articles discuss other companies, but coverage is far from the full dataset. SEC filings add 16 companies, but only 2021–2023, and news and filings overlap for only three tickers (AA, A, AAL).
- **SEC parsing is heuristic.** Sections are found by "Item N" headings. Where a heading appears more than once, the longest span wins, which skips the table of contents. It was checked on all 193 filings ([`results/sec_parse_sections.txt`](results/sec_parse_sections.txt)) and by reading samples, not against a labeled set. Financial statements (Item 8) are not indexed, so questions about line items that appear only there cannot be answered.
- **The corpus now ends later.** SEC filings were filed up to 2024-02-23 (fiscal 2023 annual reports), so "after the corpus ends" now means after that date for the companies covered.
- **Latency** comes from a 4-core CPU container, mostly single runs; it is not representative of production hardware.
- **Answer metrics are a single run** on a local Mac (temperature 0, Haiku 4.5); variance across runs has not been measured. Automated tests cover only the API filters (`tests/`).

## TODO

- Migrate to `anthropic` SDK 2.x and Claude Haiku 5.5. Haiku 5.5 does not accept a non-default temperature, so answers and judge verdicts will vary between runs: report answer metrics as the mean and spread over several runs instead of a single run.

# FinPilot

A RAG question-answering system over financial news that answers with verified citations and refuses when the sources do not support an answer.

- **Corpus:** 2,000 news articles (9,520 chunks) from a subset of the [FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID) dataset, dated 2009-10-07 to 2023-12-16.
- **Stack:** BM25 + `BAAI/bge-small-en-v1.5` embeddings in PostgreSQL/pgvector (HNSW), RRF fusion, `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker, Claude Haiku 4.5 for answers, FastAPI service.
- **Every number in this README comes from a file in [`results/`](results/)**, which stores the raw output of each eval run together with the command, git commit and date. Numbers that have not been re-run would be marked "not yet run".

## Architecture

```mermaid
flowchart LR
    A[FNSPID news CSV] --> B["Chunking<br/>200 words, 50 overlap"]
    B --> C["Contextual header<br/>[date | ticker] title + chunk"]
    C --> D["Embeddings<br/>bge-small-en-v1.5, 384-d"]
    D --> E[("PostgreSQL + pgvector<br/>HNSW, cosine")]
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
| Chunking + contextual header | `finpilot/ingest/build_corpus.py` |
| Embeddings | `finpilot/ingest/build_embeddings.py` |
| Load into pgvector | `finpilot/ingest/load_pg.py`, schema in `db/init.sql` |
| BM25 / dense (exact, numpy) / dense (HNSW) | `finpilot/retrieval/bm25.py`, `dense.py`, `dense_pg.py` |
| Hybrid (RRF) and rerank | `finpilot/retrieval/hybrid.py`, `rerank.py` |
| Answer generation + citation check | `finpilot/generation/rag.py` |
| HTTP API (`/health`, `/search`, `/ask`) | `finpilot/api/app.py` |
| Evals | `finpilot/eval/` |

## Results

All retrieval numbers below were produced on a 4-core CPU container with no GPU. Latencies are from single runs unless stated and include query encoding and first-query warm-up; treat them as relative, not as production numbers.

### Retrieval

Eval set: the 20 answerable questions in `evalsets/rag_questions.jsonl`, each labeled with one gold chunk. Recall@k = share of questions whose gold chunk is in the top k. Source: [`results/retrieval_recall_v1.txt`](results/retrieval_recall_v1.txt) (ef_search = 100).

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

## Design decisions and trade-offs

**Why hybrid retrieval.** BM25 is strong on exact tokens that dominate financial news (tickers, company names, quarters, numbers), while dense retrieval handles paraphrase. On this eval set BM25 alone beats dense (65% vs 50% Recall@5), but fusing both gets 70% / 85%, so they miss different questions. RRF (Reciprocal Rank Fusion) combines the two ranked lists using only ranks, `score = Σ 1 / (60 + rank)`, so the incompatible score scales of BM25 and cosine similarity never need to be normalized.

**Why contextual headers.** A 200-word chunk from the middle of an article often never names the company or the date ("the company said revenue rose 12%..."). Prepending `[date | ticker] title` to the indexed text lets BM25, the embedder and the reranker all see who and when. The raw chunk (without the header) is what the LLM gets as an excerpt, with date, ticker and title given on a separate line. See the ablation for the measured effect.

**Why a cross-encoder reranker.** The bi-encoder embeds query and chunk separately, so it can precompute chunk vectors and search millions in milliseconds, but it compresses each text into one vector before seeing the other. A cross-encoder reads the query and chunk together and attends across them, which is more accurate but must run once per candidate at query time. So it only reranks the top 30 from hybrid retrieval: Recall@10 goes from 85% to 90%, while latency on the title queries goes from 75.3 to 1195.4 ms/query on CPU.

**Why ef_search = 100.** See the ANN section: same dense recall as near-exact search on this set, lower latency, and above the hybrid pool size of 50.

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
python -m finpilot.ingest.load_pg

# 4. Retrieval evals (no API calls)
python -m finpilot.eval.retrieval_q          # Recall@5/10 on rag_questions.jsonl
python -m finpilot.eval.evaluate rerank      # Hit@5 / MRR@5 / latency on title queries (bm25|dense|hybrid|rerank)
HNSW_EF_SEARCH=100 python -m finpilot.eval.ann_check

# 5. Answer eval (calls the Claude API)
ant auth login   # or: export ANTHROPIC_API_KEY=...
python -m finpilot.eval.rag

# 6. API
uvicorn finpilot.api.app:app
curl localhost:8000/health
curl "localhost:8000/search?q=Alcoa+third+quarter+earnings&k=5&method=rerank"
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How did Alcoa perform in the third quarter of 2020?"}'
```

Chunk IDs (`<article row>_<chunk number>`) depend on the exact row order of `data/news.csv`; the eval gold labels only match a corpus built from the same file. A rebuilt corpus can be checked against `evalsets/queries.jsonl`, which maps 200 article titles to their chunk IDs.

`/ask` returns 503 if no Anthropic credentials are configured and 502 if the API call fails.

## Limitations

- **Small, auto-generated eval set.** The 20 answerable questions were written by Claude Haiku from a single chunk each, so their wording tends to copy the chunk, which favors lexical (BM25) matching. Some are awkward (one refers to "the excerpt"). Each question has exactly one gold chunk, although with 50-word overlap a neighboring chunk can also contain the answer, so recall may be underestimated. One question = 5 points.
- **Easy unanswerable questions.** The 5 unanswerable questions were hand-written and are all dated 2024–2025, after the corpus ends (2023-12-16), so a date mismatch alone gives them away.
- **Self-judged faithfulness, string-matched refusals.** The faithfulness judge is the same model that generates answers, and a refusal is detected by the substring "enough information".
- **Corpus is a narrow subset of FNSPID.** 2,000 articles from a partial download; 1,475 of them are tagged with ticker AA (Alcoa), and only 6 tickers appear. Many articles discuss other companies, but coverage is far from the full dataset.
- **Latency** comes from a 4-core CPU container, mostly single runs; it is not representative of production hardware.
- **Answer metrics are a single run** on a local Mac (temperature 0, Haiku 4.5); variance across runs has not been measured. There are no automated tests yet.

## TODO

- Migrate to `anthropic` SDK 2.x and Claude Haiku 5.5. Haiku 5.5 does not accept a non-default temperature, so answers and judge verdicts will vary between runs: report answer metrics as the mean and spread over several runs instead of a single run.

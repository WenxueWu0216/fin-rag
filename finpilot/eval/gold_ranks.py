"""Rank of each v1 question's gold chunk per method (top 50; rerank sees 30 candidates).

Used to explain which questions moved between two corpus versions. To emulate the
news-only corpus on the full database: point FINPILOT_DATA_DIR at a folder holding only
the news files and pass --source news (restricts pgvector to the news rows).
Run from the repo root: python -m finpilot.eval.gold_ranks [--source news]
"""

import argparse
import json

from finpilot.config import EVAL_DIR
from finpilot.retrieval import bm25, dense, dense_pg, hybrid, rerank

METHODS = {"bm25": bm25.search, "dense": dense.search, "dense_pg": dense_pg.search,
           "hybrid": hybrid.search, "rerank": rerank.search}
K = 50


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["news", "sec"])
    args = parser.parse_args()

    rows = [json.loads(l) for l in open(EVAL_DIR / "rag_questions.jsonl")]
    rows = [r for r in rows if r["answerable"]]
    print("rank of the gold chunk ('-' = not in the list)")
    print("q   " + "".join(f"{m:>9s}" for m in METHODS) + "  question")
    for i, r in enumerate(rows, 1):
        ranks = []
        for search in METHODS.values():
            ids = [x[0] for x in search(r["question"], k=K, source=args.source)]
            ranks.append(ids.index(r["gold"]) + 1 if r["gold"] in ids else "-")
        print(f"{i:<4d}" + "".join(f"{x:>9}" for x in ranks) + f"  {r['question'][:70]}")


if __name__ == "__main__":
    main()

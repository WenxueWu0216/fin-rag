"""Print chunk counts per source and ticker for the full corpus (files and Postgres).

Run from the repo root: python -m finpilot.ingest.corpus_stats
"""

from collections import Counter

import psycopg

from finpilot.config import DATABASE_URL
from finpilot.corpus import load_chunks


def main():
    chunks = load_chunks()
    by_source = Counter(c["source"] for c in chunks)
    by_ticker = Counter((c["ticker"], c["source"]) for c in chunks)
    docs = Counter(c["source"] for c in {c["doc_id"]: c for c in chunks}.values())
    print(f"chunks: {len(chunks)}")
    for s in sorted(by_source):
        print(f"  {s:5s} {by_source[s]:6d} chunks  {docs[s]:5d} documents")
    print("\nticker  news    sec  total")
    for t in sorted({t for t, _ in by_ticker}, key=lambda t: -(by_ticker[(t, 'news')] + by_ticker[(t, 'sec')])):
        n, s = by_ticker[(t, "news")], by_ticker[(t, "sec")]
        print(f"{t:6s} {n:5d}  {s:5d}  {n + s:5d}")
    sec = [c for c in chunks if c["source"] == "sec"]
    if sec:
        print("\nSEC chunks per section")
        for name, n in Counter(c["section"] for c in sec).most_common():
            print(f"  {n:6d}  {name}")
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute("SELECT source, COUNT(*) FROM chunks GROUP BY 1 ORDER BY 1").fetchall()
    print("\nPostgres chunks table:", dict(rows))


if __name__ == "__main__":
    main()

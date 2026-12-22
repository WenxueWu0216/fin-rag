"""(Re)build the HNSW index on chunks.embedding.

  --layout single      one index over all rows (the original setup)
  --layout per-source  one partial index per source (WHERE source = 'news' / 'sec')

Run from the repo root: python -m finpilot.ingest.build_hnsw [--layout per-source] [--m 16] [--ef-construction 64]
"""

import argparse
import time

import psycopg

from finpilot.config import DATABASE_URL
SOURCES = ("news", "sec")  # same as retrieval.dense_pg.SOURCES

DROP_SQL = """
DROP INDEX IF EXISTS chunks_embedding_hnsw;
DROP INDEX IF EXISTS chunks_embedding_hnsw_news;
DROP INDEX IF EXISTS chunks_embedding_hnsw_sec;
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", choices=["single", "per-source"], default="per-source")
    parser.add_argument("--m", type=int, default=16)  # pgvector defaults
    parser.add_argument("--ef-construction", type=int, default=64)
    args = parser.parse_args()

    with_opts = f"WITH (m = {args.m}, ef_construction = {args.ef_construction})"
    if args.layout == "single":
        creates = [f"CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops) {with_opts}"]
    else:
        creates = [f"CREATE INDEX chunks_embedding_hnsw_{s} ON chunks USING hnsw (embedding vector_cosine_ops) "
                   f"{with_opts} WHERE source = '{s}'" for s in SOURCES]

    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        # The Docker container has 64 MB of shared memory; parallel builds need more
        conn.execute("SET max_parallel_maintenance_workers = 0")
        conn.execute("SET maintenance_work_mem = '48MB'")
        conn.execute(DROP_SQL)
        for sql in creates:
            t0 = time.perf_counter()
            conn.execute(sql)
            print(f"{time.perf_counter() - t0:6.1f}s  {sql}")


if __name__ == "__main__":
    main()

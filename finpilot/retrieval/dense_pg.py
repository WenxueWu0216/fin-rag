"""Dense retrieval backed by pgvector's HNSW index.

Same interface as retrieval.dense: search(query, k, **filters) -> [(chunk_id, score, ticker, title)].

Filters and HNSW: the index returns its ef_search nearest candidates and the WHERE clause
is applied afterwards, so a filter can leave fewer than k rows (measured: ticker='AA' with
k=50 returned 7 rows). hnsw.iterative_scan makes pgvector keep scanning until k rows
match; if it still comes up short, the query is rerun as an exact scan.

Sources and HNSW: news and SEC embeddings form two clusters, and one HNSW graph over both
often never reached the news region from an SEC entry point (top-10 overlap with exact
search fell from 97.6% to 56.8% when SEC chunks were added). With one partial index per
source (finpilot/ingest/build_hnsw.py), an unfiltered query searches each source and
merges the lists by score. Set HNSW_PER_SOURCE=0 to send a single query instead.
"""

import os

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from finpilot.config import DATABASE_URL, EMBED_MODEL

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# HNSW returns at most ef_search rows, so it must be >= the largest k we ask for
# (hybrid search requests a pool of 50). Higher values trade speed for recall.
# Override with the HNSW_EF_SEARCH env var to experiment.
EF_SEARCH = int(os.getenv("HNSW_EF_SEARCH", "100"))
PER_SOURCE = os.getenv("HNSW_PER_SOURCE", "1") == "1"
SOURCES = ("news", "sec")

model = SentenceTransformer(EMBED_MODEL)

# One connection per process; autocommit avoids holding an open transaction on reads
conn = psycopg.connect(DATABASE_URL, autocommit=True)
register_vector(conn)
conn.execute(f"SET hnsw.ef_search = {EF_SEARCH}")
# Needs pgvector >= 0.8. strict_order keeps results sorted by distance.
conn.execute("SET hnsw.iterative_scan = strict_order")

FILTER_SQL = {
    "ticker": "ticker = %(ticker)s",
    "source": "source = %(source)s",
    "date_from": "published >= %(date_from)s",
    "date_to": "published <= %(date_to)s",
}

# <=> is cosine distance; it must match the vector_cosine_ops index for HNSW to be used.
# The exact variant orders by "+ 0", an expression the index cannot serve, forcing a full scan.
SEARCH_SQL = """
SELECT chunk_id, 1 - (embedding <=> %(q)s) AS score, ticker, title
FROM chunks
{where}
ORDER BY (embedding <=> %(q)s){exact}
LIMIT %(k)s
"""


def search(query, k=5, **filters):
    """filters: ticker, source, date_from, date_to ('YYYY-MM-DD', inclusive)."""
    if k > EF_SEARCH:
        raise ValueError(f"k={k} exceeds hnsw.ef_search={EF_SEARCH}")
    filters = {key: v for key, v in filters.items() if v is not None}
    q = model.encode(QUERY_PREFIX + query, normalize_embeddings=True)
    if PER_SOURCE and "source" not in filters:
        # "source = ..." in the WHERE clause lets the planner use that source's partial index
        rows = [r for s in SOURCES for r in _search(q, k, {**filters, "source": s})]
        rows = sorted(rows, key=lambda r: -r[1])[:k]
    else:
        rows = _search(q, k, filters)
    return [(cid, round(float(score), 3), ticker, title) for cid, score, ticker, title in rows]


def _search(q, k, filters):
    where = "WHERE " + " AND ".join(FILTER_SQL[key] for key in filters) if filters else ""
    params = {"q": q, "k": k, **filters}
    rows = conn.execute(SEARCH_SQL.format(where=where, exact=""), params).fetchall()
    if filters and len(rows) < k:
        rows = conn.execute(SEARCH_SQL.format(where=where, exact=" + 0"), params).fetchall()
    return rows


if __name__ == "__main__":
    for r in search("stocks fell sharply before the holiday weekend"):
        print(r)

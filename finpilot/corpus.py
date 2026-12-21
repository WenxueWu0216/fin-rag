"""Load the chunk corpus: news chunks plus SEC filing chunks when they have been built.

Chunk IDs:
  news  "<article row>_<n>"          e.g. "905_0"
  sec   "sec_<accession>_<n>"        e.g. "sec_0000320193-23-000106_12"
Both end in "_<n>", so the document ID is everything before the last underscore.
"""

import json

import numpy as np

from finpilot.config import CHUNKS_PATH, EMB_PATH, SEC_CHUNKS_PATH, SEC_EMB_PATH

# (chunks file, embeddings file) per source, in a fixed order so rows line up
SOURCES = [(CHUNKS_PATH, EMB_PATH), (SEC_CHUNKS_PATH, SEC_EMB_PATH)]


def doc_id(chunk_id):
    """'905_0' -> '905', 'sec_0000320193-23-000106_12' -> 'sec_0000320193-23-000106'."""
    return chunk_id.rsplit("_", 1)[0]


def _with_defaults(c):
    c.setdefault("source", "news")
    c.setdefault("section", None)
    c.setdefault("doc_id", doc_id(c["chunk_id"]))
    return c


def load_chunks():
    """All chunks, news first. Sources whose file does not exist are skipped."""
    chunks = []
    for path, _ in SOURCES:
        if path.exists():
            chunks += [_with_defaults(json.loads(line)) for line in open(path)]
    return chunks


def load_embeddings():
    """Embeddings in the same row order as load_chunks()."""
    parts = []
    for path, emb_path in SOURCES:
        if not path.exists():
            continue
        emb = np.load(emb_path)
        n = sum(1 for _ in open(path))
        if len(emb) != n:
            raise ValueError(f"{path.name}: {n} chunks but {len(emb)} embeddings in {emb_path.name}; rebuild embeddings")
        parts.append(emb)
    return np.vstack(parts)


def matches(chunk, ticker=None, source=None, date_from=None, date_to=None):
    """Metadata filter shared by all retrievers. Dates are 'YYYY-MM-DD' strings, inclusive."""
    day = str(chunk["date"])[:10]
    return (
        (ticker is None or chunk["ticker"] == ticker)
        and (source is None or chunk["source"] == source)
        and (date_from is None or day >= date_from)
        and (date_to is None or day <= date_to)
    )

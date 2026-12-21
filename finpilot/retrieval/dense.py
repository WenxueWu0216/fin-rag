import numpy as np
from sentence_transformers import SentenceTransformer

from finpilot.config import EMBED_MODEL
from finpilot.corpus import load_chunks, load_embeddings, matches

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

chunks = load_chunks()
emb = load_embeddings()
model = SentenceTransformer(EMBED_MODEL)

def search(query, k=5, **filters):
    q = model.encode(QUERY_PREFIX + query, normalize_embeddings=True)
    scores = emb @ q
    if any(v is not None for v in filters.values()):
        keep = np.array([matches(c, **filters) for c in chunks])
        scores = np.where(keep, scores, -np.inf)
        k = min(k, int(keep.sum()))
    top = np.argsort(-scores)[:k]
    return [(chunks[i]["chunk_id"], round(float(scores[i]), 3), chunks[i]["ticker"], chunks[i]["title"]) for i in top]

if __name__ == "__main__":
    for r in search("stocks fell sharply before the holiday weekend"):
        print(r)
        

from rank_bm25 import BM25Okapi
import re

from finpilot.corpus import load_chunks, matches

chunks = load_chunks()
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())
tokenized = [tokenize(c["index_text"]) for c in chunks]
bm25 = BM25Okapi(tokenized)

def search(query, k=5, **filters):
    """filters: ticker, source, date_from, date_to (see corpus.matches)."""
    scores = bm25.get_scores(tokenize(query))
    idx = range(len(chunks))
    if any(v is not None for v in filters.values()):
        idx = [i for i in idx if matches(chunks[i], **filters)]
    top = sorted(idx, key=lambda i: scores[i], reverse=True)[:k]
    return [(chunks[i]["chunk_id"], round(scores[i], 2), chunks[i]["ticker"], chunks[i]["title"]) for i in top]

if __name__ == "__main__":
    for r in search("Apple earnings beat expectations"):
        print(r)

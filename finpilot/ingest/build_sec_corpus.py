"""Chunk parsed SEC filings (data/sec/parsed/) into data/sec_chunks.jsonl.

Chunks never cross a section boundary. IDs are sec_<accession>_<n>, n counted within
the filing in a fixed section order, so they do not depend on which other filings exist.
Run from the repo root: python -m finpilot.ingest.build_sec_corpus
"""

import json
import re
from collections import Counter

from finpilot.config import SEC_CHUNKS_PATH, SEC_DIR


def chunk_text(text, size=200, overlap=50):
    """Same window as the news chunker (200 words, 50 overlap), but keeps line breaks so table rows stay apart."""
    tokens = re.findall(r"\S+\s*", text)
    chunks = []
    for start in range(0, len(tokens), size - overlap):
        chunks.append("".join(tokens[start:start + size]).strip())
        if start + size >= len(tokens):
            break
    return chunks


def main():
    filings = [json.loads(l) for l in open(SEC_DIR / "filings.jsonl")]
    counts = Counter()
    with open(SEC_CHUNKS_PATH, "w") as f:
        for meta in filings:
            doc = json.loads((SEC_DIR / "parsed" / f"{meta['accession']}.json").read_text())
            title = f"{doc['company']} {doc['form']} for period ended {doc['period']}"
            n = 0
            for s in doc["sections"]:
                for c in chunk_text(s["text"]):
                    rec = {"chunk_id": f"sec_{doc['accession']}_{n}", "doc_id": f"sec_{doc['accession']}",
                           "source": "sec", "section": s["section"], "form": doc["form"], "period": doc["period"],
                           "ticker": doc["ticker"], "date": doc["filed"], "title": title, "text": c,
                           "index_text": f"[{doc['filed']} | {doc['ticker']}] {title} | {s['section']}\n{c}"}
                    f.write(json.dumps(rec) + "\n")
                    n += 1
            counts[(doc["ticker"], doc["form"])] += n
    print(f"{sum(counts.values())} SEC chunks -> {SEC_CHUNKS_PATH}")


if __name__ == "__main__":
    main()

"""Chunk parsed SEC filings (data/sec/parsed/) into data/sec_chunks.jsonl.

Chunks never cross a section boundary. IDs are sec_<accession>_<n>, n counted within
the filing in a fixed section order, so they do not depend on row order in any file.

Repeated boilerplate is dropped: a paragraph of MIN_DUP_WORDS+ words that already appeared,
word for word, in an earlier filing of the same company is skipped (10-Qs often repeat the
full 10-K risk factors). Each fact then lives in the first filing that stated it.
Run from the repo root: python -m finpilot.ingest.build_sec_corpus [--keep-duplicates]
"""

import argparse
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


MIN_DUP_WORDS = 30  # shorter lines (table rows, headings) repeat legitimately and are kept


def _key(paragraph):
    return re.sub(r"\W+", " ", paragraph.lower()).strip()


def dedupe(text, seen):
    """Drop paragraphs already in seen; return the kept text and the paragraph keys it adds."""
    kept, new = [], set()
    for p in text.split("\n"):
        k = _key(p)
        if len(p.split()) >= MIN_DUP_WORDS:
            if k in seen:
                continue
            new.add(k)
        kept.append(p)
    return "\n".join(kept), new


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-duplicates", action="store_true", help="ablation: do not drop repeated paragraphs")
    args = parser.parse_args()

    filings = [json.loads(l) for l in open(SEC_DIR / "filings.jsonl")]
    filings.sort(key=lambda m: (m["ticker"], m["filed"], m["accession"]))  # earliest filing keeps a paragraph
    counts, words_in, words_out = Counter(), 0, 0
    seen = {}  # ticker -> paragraph keys from earlier filings
    with open(SEC_CHUNKS_PATH, "w") as f:
        for meta in filings:
            doc = json.loads((SEC_DIR / "parsed" / f"{meta['accession']}.json").read_text())
            title = f"{doc['company']} {doc['form']} for period ended {doc['period']}"
            company_seen = seen.setdefault(doc["ticker"], set())
            added = set()
            n = 0
            for s in doc["sections"]:
                text = s["text"]
                words_in += len(text.split())
                if not args.keep_duplicates:
                    text, new = dedupe(text, company_seen)
                    added |= new
                    if len(text.split()) < 20:
                        continue  # nothing new in this section
                words_out += len(text.split())
                for c in chunk_text(text):
                    rec = {"chunk_id": f"sec_{doc['accession']}_{n}", "doc_id": f"sec_{doc['accession']}",
                           "source": "sec", "section": s["section"], "form": doc["form"], "period": doc["period"],
                           "ticker": doc["ticker"], "date": doc["filed"], "title": title, "text": c,
                           "index_text": f"[{doc['filed']} | {doc['ticker']}] {title} | {s['section']}\n{c}"}
                    f.write(json.dumps(rec) + "\n")
                    n += 1
            company_seen |= added
            counts[(doc["ticker"], doc["form"])] += n
    print(f"words kept {words_out:,} of {words_in:,} ({words_out / words_in:.1%}) after dropping repeated paragraphs")
    print(f"{sum(counts.values())} SEC chunks -> {SEC_CHUNKS_PATH}")


if __name__ == "__main__":
    main()

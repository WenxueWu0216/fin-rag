"""Find chunks when writing eval questions and labeling gold chunk IDs.

  python -m finpilot.eval.find_chunks search "Alcoa third quarter 2020 revenue" [--ticker AA] [--year 2020] [-n 10]
  python -m finpilot.eval.find_chunks exact "$1.04 billion" [--and "GoDaddy"]
  python -m finpilot.eval.find_chunks article 1066          # list every chunk of one article or filing
  python -m finpilot.eval.find_chunks article sec_0001675149-23-000012
  python -m finpilot.eval.find_chunks show 157_0            # print one chunk in full

`search` ranks with BM25 to help you find candidate articles. Use `exact` on the answer
itself (a number or name) to list EVERY chunk that states the fact: a gold set built only
from BM25 results would favor BM25 in the eval.
"""

import argparse
import re

from finpilot.corpus import load_chunks

chunks = load_chunks()
by_id = {c["chunk_id"]: c for c in chunks}


def show_row(c, needle=None, width=220):
    text = c["text"]
    start = 0
    if needle:
        pos = text.lower().find(needle.lower())
        start = max(0, pos - width // 3) if pos >= 0 else 0
    snippet = text[start:start + width].replace("\n", " ")
    section = f" | {c['section']}" if c["section"] else ""
    print(f"{c['chunk_id']:>8}  {c['date'][:10]}  {c['ticker']:<5} {c['title'][:70]}{section}")
    print(f"          ...{snippet}...")


def matches_filters(c, args):
    return ((not args.ticker or c["ticker"] == args.ticker) and (not args.year or c["date"].startswith(str(args.year)))
            and (not args.source or c["source"] == args.source))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["search", "exact", "article", "show"])
    p.add_argument("query")
    p.add_argument("--and", dest="also", action="append", default=[], help="exact: also require this text")
    p.add_argument("--ticker")
    p.add_argument("--year", type=int)
    p.add_argument("--source", choices=["news", "sec"])
    p.add_argument("-n", type=int, default=10)
    args = p.parse_args()

    if args.mode == "show":
        c = by_id[args.query]
        print(f"{c['chunk_id']}  {c['date']}  {c['ticker']}  {c['title']}  {c['section'] or ''}\n\n{c['text']}")
    elif args.mode == "article":
        for c in chunks:
            if c["doc_id"] == args.query:
                show_row(c, width=160)
    elif args.mode == "exact":
        needles = [args.query] + args.also
        hits = [c for c in chunks if matches_filters(c, args) and all(n.lower() in c["text"].lower() for n in needles)]
        for c in hits:
            show_row(c, args.query)
        print(f"\n{len(hits)} chunk(s) contain all of {needles}")
    else:
        from finpilot.retrieval import bm25

        scores = bm25.bm25.get_scores(bm25.tokenize(args.query))
        order = sorted(range(len(chunks)), key=lambda i: -scores[i])
        shown = 0
        for i in order:
            if matches_filters(chunks[i], args):
                show_row(chunks[i], next(iter(re.findall(r"\w+", args.query)), None))
                shown += 1
                if shown == args.n:
                    break
        if shown == 0:
            print("no chunks match the --ticker/--year/--source filters")


if __name__ == "__main__":
    main()

"""Eval set format (v2), loader and validator.

One JSON object per line:
  id        unique string, e.g. "a01"
  question  the question text
  type      "single_fact" | "multi_doc" | "unanswerable"
  gold      list of requirement groups; each group lists every chunk ID that states
            one fact the answer needs. single_fact: 1 group, multi_doc: >= 2 groups
            from different articles, unanswerable: [].
  answer    short reference answer (null for unanswerable)
  source    who wrote the question: "auto_v1" | "v1_handwritten" | "claude" | "human"
  notes     optional free text

The v1 file (rag_questions.jsonl: question / gold / answerable) is converted on load,
so the same metrics code can score both sets.

Validate from the repo root:  python -m finpilot.eval.evalset evalsets/v2
"""

import json
import re
import sys
from pathlib import Path

from finpilot.corpus import doc_id

TYPES = ("single_fact", "multi_doc", "unanswerable")
STOP = set(
    "the a an of in on for to and or was were is are what which who how did does do by with "
    "as at from its it that this than be been has have had according".split()
)


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _from_v1(row, i):
    """Convert a v1 row (question / gold / answerable) to the v2 schema."""
    return {
        "id": f"v1_{i:02d}",
        "question": row["question"],
        "type": "single_fact" if row["answerable"] else "unanswerable",
        "gold": [[row["gold"]]] if row["answerable"] else [],
        "answer": None,
        "source": "auto_v1" if row["answerable"] else "v1_handwritten",
        "notes": "",
    }


def load(path):
    """Load a v2 directory (all *.jsonl files, sorted) or a single v1/v2 .jsonl file."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    rows = []
    for f in files:
        for i, line in enumerate(open(f)):
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(_from_v1(row, len(rows)) if "answerable" in row else row)
    return rows


def longest_shared_ngram(question, text):
    """Length of the longest run of consecutive question words that also appears in text."""
    q, t = _tokens(question), " " + " ".join(_tokens(text)) + " "
    best = 0
    for i in range(len(q)):
        j = i + best + 1
        while j <= len(q) and " " + " ".join(q[i:j]) + " " in t:
            best, j = j - i, j + 1
    return best


def validate(rows, chunks):
    """Return (errors, warnings) as lists of strings. chunks: chunk_id -> chunk dict."""
    errors, warnings = [], []
    seen_ids, seen_q = set(), set()
    for r in rows:
        rid = r.get("id", "?")
        for field in ("id", "question", "type", "gold", "source"):
            if field not in r:
                errors.append(f"{rid}: missing field '{field}'")
        if errors and errors[-1].startswith(f"{rid}: missing"):
            continue
        if rid in seen_ids:
            errors.append(f"{rid}: duplicate id")
        seen_ids.add(rid)
        qkey = " ".join(_tokens(r["question"]))
        if qkey in seen_q:
            errors.append(f"{rid}: duplicate question")
        seen_q.add(qkey)
        if r["type"] not in TYPES:
            errors.append(f"{rid}: type must be one of {TYPES}")
            continue
        gold = r["gold"]
        if not isinstance(gold, list) or not all(isinstance(g, list) and g for g in gold):
            errors.append(f"{rid}: gold must be a list of non-empty lists of chunk IDs")
            continue
        for cid in (c for g in gold for c in g):
            if cid not in chunks:
                errors.append(f"{rid}: unknown chunk ID {cid}")
        if r["type"] == "unanswerable":
            if gold:
                errors.append(f"{rid}: unanswerable questions must have gold = []")
            continue
        if not r.get("answer"):
            errors.append(f"{rid}: answerable questions need a reference answer")
        if r["type"] == "single_fact" and len(gold) != 1:
            errors.append(f"{rid}: single_fact needs exactly 1 gold group (got {len(gold)})")
        if r["type"] == "multi_doc":
            if len(gold) < 2:
                errors.append(f"{rid}: multi_doc needs >= 2 gold groups")
            # Each group must be satisfiable only from its own article(s): groups that share
            # an article do not force the retriever to find a second document.
            articles = [{doc_id(c) for c in g} for g in gold]
            for a in range(len(articles)):
                for b in range(a + 1, len(articles)):
                    if articles[a] & articles[b]:
                        errors.append(f"{rid}: gold groups {a} and {b} share an article")
        gold_text = " ".join(chunks[c]["text"] for g in gold for c in g if c in chunks)
        n = longest_shared_ngram(r["question"], gold_text)
        if n >= 5:
            warnings.append(f"{rid}: question shares a {n}-word run with its gold text (copied wording?)")
    return errors, warnings


if __name__ == "__main__":
    from finpilot.corpus import load_chunks

    target = sys.argv[1] if len(sys.argv) > 1 else "evalsets/v2"
    rows = load(target)
    chunks = {c["chunk_id"]: c for c in load_chunks()}
    errors, warnings = validate(rows, chunks)
    counts = {t: sum(r.get("type") == t for r in rows) for t in TYPES}
    print(f"{len(rows)} questions: {counts}")
    for w in warnings:
        print("WARNING", w)
    for e in errors:
        print("ERROR  ", e)
    sys.exit(1 if errors else 0)

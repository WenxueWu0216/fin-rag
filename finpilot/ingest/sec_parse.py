"""Parse 10-K / 10-Q HTML into clean text split by section (Item 1A, Item 7, ...).

Tables: data tables are kept, one row per line as "cell | cell | cell", with the
"$", "%" and ")" cells that EDGAR splits off merged back into their numbers.
Layout tables (one usable column, often used for headings or bullets) become plain text.
Only sections in KEEP are written; Item 8 (financial statements and notes) is skipped
because it would outweigh everything else in the corpus.

Run from the repo root: python -m finpilot.ingest.sec_parse [--samples 5]
"""

import argparse
import json
import random
import re
from collections import Counter

from bs4 import BeautifulSoup

from finpilot.config import SEC_DIR

KEEP = {
    "10-K": {
        "1": "Item 1. Business",
        "1A": "Item 1A. Risk Factors",
        "1C": "Item 1C. Cybersecurity",
        "3": "Item 3. Legal Proceedings",
        "7": "Item 7. Management's Discussion and Analysis",
        "7A": "Item 7A. Quantitative and Qualitative Disclosures About Market Risk",
    },
    "10-Q": {
        "I-2": "Part I Item 2. Management's Discussion and Analysis",
        "I-3": "Part I Item 3. Quantitative and Qualitative Disclosures About Market Risk",
        "II-1": "Part II Item 1. Legal Proceedings",
        "II-1A": "Part II Item 1A. Risk Factors",
    },
}

BLOCK_TAGS = ["p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"]
ITEM_RE = re.compile(r"^item\s*(\d{1,2}[a-c]?)\b\s*[.:\-\u2013\u2014]?\s*(.*)$", re.I)
PART_RE = re.compile(r"^part\s+(iv|i{1,3})\b", re.I)


def _clean(s):
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip()


def _table_rows(table):
    rows = []
    for tr in table.find_all("tr"):
        cells = [_clean(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
        merged = []
        for c in cells:
            if not c:
                continue
            if merged and (c in (")", "%", ")%", "%)") or merged[-1] in ("$", "(", "$(")):
                merged[-1] += c
            else:
                merged.append(c)
        if merged:
            rows.append(merged)
    return rows


def html_to_lines(html):
    soup = BeautifulSoup(html, "lxml")
    for el in soup.find_all(["script", "style", "ix:header"]):
        el.decompose()
    for el in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        el.decompose()
    for table in soup.find_all("table"):
        rows = _table_rows(table)
        if max((len(r) for r in rows), default=0) <= 1:
            text = "\n".join(" ".join(r) for r in rows)  # layout table
        else:
            text = "\n".join(" | ".join(r) for r in rows)
        table.replace_with(soup.new_string("\n" + text + "\n"))
    for el in soup.find_all(BLOCK_TAGS):
        el.append("\n")
    lines = [_clean(l) for l in soup.get_text("").split("\n")]
    lines = [l for l in lines if l]
    # Running headers/footers and page numbers repeat on every page
    counts = Counter(l for l in lines if len(l) < 80)
    return [l for l in lines
            if not (counts[l] > 5 and not ITEM_RE.match(l) and not PART_RE.match(l))
            and not re.fullmatch(r"(page\s*)?\d{1,3}|table of contents", l, re.I)]


def split_sections(lines, form):
    """Return {section key: [lines]}. A key's longest span wins, which skips the table of contents."""
    heads, part = [], None
    for i, l in enumerate(lines):
        if len(l) > 150:
            continue
        m = PART_RE.match(l)
        if m:
            part = m.group(1).upper()
            heads.append((i, None))
            continue
        m = ITEM_RE.match(l)
        if m:
            item = m.group(1).upper()
            heads.append((i, f"{part}-{item}" if form == "10-Q" else item))
    best = {}
    for (start, key), (end, _) in zip(heads, heads[1:] + [(len(lines), None)]):
        if key in KEEP[form] and end - start > len(best.get(key, [])):
            best[key] = lines[start:end]
    return best


def parse_filing(meta):
    html = (SEC_DIR / meta["path"]).read_bytes()
    sections = split_sections(html_to_lines(html), meta["form"])
    out = []
    for key, name in KEEP[meta["form"]].items():  # fixed order keeps chunk numbering stable
        if key in sections:
            body = sections[key][1:]  # drop the heading line itself
            if body and len(body[0]) < 120 and not body[0].endswith("."):
                body = body[1:]  # heading title split onto its own line, e.g. "RISK FACTORS"
            text = "\n".join(body)
            if len(text.split()) >= 20:
                out.append({"key": key, "section": name, "text": text})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=0, help="print N random parsed sections and exit")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    filings = [json.loads(l) for l in open(SEC_DIR / "filings.jsonl")]
    out_dir = SEC_DIR / "parsed"
    out_dir.mkdir(exist_ok=True)
    stats = []
    for f in filings:
        path = out_dir / f"{f['accession']}.json"
        if not path.exists():
            path.write_text(json.dumps({**f, "sections": parse_filing(f)}))
        doc = json.loads(path.read_text())
        found = [s["key"] for s in doc["sections"]]
        missing = [k for k in KEEP[f["form"]] if k not in found and k != "1C"]
        stats.append((f["ticker"], f["form"], f["period"], len(found), missing,
                      sum(len(s["text"].split()) for s in doc["sections"])))

    for ticker, form, period, n, missing, words in stats:
        flag = f"  missing {missing}" if missing else ""
        print(f"{ticker:6s} {form} {period}  sections {n}  words {words:6d}{flag}")

    if args.samples:
        rng = random.Random(args.seed)
        docs = [json.loads((out_dir / f"{f['accession']}.json").read_text()) for f in filings]
        pool = [(d, s) for d in docs for s in d["sections"]]
        for d, s in rng.sample(pool, args.samples):
            words = s["text"].split()
            start = rng.randrange(max(1, len(words) - 250))
            print(f"\n=== {d['ticker']} {d['form']} {d['period']} {d['accession']} | {s['section']} ({len(words)} words)")
            print(_excerpt(s["text"], start))


def _excerpt(text, start_word, n=250):
    tokens = re.findall(r"\S+\s*", text)
    return "".join(tokens[start_word:start_word + n]).strip()


if __name__ == "__main__":
    main()

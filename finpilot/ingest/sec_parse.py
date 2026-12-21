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

import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from finpilot.config import SEC_DIR

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)  # inline XBRL is XHTML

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
# "Items 1 and 2. Business and Properties" (COP) counts as Item 1
ITEM_RE = re.compile(r"^items?\s*(\d{1,2}[a-c]?)(?:\s*(?:and|&)\s*\d{1,2}[a-c]?)?\b\s*[.:\-\u2013\u2014]?\s*(.*)$", re.I)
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
    # Page furniture: page numbers, and running headers/footers that repeat on many pages
    # ("Apple Inc. | 2021 Form 10-K | 5"). Other repeated lines are kept on purpose:
    # table header rows ("$ in millions | 2021 | 2020") and subheadings repeat legitimately.
    # A short plain line seen more than 20 times is a running header ("ConocoPhillips").
    counts = Counter(_page_key(l) for l in lines if len(l) < 100)
    return [l for l in lines
            if not PAGE_NUM_RE.fullmatch(l)
            and not (len(l) < 100 and counts[_page_key(l)] > 5 and FURNITURE_RE.search(l))
            and not (len(l) < 60 and counts[_page_key(l)] > 20 and " | " not in l and l[-1] not in ".:")]


PAGE_NUM_RE = re.compile(r"(page\s*)?(\d{1,3}|[ivx]{1,5})|table of contents", re.I)
FURNITURE_RE = re.compile(r"form\s*10-[kq]|^\d{4}\s+10-[kq]$|table of contents|index to |and subsidiaries$", re.I)


def _page_key(line):
    return re.sub(r"\d+", "#", line.lower())


def split_sections(lines, form):
    """Return {section key: [lines]}. A key's longest span wins, which skips the table of contents."""
    heads, part, last_num = [], None, 0
    for i, l in enumerate(lines):
        if len(l) > 150:
            continue
        m = PART_RE.match(l)
        if m:
            if m.group(1).upper() != part:
                part = m.group(1).upper()
                heads.append((i, None))
            last_num = 0
            continue
        m = ITEM_RE.match(l)
        if m:
            num = int(re.match(r"\d+", m.group(1)).group())
            if form == "10-Q" and num < last_num:
                # item numbers restart without a "Part" line (COP 10-Q body): next part
                part = "II" if part == "I" else "I"
            last_num = num
            key = f"{part}-{m.group(1).upper()}" if form == "10-Q" else m.group(1).upper()
            if not heads or heads[-1][1] != key:  # running page headers repeat the current item
                heads.append((i, key))
    best = {}
    for (start, key), (end, _) in zip(heads, heads[1:] + [(len(lines), None)]):
        if key in KEEP[form] and end - start > len(best.get(key, [])):
            best[key] = lines[start:end]
    return best


def parse_filing(meta):
    html = (SEC_DIR / meta["path"]).read_bytes()
    sections = split_sections(html_to_lines(html), meta["form"])
    out, short = [], []
    for key, name in KEEP[meta["form"]].items():  # fixed order keeps chunk numbering stable
        if key not in sections:
            continue
        head, body = sections[key][0], sections[key][1:]
        if body and not ITEM_RE.match(head).group(2) and len(body[0]) < 120:
            head, body = head + " " + body[0], body[1:]  # title on its own line: "Item 1A." / "Risk Factors"
        if key == "1C" and "cyber" not in head.lower():
            continue  # before FY2023 some filers (CAT) used 1C for executive officers
        while body and len(body[-1]) < 40 and (PART_RE.match(body[-1]) or ITEM_RE.match(body[-1])):
            body = body[:-1]  # running page header left at the end of the span
        text = "\n".join(_join_broken_lines(body))
        if len(text.split()) >= 20:
            out.append({"key": key, "section": name, "text": text})
        else:
            short.append(key)  # usually a one-line cross-reference ("see MD&A") or "None"
    return out, short


def _join_broken_lines(lines):
    """Rejoin sentences that the HTML split across lines (COP puts each visual line in its own div)."""
    out = []
    for l in lines:
        if (out and l[0].islower() and " | " not in l and " | " not in out[-1]
                and not out[-1].endswith((".", ":", ";", "!", "?"))):
            out[-1] += " " + l
        else:
            out.append(l)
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
            sections, short = parse_filing(f)
            path.write_text(json.dumps({**f, "sections": sections, "short": short}))
        doc = json.loads(path.read_text())
        found = [s["key"] for s in doc["sections"]]
        missing = [k for k in KEEP[f["form"]] if k not in found + doc["short"] and k != "1C"]
        stats.append((f["ticker"], f["form"], f["period"], found, doc["short"], missing,
                      sum(len(s["text"].split()) for s in doc["sections"])))

    print("ticker form period      words   kept sections / short (<20 words) / heading not found")
    for ticker, form, period, found, short, missing, words in stats:
        print(f"{ticker:6s} {form} {period} {words:6d}  {','.join(found):24s} "
              f"short:{','.join(short) or '-':10s} missing:{','.join(missing) or '-'}")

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

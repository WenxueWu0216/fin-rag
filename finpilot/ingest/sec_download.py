"""Download 10-K and 10-Q filings from SEC EDGAR into data/sec/.

Layout:
  data/sec/company_tickers.json          ticker -> CIK map
  data/sec/submissions/CIK##########.json   filing index per company (+ older pages)
  data/sec/raw/<TICKER>/<accession>.htm  primary filing document
  data/sec/filings.jsonl                 one metadata row per downloaded filing

Reruns skip every file that already exists; files are written via a temp file and
renamed, so an interrupted download is never mistaken for a finished one.
Run from the repo root: python -m finpilot.ingest.sec_download
"""

import argparse
import json
import time

import requests

from finpilot.config import SEC_DIR, SEC_USER_AGENT

# 16 companies, at least one per GICS sector; AA, A and AAL also appear in the news corpus
COMPANIES = {
    "AA": "Materials", "A": "Health Care", "JNJ": "Health Care", "AAL": "Industrials",
    "CAT": "Industrials", "AAPL": "Information Technology", "MSFT": "Information Technology",
    "GOOGL": "Communication Services", "GS": "Financials", "V": "Financials",
    "COP": "Energy", "KO": "Consumer Staples", "WMT": "Consumer Staples",
    "AMZN": "Consumer Discretionary", "NEE": "Utilities", "PLD": "Real Estate",
}
FORMS = ("10-K", "10-Q")  # amendments (10-K/A) are skipped
# Period of report in this window: 3 fiscal years that overlap the news corpus (ends 2023)
PERIOD_FROM, PERIOD_TO = "2021-01-01", "2023-12-31"

MIN_INTERVAL = 0.15  # seconds between requests: about 6.7/s, under SEC's 10/s limit
_last_request = 0.0


def get(url):
    global _last_request
    wait = MIN_INTERVAL - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    for attempt in range(4):
        _last_request = time.monotonic()
        r = requests.get(url, headers={"User-Agent": SEC_USER_AGENT}, timeout=60)
        if r.status_code in (429, 500, 502, 503):
            time.sleep(2 ** attempt * 5)  # back off on throttling or server errors
            continue
        r.raise_for_status()
        return r.content
    r.raise_for_status()


def cached(path, url):
    """Return the bytes at path, downloading url first if the file is missing."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(get(url))
        tmp.rename(path)
    return path.read_bytes()


def cik_map():
    data = json.loads(cached(SEC_DIR / "company_tickers.json", "https://www.sec.gov/files/company_tickers.json"))
    return {row["ticker"]: row["cik_str"] for row in data.values()}


def filing_index(cik):
    """All filings of a company as column dicts; 'recent' holds ~1000, older ones are in extra pages."""
    name = f"CIK{cik:010d}.json"
    sub = json.loads(cached(SEC_DIR / "submissions" / name, f"https://data.sec.gov/submissions/{name}"))
    pages = [sub["filings"]["recent"]]
    for f in sub["filings"].get("files", []):
        if f["filingTo"] < PERIOD_FROM:  # page holds only filings made before the window
            continue
        pages.append(json.loads(cached(SEC_DIR / "submissions" / f["name"],
                                       f"https://data.sec.gov/submissions/{f['name']}")))
    return sub["name"], pages


def select_filings(ticker, cik):
    company, pages = filing_index(cik)
    out = []
    for p in pages:
        for i, form in enumerate(p["form"]):
            period = p["reportDate"][i]
            if form in FORMS and PERIOD_FROM <= period <= PERIOD_TO and p["primaryDocument"][i]:
                out.append({
                    "ticker": ticker, "cik": cik, "company": company, "form": form,
                    "accession": p["accessionNumber"][i], "filed": p["filingDate"][i],
                    "period": period, "primary_doc": p["primaryDocument"][i],
                })
    return sorted(out, key=lambda f: f["period"])


def main():
    if not SEC_USER_AGENT:
        raise SystemExit('Set SEC_USER_AGENT="FinPilot research you@example.com" in .env (SEC requires a contact)')
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="*", default=list(COMPANIES))
    args = parser.parse_args()

    ciks = cik_map()
    rows = []
    for ticker in args.tickers:
        filings = select_filings(ticker, ciks[ticker])
        for f in filings:
            path = SEC_DIR / "raw" / ticker / f"{f['accession']}.htm"
            url = (f"https://www.sec.gov/Archives/edgar/data/{f['cik']}/"
                   f"{f['accession'].replace('-', '')}/{f['primary_doc']}")
            cached(path, url)
            rows.append({**f, "sector": COMPANIES.get(ticker), "path": str(path.relative_to(SEC_DIR)), "url": url})
        counts = {form: sum(f["form"] == form for f in filings) for form in FORMS}
        print(f"{ticker:6s} {counts}")

    # keep rows of tickers not downloaded in this run, so --tickers never drops other companies
    index = SEC_DIR / "filings.jsonl"
    if index.exists():
        done = set(args.tickers)
        rows = [r for r in map(json.loads, index.read_text().splitlines()) if r["ticker"] not in done] + rows
        order = {t: i for i, t in enumerate(COMPANIES)}
        rows.sort(key=lambda r: (order.get(r["ticker"], len(order)), r["period"]))
    with open(index, "w") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")
    print(f"{len(rows)} filings indexed in {index}")


if __name__ == "__main__":
    main()

"""API filter tests against the real corpus (needs data/ built and loaded into Postgres: hybrid uses pgvector).

Run from the repo root: python -m pytest tests/test_api_filters.py -q
"""

import pytest
from fastapi.testclient import TestClient

from finpilot.api.app import app
from finpilot.retrieval.rerank import id2chunk

client = TestClient(app)
METHODS = ["bm25", "dense", "hybrid", "rerank"]


def hits(**params):
    r = client.get("/search", params=params)
    assert r.status_code == 200, r.text
    return [id2chunk[h["chunk_id"]] for h in r.json()]


@pytest.mark.parametrize("method", METHODS)
def test_ticker_and_source(method):
    out = hits(q="iPhone net sales", k=10, method=method, ticker="aapl", source="sec")
    assert len(out) == 10  # lowercase ticker is normalized; filter leaves plenty of rows
    assert all(c["ticker"] == "AAPL" and c["source"] == "sec" for c in out)


@pytest.mark.parametrize("method", METHODS)
def test_date_range(method):
    out = hits(q="aluminum prices", k=10, method=method, source="news",
               date_from="2022-01-01", date_to="2022-12-31")
    assert out
    assert all("2022-01-01" <= str(c["date"])[:10] <= "2022-12-31" and c["source"] == "news" for c in out)


@pytest.mark.parametrize("method", METHODS)
def test_filter_matching_nothing(method):
    assert hits(q="revenue", k=5, method=method, ticker="ZZZZ") == []


def test_unfiltered_returns_both_sources():
    out = hits(q="Alcoa aluminum shipments", k=30, method="bm25")
    assert {c["source"] for c in out} == {"news", "sec"}


def test_bad_filter_values_rejected():
    assert client.get("/search", params={"q": "x", "source": "blog"}).status_code == 422
    assert client.get("/search", params={"q": "x", "date_from": "2022-13-01"}).status_code == 422

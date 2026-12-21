from datetime import date
from typing import Literal

import anthropic
from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from finpilot.generation.rag import answer, client
from finpilot.retrieval import bm25, dense, hybrid, rerank

METHODS = {
    "bm25": bm25.search,
    "dense": dense.search,
    "hybrid": hybrid.search,
    "rerank": rerank.search,
}

app = FastAPI(title="fin-rag", version="0.1.0")


class Hit(BaseModel):
    chunk_id: str
    score: float
    ticker: str
    title: str


class Filters(BaseModel):
    ticker: str | None = Field(default=None, max_length=10)
    source: Literal["news", "sec"] | None = None
    date_from: date | None = None
    date_to: date | None = None

    def as_kwargs(self):
        # Retrievers compare 'YYYY-MM-DD' strings
        d = self.model_dump(include=set(Filters.model_fields))
        for key in ("date_from", "date_to"):
            d[key] = d[key].isoformat() if d[key] else None
        if d["ticker"]:
            d["ticker"] = d["ticker"].upper()
        return d


class AskRequest(Filters):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=10, ge=1, le=20)


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    invalid_citations: list[str]
    sources: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/search", response_model=list[Hit])
def search(
    q: str = Query(min_length=1, max_length=500),
    k: int = Query(5, ge=1, le=30),
    method: Literal["bm25", "dense", "hybrid", "rerank"] = "rerank",
    filters: Filters = Depends(),
):
    results = METHODS[method](q, k=k, **filters.as_kwargs())
    return [Hit(chunk_id=r[0], score=r[1], ticker=r[2], title=r[3]) for r in results]


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    # Without credentials the SDK raises a bare TypeError at request time, which
    # would surface as an opaque 500; report the configuration problem instead.
    # client.credentials covers an `ant auth login` profile or workload identity.
    if not (client.api_key or client.auth_token or client.credentials):
        raise HTTPException(status_code=503, detail="LLM not configured: run `ant auth login` or set ANTHROPIC_API_KEY")
    try:
        out = answer(req.question, k=req.k, **req.as_kwargs())
    except anthropic.APIError as e:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {type(e).__name__}")
    return AskResponse(
        answer=out["answer"],
        citations=out["citations"],
        invalid_citations=out["invalid_citations"],
        sources=out["sources"],
    )
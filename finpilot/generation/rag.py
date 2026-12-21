import re, sys
import anthropic

from finpilot.config import LLM_MODEL
from finpilot.retrieval.rerank import search, id2chunk

client = anthropic.Anthropic()

# News IDs look like 1847_0, SEC filing IDs like sec_0000320193-23-000106_12
CHUNK_ID_RE = r"(?:sec_\d{10}-\d{2}-\d{6}|\d+)_\d+"

SYSTEM = """You are a financial analyst. Answer the question using ONLY the provided excerpts from financial news and SEC filings.
Cite every claim with the excerpt ID in square brackets, like [1847_0] or [sec_0000320193-23-000106_12].
If the excerpts don't contain the answer, say "I don't have enough information to answer."
Do not use outside knowledge."""

def build_context(results):
    blocks = []
    for r in results:
        c = id2chunk[r[0]]
        section = f" - {c['section']}" if c.get("section") else ""
        blocks.append(f"[{c['chunk_id']}] ({c['date']}, {c['ticker']}) {c['title']}{section}\n{c['text']}")
    return "\n\n".join(blocks)

def answer(question, k=10, **filters):
    results = search(question, k=k, **filters)
    context = build_context(results)
    msg = client.messages.create(
        model=LLM_MODEL,
        max_tokens=500,
        system=SYSTEM,
        extra_body={"temperature": 0},
        messages=[{"role": "user", "content": f"Excerpts:\n\n{context}\n\nQuestion: {question}"}],
    )
    text = msg.content[0].text
    cited = set(re.findall(rf"\[({CHUNK_ID_RE})\]", text))
    retrieved = {r[0] for r in results}
    return {
        "answer": text,
        "citations": sorted(cited),
        "invalid_citations": sorted(cited - retrieved),
        "sources": [r[0] for r in results],
        "context": context,
    }

if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "How did Alcoa perform in the third quarter?"
    out = answer(q)
    print(out["answer"])
    print("\ncitations:", out["citations"])
    print("invalid:", out["invalid_citations"])
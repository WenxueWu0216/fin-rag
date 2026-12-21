import argparse, json
import numpy as np
from sentence_transformers import SentenceTransformer

from finpilot.config import CHUNKS_PATH, EMB_PATH, EMBED_MODEL, SEC_CHUNKS_PATH, SEC_EMB_PATH

parser = argparse.ArgumentParser()
parser.add_argument("--source", choices=["news", "sec"], default="news")
args = parser.parse_args()
chunks_path, emb_path = (CHUNKS_PATH, EMB_PATH) if args.source == "news" else (SEC_CHUNKS_PATH, SEC_EMB_PATH)

chunks = [json.loads(l) for l in open(chunks_path)]
texts = [c["index_text"] for c in chunks]

model = SentenceTransformer(EMBED_MODEL)
emb = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

np.save(emb_path, emb.astype("float32"))
print(emb.shape)

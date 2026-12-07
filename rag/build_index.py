"""
Step 1 of RAG: turn Simple English Wikipedia into a search index.
Splits every article into passages of about 100 to 180 words, then turns each passage
into a vector of 384 numbers with a small embedding model. Similar meaning, similar vector.
Run:  python -m rag.build_index
Test: python -m rag.build_index --test      only 2,000 articles
"""
import torch   # must load first on Windows
import os
os.environ.setdefault("USE_TF", "0")            # skip TensorFlow, we only use PyTorch
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import json
import os
import re
import sys
import time

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from rag import INDEX_DIR, EMBED_MODEL

MIN_WORDS, MAX_WORDS = 100, 180


def split_article(title, text):
    """Group paragraphs into passages. Very long paragraphs are cut at sentence ends."""
    pieces = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        words = para.split()
        if len(words) <= MAX_WORDS:
            pieces.append(para)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buf = []
            for s in sentences:
                if buf and len(" ".join(buf + [s]).split()) > MAX_WORDS:
                    pieces.append(" ".join(buf))
                    buf = []
                buf.append(s)
            if buf:
                pieces.append(" ".join(buf))

    passages, buf = [], []
    for p in pieces:
        if buf and len(" ".join(buf + [p]).split()) > MAX_WORDS:
            passages.append(" ".join(buf))
            buf = []
        buf.append(p)
        if len(" ".join(buf).split()) >= MIN_WORDS:
            passages.append(" ".join(buf))
            buf = []
    if buf:
        tail = " ".join(buf)
        if passages and len(tail.split()) < 40:
            passages[-1] += " " + tail          # glue a short ending onto the passage before it
        else:
            passages.append(tail)
    return [{"title": title, "text": p} for p in passages if len(p.split()) >= 8]


def main():
    test = "--test" in sys.argv
    out = INDEX_DIR + ("_test" if test else "")
    os.makedirs(out, exist_ok=True)

    ds = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train")
    if test:
        ds = ds.select(range(2000))
    print(f"{len(ds):,} articles")

    # 1. Split into passages
    passages = []
    for row in tqdm(ds, desc="splitting"):
        passages += split_article(row["title"], row["text"])
    print(f"{len(passages):,} passages")
    with open(os.path.join(out, "passages.jsonl"), "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # 2. Embed. The title goes in front, so "Jawaharlal Nehru" sits next to his facts.
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL, device="cuda")
    model.half()
    texts = [f"{p['title']}: {p['text']}" for p in passages]
    t0 = time.time()
    emb = model.encode(texts, batch_size=256, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True)
    emb = emb.astype(np.float16)
    np.save(os.path.join(out, "embeddings.npy"), emb)
    print(f"embedded {len(texts):,} passages in {(time.time() - t0) / 60:.1f} min | "
          f"index size {emb.nbytes / 1e6:.0f} MB | saved to {out}")


if __name__ == "__main__":
    main()

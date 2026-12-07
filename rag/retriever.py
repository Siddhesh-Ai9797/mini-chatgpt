"""
Step 2 of RAG: find the passages closest in meaning to a question.
Test: python -m rag.retriever "Who was the first Prime Minister of India?"
"""
import torch   # must load first on Windows
import os
os.environ.setdefault("USE_TF", "0")            # skip TensorFlow, we only use PyTorch
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import json
import os
import sys

import numpy as np

from rag import INDEX_DIR, EMBED_MODEL, QUERY_PREFIX


class Retriever:
    def __init__(self, index_dir=INDEX_DIR, device="cuda"):
        from sentence_transformers import SentenceTransformer
        with open(os.path.join(index_dir, "passages.jsonl"), encoding="utf-8") as f:
            self.passages = [json.loads(line) for line in f]
        emb = np.load(os.path.join(index_dir, "embeddings.npy"))
        self.emb = torch.from_numpy(emb).to(device)            # about 0.3 GB on the GPU
        self.model = SentenceTransformer(EMBED_MODEL, device=device)
        self.model.half()
        self.device = device

    @torch.no_grad()
    def search(self, query, k=3):
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True,
                              convert_to_tensor=True).to(self.device, torch.float16)
        scores = (self.emb @ q[0]).float()                     # cosine similarity with every passage
        top = torch.topk(scores, k)
        return [{**self.passages[i], "score": round(s, 3)}
                for s, i in zip(top.values.tolist(), top.indices.tolist())]


if __name__ == "__main__":
    questions = sys.argv[1:] or [
        "Who was the first Prime Minister of India?",
        "What is the capital of Maharashtra?",
        "How much protein is in chicken?",
        "Why is the sky blue?",
        "Who painted the Mona Lisa?",
    ]
    r = Retriever()
    print(f"{len(r.passages):,} passages loaded\n")
    for q in questions:
        print(f"Q: {q}")
        for hit in r.search(q):
            print(f"  [{hit['score']}] {hit['title']}: {hit['text'][:160]}...")
        print()

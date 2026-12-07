"""
RAG check: for each test question, is the answer inside the passages search finds?
Prints the rank of the first passage that holds the answer, using plain search,
and again after a reranker reads the top 30 and puts them in a better order.
Run: python -m rag.diagnose
"""
import torch   # must load first on Windows
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import re

from rag.compare import QUESTIONS
from rag.retriever import Retriever

RERANK_MODEL = "BAAI/bge-reranker-base"
POOL = 30


def first_hit(hits, keys):
    for i, h in enumerate(hits):
        t = (h["title"] + " " + h["text"]).lower()
        if any(re.search(r"\b" + re.escape(k) + r"\b", t) for k in keys):
            return i + 1
    return None


def show(rank):
    return "missing" if rank is None else f"#{rank}"


def main():
    from sentence_transformers import CrossEncoder
    r = Retriever()
    rr = CrossEncoder(RERANK_MODEL, device="cuda", max_length=512)
    rr.model.half()
    in3_before = in3_after = n = 0
    for q, keys in QUESTIONS:
        hits = r.search(q, k=POOL)
        scores = rr.predict([(q, h["title"] + ": " + h["text"]) for h in hits])
        order = sorted(range(len(hits)), key=lambda i: -scores[i])
        ranked = [hits[i] for i in order]
        top = float(scores[order[0]])
        print(f"\nQ: {q}")
        if keys != ["NOT_FOUND"]:
            b, a = first_hit(hits, keys), first_hit(ranked, keys)
            n += 1
            in3_before += b is not None and b <= 3
            in3_after += a is not None and a <= 3
            print(f"   answer found at: search {show(b)} | reranked {show(a)} | best rerank score {top:.2f}")
        else:
            print(f"   no answer exists | best rerank score {top:.2f}")
        for h, i in zip(ranked[:3], order[:3]):
            print(f"     {scores[i]:.2f} {h['title']}: {h['text'][:90]}")
    print(f"\nanswer in top 3, plain search: {in3_before}/{n}")
    print(f"answer in top 3, reranked:     {in3_after}/{n}")


if __name__ == "__main__":
    main()

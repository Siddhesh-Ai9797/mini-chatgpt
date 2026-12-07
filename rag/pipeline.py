"""
The full Medhaxis answer path, three steps:
  1. Search Wikipedia, then a reranker scores how well the best passages match the question.
     If nothing matches well, skip the passages and answer from memory. The model itself
     is trained to refuse live, personal and future questions.
  2. Otherwise read only the single best passage and answer from it.
  3. If the model says the passage does not have the answer, answer from its own memory.
"""
import torch   # must load first on Windows
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from rag.prompt import build_prompt

RERANK_MODEL = "BAAI/bge-reranker-base"
GATE = 0.8          # real questions scored 0.92 or more, weather 0.60, Nvidia 0.26
NOT_FOUND_WORDS = ["could not find", "couldn't find", "don't know", "do not say", "not in the passages"]
NO_SOURCE = ("I could not find that in my sources. I can't check live information "
             "like weather, stock prices or today's news.")


class RagPipeline:
    def __init__(self, retriever=None, device="cuda", gate=GATE, k=1):
        from sentence_transformers import CrossEncoder
        from rag.retriever import Retriever
        self.retriever = retriever or Retriever(device=device)
        self.reranker = CrossEncoder(RERANK_MODEL, device=device, max_length=512)
        self.reranker.model.half()
        self.gate, self.k = gate, k

    def answer(self, q, generate):
        """generate(prompt) returns text. Gives back answer, route, passages used, best score."""
        hits = self.retriever.search(q, k=5)
        scores = self.reranker.predict([(q, h["title"] + ": " + h["text"]) for h in hits])
        best = float(max(scores))
        if best < self.gate:
            return generate(q).strip(), "no source, memory", [], best
        used = hits[:self.k]
        out = generate(build_prompt(q, used)).strip()
        if any(w in out.lower() for w in NOT_FOUND_WORDS):
            return generate(q).strip(), "memory", [], best
        return out, "search", used, best

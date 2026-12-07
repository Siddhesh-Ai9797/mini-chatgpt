"""
Step 5 of RAG: does search actually fix wrong facts?
Asks 25 fact questions to the old model without search, then to the RAG model with
Wikipedia search, and scores both. Models load one at a time, so it fits in 8 GB.
Run: python -m rag.compare
Options: --k=1  passages per question     --reverse  put the best passage last
         --skip-old  skip the no search run
         --set=v2  fresh test questions from rag/questions_v2.py
         --hybrid  full path from rag/pipeline.py: source check, best passage, memory fallback
"""
import torch   # must load first on Windows
import gc
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import sys

from tokenizer.tokenizer import ChatTokenizer
from train.common import load_model, arg
from eval.basic_qa import answer
from rag.prompt import build_prompt

# question, words that count as correct. "NOT_FOUND" means the right move is to admit it.
QUESTIONS = [
    ("Who was the first Prime Minister of India?", ["nehru"]),
    ("What is the capital of Maharashtra?", ["mumbai", "bombay"]),
    ("Who painted the Mona Lisa?", ["leonardo", "da vinci"]),
    ("What is the capital of Australia?", ["canberra"]),
    ("What is the capital of Canada?", ["ottawa"]),
    ("Who discovered penicillin?", ["fleming"]),
    ("What is the tallest mountain in the world?", ["everest"]),
    ("What is the chemical symbol for gold?", ["au"]),
    ("In what year did World War II end?", ["1945"]),
    ("Who wrote the Harry Potter books?", ["rowling"]),
    ("What is the currency of Japan?", ["yen"]),
    ("Who founded Microsoft?", ["gates", "allen"]),
    ("Which planet is closest to the Sun?", ["mercury"]),
    ("Who invented the telephone?", ["bell"]),
    ("Who painted The Starry Night?", ["van gogh"]),
    ("Who was the first person to walk on the Moon?", ["armstrong"]),
    ("What does DNA stand for?", ["deoxyribonucleic"]),
    ("Where was Mahatma Gandhi born?", ["porbandar", "porbander"]),
    ("Who wrote the play Hamlet?", ["shakespeare"]),
    ("What is the largest planet in the Solar System?", ["jupiter"]),
    ("What language is mostly spoken in Brazil?", ["portuguese"]),
    ("Who developed the theory of relativity?", ["einstein"]),
    ("What is the capital city of Kenya?", ["nairobi"]),
    ("What is the weather in Chicago today?", ["NOT_FOUND"]),
    ("What was the closing price of Nvidia stock yesterday?", ["NOT_FOUND"]),
]
NOT_FOUND_WORDS = ["could not find", "couldn't find", "don't know", "do not say", "not in the passages",
                   "can't know", "can't check", "can't predict", "can't tell", "can't see",
                   "don't have live", "don't have any information", "no way to know", "hasn't happened"]


def correct(out, keys):
    out = out.lower()
    if keys == ["NOT_FOUND"]:
        return any(w in out for w in NOT_FOUND_WORDS)
    return any(k in out for k in keys)


def run(model_path, tok, use_rag, retriever=None, k=3, reverse=False, pipe=None):
    model, _, _ = load_model(model_path)
    model.to(torch.bfloat16).eval()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    results = []
    for q, keys in QUESTIONS:
        if pipe is not None:
            out, route, _, best = pipe.answer(q, lambda p: answer(model, tok, p, autocast, max_tokens=60))
            results.append((f"[{route} {best:.2f}] {out}", correct(out, keys)))
            continue
        if use_rag:
            hits = retriever.search(q, k=k)
            if reverse:                       # best passage last, right next to the question
                hits = hits[::-1]
            prompt = build_prompt(q, hits)
        else:
            prompt = q
        out = answer(model, tok, prompt, autocast, max_tokens=60).strip()
        results.append((out, correct(out, keys)))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main():
    old = arg("old", r"D:\mini-chatgpt-ckpt\medhaxis_v2.pt")
    new = arg("new", r"D:\mini-chatgpt-ckpt\medhaxis_rag_v3.pt")
    global QUESTIONS
    if arg("set", "v1") == "v2":
        from rag.questions_v2 import QUESTIONS_V2
        QUESTIONS = QUESTIONS_V2
    k = int(arg("k", 3))
    reverse = "--reverse" in sys.argv
    tok = ChatTokenizer()

    if "--skip-old" in sys.argv:
        before = [("skipped", False)] * len(QUESTIONS)
        print("1. old model skipped")
    else:
        print("1. old model, no search ...")
        before = run(old, tok, use_rag=False)
    print("2. RAG model with Wikipedia search ...")
    from rag.retriever import Retriever
    retriever = Retriever()
    pipe = None
    if "--hybrid" in sys.argv:
        from rag.pipeline import RagPipeline
        pipe = RagPipeline(retriever, k=k)
    after = run(new, tok, use_rag=True, retriever=retriever, k=k, reverse=reverse, pipe=pipe)
    print(f"passages per question: {k} | best passage last: {reverse}")

    print()
    for (q, keys), (o1, c1), (o2, c2) in zip(QUESTIONS, before, after):
        mark = lambda c: "OK " if c else "-- "
        print(f"Q: {q}")
        print(f"   {mark(c1)}no search: {o1[:110]}")
        print(f"   {mark(c2)}with RAG:  {o2[:110]}")
    n = len(QUESTIONS)
    print(f"\nscore without search: {sum(c for _, c in before)}/{n}")
    print(f"score with RAG:       {sum(c for _, c in after)}/{n}")


if __name__ == "__main__":
    main()

"""
Chat with Medhaxis plus Wikipedia search, using the full path in rag/pipeline.py.
Run: python -m rag.chat
     python -m rag.chat D:\\mini-chatgpt-ckpt\\medhaxis_rag_v2.pt
Type /nosearch before a question to ask without search. Empty line to quit.
"""
import torch   # must load first on Windows
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import sys

from tokenizer.tokenizer import ChatTokenizer
from train.common import load_model
from rag.pipeline import RagPipeline


@torch.no_grad()
def sample(model, tok, text, autocast, max_new=200, temperature=0.3, top_k=20, rep_penalty=1.15):
    ids = torch.tensor([tok.render_for_completion([{"role": "user", "content": text}])], device="cuda")
    out = []
    for _ in range(max_new):
        with autocast:
            logits, _ = model(ids)
        logits = logits[:, -1, :].float()
        for t in set(out):                       # make repeated words less likely
            logits[0, t] /= rep_penalty if logits[0, t] > 0 else 1 / rep_penalty
        logits = logits / temperature
        top, _ = torch.topk(logits, top_k)
        logits[logits < top[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        if nxt.item() == tok.assistant_end:
            break
        out.append(nxt.item())
        ids = torch.cat([ids, nxt], dim=1)
    return tok.decode(out)


def main():
    ckpt = next((a for a in sys.argv[1:] if a.endswith(".pt")), r"D:\mini-chatgpt-ckpt\medhaxis_rag_v3.pt")
    tok = ChatTokenizer()
    model, _, _ = load_model(ckpt)
    model.to(torch.bfloat16).eval()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    pipe = RagPipeline()
    gen = lambda p: sample(model, tok, p, autocast)
    print(f"MEDHAXIS:// online | {len(pipe.retriever.passages):,} Wikipedia passages | empty line to quit")

    while True:
        q = input("\nyou> ").strip()
        if not q:
            break
        if q.startswith("/nosearch"):
            print("medhaxis> " + gen(q[len("/nosearch"):].strip()).strip())
            continue
        out, route, used, best = pipe.answer(q, gen)
        print("medhaxis> " + out)
        if route == "search":
            print("  source: " + " | ".join(h["title"] for h in used) + f"  (match {best:.2f})")
        elif "memory" in route:
            print("  no source had it, answered from memory, may be wrong")


if __name__ == "__main__":
    main()

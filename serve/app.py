"""
The Medhaxis chat app. A FastAPI server that streams replies word by word,
with Wikipedia search, sources and live stats. One reply at a time on one GPU.
Install once: pip install fastapi uvicorn
Run:          python -m serve.app
Open:         the address it prints, usually http://localhost:8000
Model:        set MEDHAXIS_CKPT to use another checkpoint
"""
import torch   # must load first on Windows
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import json
import threading
from contextlib import asynccontextmanager
import time

from fastapi import FastAPI, Body
from fastapi.responses import FileResponse, StreamingResponse

from tokenizer.tokenizer import ChatTokenizer
from train.common import load_model
from rag.pipeline import RagPipeline, NOT_FOUND_WORDS
from rag.prompt import build_prompt

CKPT = os.environ.get("MEDHAXIS_CKPT", r"D:\mini-chatgpt-ckpt\medhaxis_rag_v3.pt")
STATIC = os.path.join(os.path.dirname(__file__), "static")
LOG = os.environ.get("MEDHAXIS_LOG", os.path.join("artifacts", "chat_logs.jsonl"))   # Part 5 evals read these
MAX_CTX = 2048
MAX_NEW = 300
HISTORY = 6            # past messages the model sees in memory mode
CHECK_CHARS = 30       # read this much of a search answer before deciding it is a real answer

S = {}
gpu_lock = threading.Lock()


def free_port(start=8000, tries=20):
    """First port from 8000 up that nothing else is using."""
    import socket
    for port in range(start, start + tries):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free port between 8000 and 8019")


def startup():
    t = time.time()
    S["tok"] = ChatTokenizer()
    model, cfg, _ = load_model(CKPT)
    S["model"] = model.to(torch.bfloat16).eval()
    S["params"] = sum(p.numel() for p in model.parameters())
    S["cfg"] = cfg
    S["autocast"] = torch.autocast("cuda", dtype=torch.bfloat16)
    S["pipe"] = RagPipeline()
    print(f"MEDHAXIS:// online in {time.time() - t:.0f}s | open http://localhost:{S.get('port', 8000)}")


@asynccontextmanager
async def lifespan(app):
    startup()
    yield


app = FastAPI(title="Medhaxis", lifespan=lifespan)


@torch.no_grad()
def token_stream(prompt_ids, temperature, top_k=20, rep_penalty=1.1):
    """Yields one new token id at a time. Greedy when temperature is 0."""
    model, tok = S["model"], S["tok"]
    ids = torch.tensor([prompt_ids[-(MAX_CTX - MAX_NEW):]], device="cuda")
    seen = set()
    for _ in range(MAX_NEW):
        with S["autocast"]:
            logits, _ = model(ids)
        logits = logits[0, -1, :].float()
        for t in seen:                               # make repeated words less likely
            logits[t] = logits[t] / rep_penalty if logits[t] > 0 else logits[t] * rep_penalty
        if temperature <= 0:
            nxt = int(torch.argmax(logits))
        else:
            logits = logits / temperature
            top, _ = torch.topk(logits, top_k)
            logits[logits < top[-1]] = -float("inf")
            nxt = int(torch.multinomial(torch.softmax(logits, dim=-1), 1))
        if nxt == tok.assistant_end:
            return
        seen.add(nxt)
        yield nxt
        ids = torch.cat([ids, torch.tensor([[nxt]], device="cuda")], dim=1)


class TextStream:
    """Turns token ids into clean text pieces, never splitting a character in half."""
    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], ""

    def add(self, t):
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("\ufffd"):
            return ""
        piece, self.sent = text[len(self.sent):], text
        return piece


def sse(obj):
    return f"data: {json.dumps(obj)}\n\n"


def reply(body):
    tok = S["tok"]
    q = (body.get("message") or "").strip()
    history = [m for m in body.get("history", []) if m.get("role") in ("user", "assistant")][-HISTORY:]
    use_search = bool(body.get("search", True))
    temperature = float(body.get("temperature", 0.0))
    t0 = time.time()
    first = None
    n_tokens = 0
    answer = ""
    route, sources, best = "memory", [], None

    with gpu_lock:
        yield sse({"type": "status", "text": "searching" if use_search else "thinking"})
        if use_search:
            pipe = S["pipe"]
            hits = pipe.retriever.search(q, k=5)
            scores = pipe.reranker.predict([(q, h["title"] + ": " + h["text"]) for h in hits])
            best = float(max(scores))
            if best >= pipe.gate:
                used = hits[:1]
                sources = [{"title": h["title"], "text": h["text"], "score": round(best, 2)} for h in used]
                meta = sse({"type": "meta", "route": "search", "sources": sources, "match": best})
                prompt = tok.render_for_completion([{"role": "user", "content": build_prompt(q, used)}])
                ts, buf, sent, ok = TextStream(tok), "", 0, None
                for t in token_stream(prompt, temperature):
                    n_tokens += 1
                    first = first or time.time()
                    buf += ts.add(t)
                    if ok is None and len(buf) >= CHECK_CHARS:    # real answer, or "not in the passage"?
                        ok = not any(w in buf.lower() for w in NOT_FOUND_WORDS)
                        if not ok:
                            break
                        yield meta
                    if ok and len(buf) > sent:
                        yield sse({"type": "token", "text": buf[sent:]})
                        sent = len(buf)
                if ok is None:                                    # short answer, done before the check
                    ok = bool(buf.strip()) and not any(w in buf.lower() for w in NOT_FOUND_WORDS)
                    if ok:
                        yield meta
                        yield sse({"type": "token", "text": buf})
                if ok:
                    route, answer = "search", buf
                else:
                    route, sources, n_tokens, first = "memory", [], 0, None
            else:
                route = "no source"

        if route != "search":
            yield sse({"type": "meta", "route": route, "sources": [], "match": best})
            messages = history + [{"role": "user", "content": q}]
            prompt = tok.render_for_completion(messages)
            ts = TextStream(tok)
            for t in token_stream(prompt, temperature):
                n_tokens += 1
                first = first or time.time()
                piece = ts.add(t)
                if piece:
                    answer += piece
                    yield sse({"type": "token", "text": piece})

    end = time.time()
    gen_time = max(end - (first or end), 1e-6)
    stats = {"type": "done", "tokens": n_tokens, "tok_s": round(n_tokens / gen_time, 1),
             "first_ms": round(((first or end) - t0) * 1000), "total_ms": round((end - t0) * 1000),
             "vram_gb": round(torch.cuda.memory_allocated() / 1e9, 1), "route": route}
    yield sse(stats)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "question": q, "answer": answer.strip(),
                            "route": route, "match": best, "sources": [s["title"] for s in sources],
                            "search": use_search, "temperature": temperature, **stats}) + "\n")


@app.post("/api/chat")
def chat(body: dict = Body(...)):
    return StreamingResponse(reply(body), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/status")
def status():
    c = S["cfg"]
    return {"name": "Medhaxis", "checkpoint": os.path.basename(CKPT), "params": S["params"],
            "layers": getattr(c, "n_layer", None), "context": MAX_CTX,
            "passages": len(S["pipe"].retriever.passages), "gpu": torch.cuda.get_device_name(0),
            "vram_gb": round(torch.cuda.memory_allocated() / 1e9, 1)}


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


if __name__ == "__main__":
    import uvicorn
    S["port"] = int(os.environ.get("PORT", 0)) or free_port()
    uvicorn.run(app, host="127.0.0.1", port=S["port"])

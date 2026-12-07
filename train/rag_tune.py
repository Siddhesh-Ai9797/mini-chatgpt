"""
RAG fine tune with LoRA: teaches Medhaxis to answer from passages, and to say when
the passages do not have the answer. Starts from the identity model.
Run:     python -m train.rag_tune
Options: a base checkpoint path ending in .pt
         --out=D:\\mini-chatgpt-ckpt\\medhaxis_rag_v1.pt
         --epochs=1  --micro=2
         --data=v2   hard practice data: MS MARCO, HotpotQA, same article SQuAD
         --honesty   add data/honesty.py, saves as medhaxis_rag_v3.pt
"""
import torch   # must load first on Windows
import random
import re
import sys
import time

import numpy as np

from config import Paths
from tokenizer.tokenizer import ChatTokenizer
from data.identity import build_identity
from data.honesty import build_honesty
from data.rag_data import prepare_rag_mix
from data.rag_data_v2 import prepare_rag_mix_v2
from data.chat_datasets import to_stream
from data.dataloader import ChatPackedLoader
from train.common import arg, load_model, setup_device, flat_then_decay_lr
from train.identity_tune import split_stream
from train.lora import add_lora, lora_parameters, merged_state
from eval.basic_qa import QA, answer

SEQ_LEN = 1024
GRAD_ACCUM = 8
LR = 2e-4
NOT_FOUND_WORDS = ["could not find", "couldn't find", "don't know", "do not say"]


def words(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def f1(pred, gold):
    p, g = words(pred), words(gold)
    common = sum(min(p.count(w), g.count(w)) for w in set(g))
    if not p or not g or common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def rag_score(raw, tok, autocast, val, n=60, show=4):
    """Answerable: word overlap F1 with the reference. Not answerable: did it say so."""
    raw.eval()
    f1s, said_nf, should_nf = [], 0, 0
    for i, c in enumerate(val[:n]):
        q, ref = c[0]["content"], c[1]["content"]
        out = answer(raw, tok, q, autocast, max_tokens=80)
        nf = any(w in out.lower() for w in NOT_FOUND_WORDS)
        if any(w in ref.lower() for w in NOT_FOUND_WORDS):
            should_nf += 1
            said_nf += nf
        else:
            f1s.append(0.0 if nf else f1(out, ref))
        if i < show:
            print(f"  Q: {q.split('Question: ')[-1]}\n  expected: {ref[:150]}\n  got:      {out[:150]}\n")
    qa = sum(any(k in answer(raw, tok, q, autocast).lower() for k in keys) for q, keys in QA) / len(QA)
    raw.train()
    print(f"  answer F1 {np.mean(f1s):.2f} | says not found when it should {said_nf}/{should_nf} | basic QA {qa:.0%}")


def main():
    base = next((a for a in sys.argv[1:] if a.endswith(".pt") and not a.startswith("--")),
                r"D:\mini-chatgpt-ckpt\medhaxis_v2.pt")
    version = arg("data", "v1")
    honesty = "--honesty" in sys.argv
    name = "v3" if honesty else version
    out = arg("out", rf"D:\mini-chatgpt-ckpt\medhaxis_rag_{name}.pt")
    epochs = float(arg("epochs", 1))
    micro = int(arg("micro", 2))
    paths = Paths()
    device, autocast = setup_device(1337)
    tok = ChatTokenizer()

    # 1. Data: RAG examples, plus identity and normal Stage 3 chats so nothing is forgotten
    prepare = prepare_rag_mix_v2 if version == "v2" else prepare_rag_mix
    rag_ids, rag_mask, val = prepare(tok, paths)
    convos = split_stream(rag_ids, rag_mask, tok.bos_id)
    n_rag = len(convos)
    id_ids, id_mask = to_stream(build_identity(), tok, SEQ_LEN)
    convos += split_stream(id_ids, id_mask, tok.bos_id)
    if honesty:                     # say "I can't know that" for live, personal and future questions
        h_ids, h_mask = to_stream(build_honesty(), tok, SEQ_LEN)
        convos += split_stream(h_ids, h_mask, tok.bos_id)
    s3 = np.load(f"{paths.chat_data}/stage3.npz")
    s3_convos = split_stream(s3["train_ids"], s3["train_mask"], tok.bos_id)
    rng = random.Random(1337)
    rng.shuffle(s3_convos)
    want, n = int(len(rag_ids) * 0.25), 0
    for c in s3_convos:
        if n >= want:
            break
        convos.append(c)
        n += len(c[0])
    rng.shuffle(convos)
    ids = np.concatenate([c[0] for c in convos]).astype(np.uint16)
    mask = np.concatenate([c[1] for c in convos]).astype(np.uint8)
    loader = ChatPackedLoader(ids, mask, micro, SEQ_LEN, device)

    tokens_per_step = micro * SEQ_LEN * GRAD_ACCUM
    max_steps = max(1, int(epochs * len(ids) // tokens_per_step))
    print(f"rag examples {n_rag:,} | total tokens {len(ids):,} | steps {max_steps}")

    # 2. Model: frozen bf16 base plus LoRA
    raw, mcfg, state = load_model(base, device)
    base_state = {k: v.cpu() for k, v in state["model"].items()}
    del state
    raw.to(torch.bfloat16)
    wrapped = add_lora(raw, r=16, alpha=32)
    raw.to(device)
    params = lora_parameters(wrapped)
    optimizer = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95), weight_decay=0.0)

    print("\nbefore:")
    rag_score(raw, tok, autocast, val)

    # 3. Train
    raw.train()
    t_start = time.time()
    for step in range(max_steps):
        t0 = time.time()
        lr = flat_then_decay_lr(step, max_steps, LR, 0.3)
        for g in optimizer.param_groups:
            g["lr"] = lr
        loss_sum = 0.0
        for _ in range(GRAD_ACCUM):
            x, y, m = loader.next_batch()
            with autocast:
                _, loss = raw(x, y, loss_mask=m)
            (loss / GRAD_ACCUM).backward()
            loss_sum += loss.item() / GRAD_ACCUM
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 25 == 0 or step == max_steps - 1:
            left = (time.time() - t_start) / (step + 1) * (max_steps - step - 1) / 60
            print(f"step {step:4d}/{max_steps} | loss {loss_sum:.4f} | lr {lr:.2e} | "
                  f"{tokens_per_step / (time.time() - t0):,.0f} tok/s | "
                  f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB | {left:.0f} min left")

    print("\nafter:")
    rag_score(raw, tok, autocast, val)

    torch.save({"model": merged_state(base_state, wrapped), "step": max_steps,
                "config": mcfg.__dict__, "note": "Medhaxis RAG LoRA, merged"}, out)
    print(f"\nsaved merged model to {out}")


if __name__ == "__main__":
    main()

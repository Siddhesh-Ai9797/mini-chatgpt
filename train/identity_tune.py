"""
Identity fine tune with LoRA: teaches the Stage 3 model that it is Medhaxis.
Fits on an 8 GB GPU because the 514M base weights stay frozen in bf16.
Run:     python -m train.identity_tune
Options: a base checkpoint path ending in .pt
         --out=D:\\mini-chatgpt-ckpt\\medhaxis_v1.pt   where to save the merged model
         --epochs=3  --micro=4  --replay=3
"""
import torch   # must load first on Windows
import random
import sys
import time

import numpy as np

from config import Paths
from tokenizer.tokenizer import ChatTokenizer
from data.identity import build_identity, HELD_OUT
from data.chat_datasets import to_stream
from data.dataloader import ChatPackedLoader
from train.common import arg, load_model, setup_device, flat_then_decay_lr
from train.lora import add_lora, lora_parameters, merged_state
from eval.basic_qa import QA, answer

SEQ_LEN = 512
GRAD_ACCUM = 4
LR = 2e-4


def split_stream(ids, mask, bos_id):
    """Cut a packed stream back into separate conversations at every <|bos|>."""
    starts = np.flatnonzero(ids == bos_id).tolist() + [len(ids)]
    return [(ids[a:b], mask[a:b]) for a, b in zip(starts[:-1], starts[1:])]


def show(raw, tok, autocast, title):
    raw.eval()
    print(f"\n{title}")
    for q in HELD_OUT:
        print(f"  Q: {q}\n  A: {answer(raw, tok, q, autocast, max_tokens=60)}")
    score = sum(any(k in answer(raw, tok, q, autocast).lower() for k in keys) for q, keys in QA) / len(QA)
    print(f"  basic QA: {score:.0%}")
    raw.train()
    return score


def main():
    base = next((a for a in sys.argv[1:] if a.endswith(".pt") and not a.startswith("--")),
                r"D:\mini-chatgpt-ckpt\sft500_step_00250.pt")
    out = arg("out", r"D:\mini-chatgpt-ckpt\medhaxis_v1.pt")
    epochs = int(arg("epochs", 3))
    micro = int(arg("micro", 4))
    replay = float(arg("replay", 3))       # normal Stage 3 tokens per identity token
    paths = Paths()
    device, autocast = setup_device(1337)
    tok = ChatTokenizer()

    # 1. Data: identity chats plus some Stage 3 chats, so normal answering is not forgotten
    identity = build_identity()
    id_ids, id_mask = to_stream(identity, tok, SEQ_LEN)
    id_convos = split_stream(id_ids, id_mask, tok.bos_id)

    s3 = np.load(f"{paths.chat_data}/stage3.npz")
    s3_convos = split_stream(s3["train_ids"], s3["train_mask"], tok.bos_id)
    rng = random.Random(1337)
    rng.shuffle(s3_convos)
    want = int(len(id_ids) * replay)
    replay_convos, n = [], 0
    for c in s3_convos:
        if n >= want:
            break
        c = (c[0][:SEQ_LEN], c[1][:SEQ_LEN])
        replay_convos.append(c)
        n += len(c[0])

    convos = id_convos + replay_convos
    rng.shuffle(convos)
    ids = np.concatenate([c[0] for c in convos]).astype(np.uint16)
    mask = np.concatenate([c[1] for c in convos]).astype(np.uint8)
    loader = ChatPackedLoader(ids, mask, micro, SEQ_LEN, device)

    tokens_per_step = micro * SEQ_LEN * GRAD_ACCUM
    max_steps = max(1, int(epochs * len(ids) // tokens_per_step))
    print(f"identity chats {len(identity)} ({len(id_ids):,} tokens) | "
          f"replay chats {len(replay_convos)} ({n:,} tokens) | steps {max_steps}")

    # 2. Model: frozen bf16 base plus LoRA
    raw, mcfg, state = load_model(base, device)
    base_state = {k: v.cpu() for k, v in state["model"].items()}
    del state
    raw.to(torch.bfloat16)
    wrapped = add_lora(raw, r=16, alpha=32)
    raw.to(device)
    params = lora_parameters(wrapped)
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.1f}M of {raw.num_params() / 1e6:.0f}M weights")
    optimizer = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95), weight_decay=0.0)

    show(raw, tok, autocast, "before, held out questions:")

    # 3. Train
    raw.train()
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
        if step % 10 == 0 or step == max_steps - 1:
            print(f"step {step:4d}/{max_steps} | loss {loss_sum:.4f} | lr {lr:.2e} | "
                  f"{tokens_per_step / (time.time() - t0):,.0f} tok/s | "
                  f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

    show(raw, tok, autocast, "after, held out questions:")

    # 4. Merge LoRA into the full precision weights and save a normal checkpoint
    torch.save({"model": merged_state(base_state, wrapped), "step": max_steps,
                "config": mcfg.__dict__, "note": "Medhaxis identity LoRA, merged"}, out)
    print(f"\nsaved merged model to {out}")
    print(f"chat with it: python chat.py {out}")


if __name__ == "__main__":
    main()

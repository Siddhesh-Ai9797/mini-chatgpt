"""
Turns every dataset into one common format:
[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
"""
import torch   # must load first on Windows
import os
import random
import re

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

LETTERS = "ABCDE"


def format_choices(question, choices):
    lines = [question, ""]
    for letter, choice in zip(LETTERS, choices):
        lines.append(f"{letter}. {choice}")
    lines.append("")
    lines.append("Answer with the letter of the correct choice.")
    return "\n".join(lines)


def load_smoltalk(split="train", limit=None):
    ds = load_dataset("HuggingFaceTB/smol-smoltalk", split=split)
    convos = []
    for row in ds:
        system = ""
        msgs = []
        for m in row["messages"]:
            if m["role"] == "system":
                system = m["content"]
            elif m["role"] in ("user", "assistant"):
                msgs.append({"role": m["role"], "content": m["content"]})
        if not msgs or msgs[0]["role"] != "user":
            continue
        if system:   # fold the system message into the first question
            msgs[0]["content"] = system + "\n\n" + msgs[0]["content"]
        convos.append(msgs)
        if limit and len(convos) >= limit:
            break
    return convos


def load_mmlu_aux(limit=None):
    ds = load_dataset("cais/mmlu", "auxiliary_train", split="train")
    convos = []
    for row in ds:
        r = row["train"] if "train" in row else row   # this split nests the fields
        convos.append([
            {"role": "user", "content": format_choices(r["question"], r["choices"])},
            {"role": "assistant", "content": LETTERS[r["answer"]]},
        ])
        if limit and len(convos) >= limit:
            break
    return convos


def load_gsm8k(split="train", limit=None):
    ds = load_dataset("openai/gsm8k", "main", split=split)
    convos = []
    for row in ds:
        answer = re.sub(r"<<[^>]*>>", "", row["answer"])   # remove calculator notes
        convos.append([
            {"role": "user", "content": row["question"]},
            {"role": "assistant", "content": answer},
        ])
        if limit and len(convos) >= limit:
            break
    return convos


def load_arc(subset="ARC-Easy", split="train", limit=None):
    ds = load_dataset("allenai/ai2_arc", subset, split=split)
    convos = []
    for row in ds:
        labels = row["choices"]["label"]
        if row["answerKey"] not in labels:
            continue
        idx = labels.index(row["answerKey"])
        convos.append([
            {"role": "user", "content": format_choices(row["question"], row["choices"]["text"])},
            {"role": "assistant", "content": LETTERS[idx]},
        ])
        if limit and len(convos) >= limit:
            break
    return convos


def to_stream(convos, tok, max_len):
    """Turn conversations into one long line of ids and a matching mask."""
    all_ids, all_mask = [], []
    for c in tqdm(convos, desc="tokenizing"):
        ids, mask = tok.render_conversation(c, max_len=max_len)
        all_ids.append(np.array(ids, dtype=np.uint16))
        all_mask.append(np.array(mask, dtype=np.uint8))
    return np.concatenate(all_ids), np.concatenate(all_mask)


def prepare_chat_mix(cfg, tok, paths, test=False, val_frac=0.01, seed=1337):
    """Load, mix, split and tokenize the Stage 2 data. Saved to disk after the first run."""
    os.makedirs(paths.chat_data, exist_ok=True)
    cache = os.path.join(paths.chat_data, "stage2_test.npz" if test else "stage2.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"loaded cached data from {cache}")
        return d["train_ids"], d["train_mask"], d["val_ids"], d["val_mask"]

    limit = 2000 if test else None
    smol = load_smoltalk(limit=limit)
    mmlu = load_mmlu_aux(limit=limit)
    gsm = load_gsm8k(limit=limit)
    print(f"smoltalk {len(smol):,} | mmlu {len(mmlu):,} | gsm8k {len(gsm):,}")

    convos = smol + mmlu + gsm
    random.Random(seed).shuffle(convos)
    n_val = max(50, int(len(convos) * val_frac))
    val, train = convos[:n_val], convos[n_val:]

    train_ids, train_mask = to_stream(train, tok, cfg.seq_len)
    val_ids, val_mask = to_stream(val, tok, cfg.seq_len)
    print(f"train tokens {len(train_ids):,} | graded tokens {int(train_mask.sum()):,}")

    np.savez(cache, train_ids=train_ids, train_mask=train_mask,
             val_ids=val_ids, val_mask=val_mask)
    return train_ids, train_mask, val_ids, val_mask

def load_alpaca(limit=None, max_chars=600):
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    convos = []
    for row in ds:
        if len(row["output"]) > max_chars or not row["output"].strip():
            continue
        q = row["instruction"]
        if row["input"]:
            q = q + "\n\n" + row["input"]
        convos.append([
            {"role": "user", "content": q},
            {"role": "assistant", "content": row["output"]},
        ])
        if limit and len(convos) >= limit:
            break
    return convos


def load_sciq(split="train", limit=None):
    ds = load_dataset("allenai/sciq", split=split)
    convos = []
    for row in ds:
        ans = row["correct_answer"].strip()
        if not ans:
            continue
        convos.append([
            {"role": "user", "content": row["question"]},
            {"role": "assistant", "content": ans[0].upper() + ans[1:] + "."},
        ])
        if limit and len(convos) >= limit:
            break
    return convos


def prepare_sft_mix(cfg, tok, paths, test=False, val_frac=0.02, seed=1337):
    """Load, mix, split and tokenize the Stage 3 data. Saved to disk after the first run."""
    os.makedirs(paths.chat_data, exist_ok=True)
    cache = os.path.join(paths.chat_data, "stage3_test.npz" if test else "stage3.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"loaded cached data from {cache}")
        return d["train_ids"], d["train_mask"], d["val_ids"], d["val_mask"]

    limit = 500 if test else None
    parts = {
        "alpaca": load_alpaca(limit=limit, max_chars=cfg.alpaca_max_chars),
        "sciq": load_sciq(limit=limit),
        "arc_easy": load_arc("ARC-Easy", limit=limit),
        "arc_challenge": load_arc("ARC-Challenge", limit=limit),
        "gsm8k": load_gsm8k(limit=limit),
        "smoltalk": load_smoltalk(limit=limit or cfg.smoltalk_limit),
    }
    print(" | ".join(f"{k} {len(v):,}" for k, v in parts.items()))

    convos = [c for v in parts.values() for c in v]
    random.Random(seed).shuffle(convos)
    n_val = max(50, int(len(convos) * val_frac))
    val, train = convos[:n_val], convos[n_val:]

    train_ids, train_mask = to_stream(train, tok, cfg.seq_len)
    val_ids, val_mask = to_stream(val, tok, cfg.seq_len)
    print(f"train tokens {len(train_ids):,} | graded tokens {int(train_mask.sum()):,}")

    np.savez(cache, train_ids=train_ids, train_mask=train_mask,
             val_ids=val_ids, val_mask=val_mask)
    return train_ids, train_mask, val_ids, val_mask
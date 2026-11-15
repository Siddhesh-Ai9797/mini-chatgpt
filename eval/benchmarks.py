"""
Public benchmarks. Every task returns an accuracy between 0 and 1.
"""
import torch   # must load first on Windows
import random

import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm

from data.chat_datasets import format_choices, LETTERS
from eval.basic_qa import QA, answer

MAX_LEN = 1024


# ---------------------------------------------------------------- scoring methods
@torch.no_grad()
def cloze_scores(model, tok, context, endings, autocast):
    """Average log probability of each ending after the context. Higher means more natural."""
    ctx = tok.encode(context, prepend_bos=True)
    seqs, spans = [], []
    for e in endings:
        end = tok.encode(e)
        s = (ctx + end)[-MAX_LEN:]
        seqs.append(s)
        spans.append((len(s) - len(end), len(s)))

    # put all endings in one batch, padded at the end
    T = max(len(s) for s in seqs)
    x = torch.full((len(seqs), T), tok.pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    x = x.cuda()

    with autocast:
        logits, _ = model(x)
    logp = F.log_softmax(logits.float(), dim=-1)

    scores = []
    for i, (a, b) in enumerate(spans):
        target = x[i, a:b]
        lp = logp[i, a - 1:b - 1].gather(-1, target[:, None]).squeeze(-1)
        scores.append(lp.mean().item())
    return scores


@torch.no_grad()
def letter_choice(model, tok, question, choices, autocast):
    """Show A, B, C, D in chat format and see which letter the model picks."""
    msg = [{"role": "user", "content": format_choices(question, choices)}]
    ids = tok.render_for_completion(msg)[-MAX_LEN:]
    x = torch.tensor([ids], device="cuda")
    with autocast:
        logits, _ = model(x)
    letter_ids = [tok.encode(L)[0] for L in LETTERS[:len(choices)]]
    return int(logits[0, -1, letter_ids].argmax())


def best(scores):
    return max(range(len(scores)), key=lambda k: scores[k])


# ---------------------------------------------------------------- HellaSwag
def hellaswag(model, tok, autocast, limit=None):
    try:
        ds = load_dataset("Rowan/hellaswag", split="validation", trust_remote_code=True)
    except Exception:
        ds = load_dataset("Rowan/hellaswag", split="validation", revision="refs/convert/parquet")
    n = min(limit, len(ds)) if limit else len(ds)
    correct = 0
    for i in tqdm(range(n), desc="hellaswag", leave=False):
        ex = ds[i]
        scores = cloze_scores(model, tok, ex["ctx"], [" " + e for e in ex["endings"]], autocast)
        correct += int(best(scores) == int(ex["label"]))
    return correct / n


# ---------------------------------------------------------------- ARC
def _arc_rows(subset, limit):
    ds = load_dataset("allenai/ai2_arc", subset, split="test")
    rows = []
    for ex in ds:
        labels = ex["choices"]["label"]
        if ex["answerKey"] in labels:
            rows.append((ex["question"], ex["choices"]["text"], labels.index(ex["answerKey"])))
    return rows[:limit] if limit else rows


def arc_cloze(model, tok, autocast, subset, limit=None):
    rows = _arc_rows(subset, limit)
    correct = 0
    for q, choices, ans in tqdm(rows, desc=f"{subset} cloze", leave=False):
        scores = cloze_scores(model, tok, f"Question: {q}\nAnswer:", [" " + c for c in choices], autocast)
        correct += int(best(scores) == ans)
    return correct / len(rows)


def arc_letter(model, tok, autocast, subset, limit=None):
    rows = _arc_rows(subset, limit)
    correct = 0
    for q, choices, ans in tqdm(rows, desc=f"{subset} letter", leave=False):
        correct += int(letter_choice(model, tok, q, choices, autocast) == ans)
    return correct / len(rows)


# ---------------------------------------------------------------- SciQ
def _sciq_rows(limit, seed=1337):
    ds = load_dataset("allenai/sciq", split="test")
    rng = random.Random(seed)
    rows = []
    for ex in ds:
        options = [ex["correct_answer"], ex["distractor1"], ex["distractor2"], ex["distractor3"]]
        order = list(range(4))
        rng.shuffle(order)                     # so the right answer isn't always A
        choices = [options[k] for k in order]
        rows.append((ex["question"], choices, order.index(0), ex["correct_answer"]))
    return rows[:limit] if limit else rows


def sciq_letter(model, tok, autocast, limit=None):
    rows = _sciq_rows(limit)
    correct = 0
    for q, choices, ans, _ in tqdm(rows, desc="sciq letter", leave=False):
        correct += int(letter_choice(model, tok, q, choices, autocast) == ans)
    return correct / len(rows)


def sciq_open(model, tok, autocast, limit=None):
    rows = _sciq_rows(limit)
    correct = 0
    for q, _, _, true_answer in tqdm(rows, desc="sciq open", leave=False):
        out = answer(model, tok, q, autocast, max_tokens=32)
        correct += int(true_answer.lower() in out.lower())
    return correct / len(rows)


# ---------------------------------------------------------------- basic QA
def basic_qa(model, tok, autocast, limit=None):
    correct = 0
    for q, keys in QA:
        out = answer(model, tok, q, autocast).lower()
        correct += int(any(k in out for k in keys))
    return correct / len(QA)
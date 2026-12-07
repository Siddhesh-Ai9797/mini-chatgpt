"""
RAG training data: questions with passages attached, so the model learns to answer from them.
Three kinds of examples:
  1. neural-bridge/rag-dataset-12000: full sentence answers from a web passage
  2. SQuAD 2.0 with an answer: short answers from a Wikipedia paragraph
  3. SQuAD 2.0 without an answer, plus questions given only wrong passages:
     the model learns to say it could not find the answer
Every example also gets one or two unrelated passages, so the model learns to pick the right one.
Run: python -m data.rag_data       builds and caches artifacts/data/chat/rag.npz
"""
import torch   # must load first on Windows
import json
import os
import random

import numpy as np
from datasets import load_dataset

from config import Paths
from tokenizer.tokenizer import ChatTokenizer
from data.chat_datasets import to_stream
from rag.prompt import build_prompt, NOT_FOUND

MAX_TOKENS = 1000           # longer examples are skipped, so answers are never cut off
PASSAGE_WORDS = 220         # long passages are trimmed to this many words


def trim(text, words=PASSAGE_WORDS):
    w = text.split()
    return " ".join(w[:words])


def window(text, answer_start, words=PASSAGE_WORDS):
    """Trim a long passage but keep the part that holds the answer."""
    w = text.split()
    if len(w) <= words:
        return text
    pos = len(text[:answer_start].split())
    start = max(0, min(pos - words // 3, len(w) - words))
    return " ".join(w[start:start + words])


def hub_rows(repo, split):
    """Read a dataset's parquet file straight from the Hub. Works with older datasets versions."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    files = [f for f in list_repo_files(repo, repo_type="dataset")
             if f.endswith(".parquet") and f"{split}-" in f.split("/")[-1]]
    rows = []
    for f in sorted(files):
        path = hf_hub_download(repo, f, repo_type="dataset")
        rows += pq.read_table(path).to_pylist()
    return rows


def build(seed=1337, n_nb=9600, n_squad=7000, n_unans=3000, n_wrong=1500):
    rng = random.Random(seed)
    convos = []

    # 1. neural-bridge: web passages with full answers
    nb = load_dataset("neural-bridge/rag-dataset-12000", split="train")
    nb_rows = [r for r in nb if r["context"] and r["answer"]]
    rng.shuffle(nb_rows)
    nb_pool = [{"title": "Web page", "text": trim(r["context"], 120)} for r in nb_rows]
    for r in nb_rows[:n_nb]:
        # keep the whole page, since GPT-4 answers do not quote it word for word.
        # Pages too long for the model are dropped later by the token limit.
        gold = {"title": "Web page", "text": " ".join(r["context"].split())}
        ans = r["answer"].strip()
        other = rng.choice(nb_pool)
        passages = [gold, other] if rng.random() < 0.5 else [other, gold]
        convos.append([{"role": "user", "content": build_prompt(r["question"], passages)},
                       {"role": "assistant", "content": ans}])

    # 2 and 3. SQuAD 2.0
    rows = hub_rows("rajpurkar/squad_v2", "train")
    print(f"squad_v2 {len(rows):,} rows")
    rng.shuffle(rows)
    pool = [{"title": r["title"].replace("_", " "), "text": trim(r["context"])} for r in rows[:20000]]
    answered, unanswerable = [], []
    for r in rows:
        (answered if r["answers"]["text"] else unanswerable).append(r)

    def distractors(title, k):
        out = []
        while len(out) < k:
            p = rng.choice(pool)
            if p["title"] != title.replace("_", " "):
                out.append(p)
        return out

    for r in answered[:n_squad]:
        title = r["title"].replace("_", " ")
        gold = {"title": title, "text": window(r["context"], r["answers"]["answer_start"][0])}
        passages = distractors(r["title"], 2)
        passages.insert(rng.randrange(3), gold)
        ans = r["answers"]["text"][0].strip()
        ans = ans[0].upper() + ans[1:]
        convos.append([{"role": "user", "content": build_prompt(r["question"], passages)},
                       {"role": "assistant", "content": ans}])

    for r in unanswerable[:n_unans]:
        title = r["title"].replace("_", " ")
        gold = {"title": title, "text": trim(r["context"])}
        passages = distractors(r["title"], 1) + [gold]
        rng.shuffle(passages)
        convos.append([{"role": "user", "content": build_prompt(r["question"], passages)},
                       {"role": "assistant", "content": rng.choice(NOT_FOUND)}])

    for r in answered[n_squad:n_squad + n_wrong]:      # right question, only wrong passages
        passages = distractors(r["title"], 2)
        convos.append([{"role": "user", "content": build_prompt(r["question"], passages)},
                       {"role": "assistant", "content": rng.choice(NOT_FOUND)}])

    rng.shuffle(convos)
    return convos


def prepare_rag_mix(tok, paths, val_n=300):
    cache = os.path.join(paths.chat_data, "rag.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"loaded cached data from {cache}")
        return d["train_ids"], d["train_mask"], json.loads(str(d["val_json"]))

    convos = build()
    kept = [c for c in convos if len(tok.render_conversation(c, max_len=10**9)[0]) <= MAX_TOKENS]
    print(f"{len(convos):,} examples, {len(kept):,} fit in {MAX_TOKENS} tokens")
    val, train = kept[:val_n], kept[val_n:]
    ids, mask = to_stream(train, tok, MAX_TOKENS + 24)
    np.savez(cache, train_ids=ids, train_mask=mask, val_json=np.array(json.dumps(val)))
    print(f"train tokens {len(ids):,} | answer tokens {int(mask.sum()):,}")
    return ids, mask, val


if __name__ == "__main__":
    tok = ChatTokenizer()
    ids, mask, val = prepare_rag_mix(tok, Paths())
    ex = val[0]
    print("\nexample prompt:\n" + ex[0]["content"][:1200] + "\n\nanswer: " + ex[1]["content"])

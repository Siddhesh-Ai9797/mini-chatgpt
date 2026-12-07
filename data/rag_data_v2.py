"""
RAG training data, version 2: hard practice.
Version 1 used random wrong passages, which were too easy to ignore. Here the wrong passages
are on the same topic, so the model must read carefully to find the one with the answer.
  1. MS MARCO v2.1: real Bing questions with the 10 passages Bing returned, and labels
     for which one answers. About a third have no answer, for practice saying so.
  2. HotpotQA distractor: Wikipedia questions with 2 passages that answer and 8 look-alikes.
  3. SQuAD 2.0: wrong passages now come from the same article, so they share the topic.
  4. A little of the neural-bridge web data, for full sentence answers.
Run: python -m data.rag_data_v2       builds and caches artifacts/data/chat/rag_v2.npz
"""
import torch   # must load first on Windows
import json
import os
import random
from collections import defaultdict
from urllib.parse import urlparse

import numpy as np
from datasets import load_dataset

from config import Paths
from tokenizer.tokenizer import ChatTokenizer
from data.chat_datasets import to_stream
from data.rag_data import trim, window
from rag.prompt import build_prompt, NOT_FOUND

MAX_TOKENS = 1000


def hub_rows(repo, folder, split, max_files=None):
    """Read parquet files straight from the Hub. Works with older datasets versions."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    files = sorted(f for f in list_repo_files(repo, repo_type="dataset")
                   if f.endswith(".parquet") and f.startswith(folder + "/")
                   and f.split("/")[-1].startswith(split + "-"))
    if not files:
        raise FileNotFoundError(f"no {split} parquet files in {repo}/{folder}")
    rows = []
    for f in files[:max_files]:
        rows += pq.read_table(hf_hub_download(repo, f, repo_type="dataset")).to_pylist()
    print(f"{repo} {folder} {split}: {len(rows):,} rows from {min(len(files), max_files or 99)} file(s)")
    return rows


def site(url):
    host = urlparse(url).netloc.replace("www.", "")
    return host or "Web page"


def ms_marco(rng, n_answer=8000, n_none=3000):
    rows = hub_rows("microsoft/ms_marco", "v2.1", "train", max_files=1)
    rng.shuffle(rows)
    out, got_a, got_n = [], 0, 0
    for r in rows:
        ps = r["passages"]
        texts, sel, urls = ps["passage_text"], ps["is_selected"], ps["url"]
        if len(texts) < 4:
            continue
        answers = [a for a in (r.get("wellFormedAnswers") or []) if a] or [a for a in r["answers"] if a]
        if not answers:
            continue
        none = answers[0].strip() == "No Answer Present."
        good = [i for i, s in enumerate(sel) if s]
        bad = [i for i, s in enumerate(sel) if not s]
        if none:
            if got_n >= n_none or len(bad) < 3:
                continue
            pick = rng.sample(bad, 3)
            reply = rng.choice(NOT_FOUND)
            got_n += 1
        else:
            if got_a >= n_answer or not good or len(bad) < 2:
                continue
            pick = [good[0]] + rng.sample(bad, rng.choice([2, 3]))
            reply = answers[0].strip()
            got_a += 1
        rng.shuffle(pick)
        passages = [{"title": site(urls[i]), "text": trim(texts[i], 150)} for i in pick]
        q = r["query"].strip()
        q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
        out.append([{"role": "user", "content": build_prompt(q, passages)},
                    {"role": "assistant", "content": reply}])
        if got_a >= n_answer and got_n >= n_none:
            break
    print(f"ms_marco: {got_a:,} with an answer, {got_n:,} without")
    return out


def hotpot(rng, n=5000, n_none=800):
    rows = hub_rows("hotpotqa/hotpot_qa", "distractor", "train", max_files=1)
    rng.shuffle(rows)
    out, none = [], 0
    for r in rows:
        titles, sents = r["context"]["title"], r["context"]["sentences"]
        gold_titles = set(r["supporting_facts"]["title"])
        paras = [{"title": t, "text": trim(" ".join(s).strip(), 150)} for t, s in zip(titles, sents)]
        gold = [p for p in paras if p["title"] in gold_titles]
        bad = [p for p in paras if p["title"] not in gold_titles]
        if len(gold) < 2 or len(bad) < 3:
            continue
        if none < n_none and rng.random() < 0.15:          # only look-alikes, no answer
            passages, reply = rng.sample(bad, 3), rng.choice(NOT_FOUND)
            none += 1
        else:
            passages = gold[:2] + rng.sample(bad, 2)
            ans = r["answer"].strip()
            reply = {"yes": "Yes.", "no": "No."}.get(ans.lower(), ans[0].upper() + ans[1:])
        rng.shuffle(passages)
        out.append([{"role": "user", "content": build_prompt(r["question"], passages)},
                    {"role": "assistant", "content": reply}])
        if len(out) >= n + n_none:
            break
    print(f"hotpot: {len(out):,} examples, {none:,} without an answer")
    return out


def squad_same_article(rng, n=3000, n_none=1000):
    rows = hub_rows("rajpurkar/squad_v2", "squad_v2", "train")
    by_title = defaultdict(set)
    for r in rows:
        by_title[r["title"]].add(r["context"])
    rng.shuffle(rows)
    out, a, nn = [], 0, 0
    for r in rows:
        others = [c for c in by_title[r["title"]] if c != r["context"]]
        if len(others) < 2:
            continue
        title = r["title"].replace("_", " ")
        wrong = [{"title": title, "text": trim(c)} for c in rng.sample(others, 2)]
        if r["answers"]["text"]:
            if a >= n:
                continue
            gold = {"title": title, "text": window(r["context"], r["answers"]["answer_start"][0])}
            ans = r["answers"]["text"][0].strip()
            reply = ans[0].upper() + ans[1:]
            a += 1
        else:
            if nn >= n_none:
                continue
            gold = {"title": title, "text": trim(r["context"])}
            reply = rng.choice(NOT_FOUND)
            nn += 1
        passages = wrong + [gold]
        rng.shuffle(passages)
        out.append([{"role": "user", "content": build_prompt(r["question"], passages)},
                    {"role": "assistant", "content": reply}])
        if a >= n and nn >= n_none:
            break
    print(f"squad same article: {a:,} with an answer, {nn:,} without")
    return out


def neural_bridge(rng, n=2000):
    nb = [r for r in load_dataset("neural-bridge/rag-dataset-12000", split="train") if r["context"] and r["answer"]]
    rng.shuffle(nb)
    pool = [{"title": "Web page", "text": trim(r["context"], 120)} for r in nb]
    out = []
    for r in nb[:n]:
        gold = {"title": "Web page", "text": " ".join(r["context"].split())}
        passages = [gold, rng.choice(pool)]
        rng.shuffle(passages)
        out.append([{"role": "user", "content": build_prompt(r["question"], passages)},
                    {"role": "assistant", "content": r["answer"].strip()}])
    return out


def prepare_rag_mix_v2(tok, paths, val_n=300, seed=1337):
    cache = os.path.join(paths.chat_data, "rag_v2.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"loaded cached data from {cache}")
        return d["train_ids"], d["train_mask"], json.loads(str(d["val_json"]))

    rng = random.Random(seed)
    convos = ms_marco(rng) + hotpot(rng) + squad_same_article(rng) + neural_bridge(rng)
    rng.shuffle(convos)
    kept = [c for c in convos if len(tok.render_conversation(c, max_len=10**9)[0]) <= MAX_TOKENS]
    print(f"{len(convos):,} examples, {len(kept):,} fit in {MAX_TOKENS} tokens")
    val, train = kept[:val_n], kept[val_n:]
    ids, mask = to_stream(train, tok, MAX_TOKENS + 24)
    np.savez(cache, train_ids=ids, train_mask=mask, val_json=np.array(json.dumps(val)))
    print(f"train tokens {len(ids):,} | answer tokens {int(mask.sum()):,}")
    return ids, mask, val


if __name__ == "__main__":
    tok = ChatTokenizer()
    ids, mask, val = prepare_rag_mix_v2(tok, Paths())
    for ex in val[:2]:
        print("\nexample prompt:\n" + ex[0]["content"][:900] + "\n\nanswer: " + ex[1]["content"])

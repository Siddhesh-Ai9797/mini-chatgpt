"""
Download Simple English Wikipedia, tokenize it, save as one shard.
Run: python -m data.prepare_wiki
"""
import torch   # must load first on Windows
import os

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from config import ContinuePretrainConfig, Paths
from tokenizer.tokenizer import ChatTokenizer


def main():
    cfg, paths = ContinuePretrainConfig(), Paths()
    os.makedirs(paths.wiki_shards, exist_ok=True)
    tok = ChatTokenizer()

    ds = load_dataset(cfg.wiki_dataset, cfg.wiki_subset, split="train")
    print(f"{len(ds):,} articles")

    chunks, total = [], 0
    for i in tqdm(range(0, len(ds), 1024)):
        rows = ds[i:i + 1024]
        # put the title on top, so "Tokyo" sits right next to its facts
        texts = [f"{t}\n\n{x}" for t, x in zip(rows["title"], rows["text"])]
        for ids in tok.encode_batch(texts, prepend_bos=True):
            arr = np.asarray(ids, dtype=np.uint16)
            chunks.append(arr)
            total += len(arr)

    np.save(os.path.join(paths.wiki_shards, "shard_0000.npy"), np.concatenate(chunks))
    print(f"saved {total:,} tokens")


if __name__ == "__main__":
    main()
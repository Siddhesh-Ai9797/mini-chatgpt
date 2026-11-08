"""
Stage 1 data: stream FineWeb Edu, tokenize, save as .npy shards.
Quick test: python -m data.prepare_pretrain --test
Real run:   python -m data.prepare_pretrain
"""
import torch   # must load first on Windows
import os
import sys

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from config import PretrainConfig, Paths
from tokenizer.tokenizer import ChatTokenizer

DOCS_PER_BATCH = 1024


def doc_batches(cfg):
    """Yield lists of 1024 page texts at a time."""
    ds = load_dataset(cfg.dataset, name=cfg.subset, split="train", streaming=True)
    batch = []
    for doc in ds:
        batch.append(doc["text"])
        if len(batch) == DOCS_PER_BATCH:
            yield batch
            batch = []
    if batch:
        yield batch


def main():
    test = "--test" in sys.argv
    cfg, paths = PretrainConfig(), Paths()

    shard_tokens = 1_000_000 if test else cfg.shard_tokens
    n_shards = 3 if test else 1 + cfg.target_tokens // cfg.shard_tokens   # 31
    out_dir = paths.pretrain_shards + ("_test" if test else "")
    os.makedirs(out_dir, exist_ok=True)

    tok = ChatTokenizer(f"{paths.tokenizer_dir}/tokenizer.json")
    assert tok.vocab_size < 2**16, "vocab too big for uint16"

    buf = np.empty(shard_tokens, dtype=np.uint16)
    filled = 0
    shard = 0
    bar = tqdm(total=n_shards * shard_tokens, unit="tok", unit_scale=True)

    for texts in doc_batches(cfg):
        for ids in tok.encode_batch(texts, prepend_bos=True):
            ids = np.asarray(ids, dtype=np.uint16)

            # A page can be split across two shards. That is fine.
            while len(ids) > 0:
                take = min(len(ids), shard_tokens - filled)
                buf[filled:filled + take] = ids[:take]
                filled += take
                ids = ids[take:]
                bar.update(take)

                if filled == shard_tokens:
                    np.save(os.path.join(out_dir, f"shard_{shard:04d}.npy"), buf)
                    shard += 1
                    filled = 0
                    if shard == n_shards:
                        bar.close()
                        print(f"done: {shard} shards saved in {out_dir}")
                        return


if __name__ == "__main__":
    main()
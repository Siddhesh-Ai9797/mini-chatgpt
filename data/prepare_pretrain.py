"""
Stage 1 data: stream FineWeb Edu, tokenize, save as .npy shards.
Quick test, 500M data:  python -m data.prepare_pretrain --big --test
110M data:              python -m data.prepare_pretrain
500M data, FineWeb Edu: python -m data.prepare_pretrain --big
500M data, FineMath:    python -m data.prepare_pretrain --math
Save somewhere else:    add --out=/some/folder
If it stops, run the same command again and it resumes.
"""
import torch   # must load first on Windows
import json
import os
import sys

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from config import PretrainConfig, BigPretrainConfig, Paths
from tokenizer.tokenizer import ChatTokenizer
from train.common import arg

DOCS_PER_BATCH = 1024


def main():
    test = "--test" in sys.argv
    math = "--math" in sys.argv
    big = "--big" in sys.argv or math
    cfg = BigPretrainConfig() if big else PretrainConfig()
    paths = Paths()

    if math:      # math data has no test shard, every shard is for training
        dataset, subset, target = cfg.math_dataset, cfg.math_subset, cfg.math_target_tokens
        n_shards = target // cfg.shard_tokens                     # 21
        default_out = paths.math500_shards
    else:         # FineWeb Edu, shard 0 is kept for testing
        dataset, subset, target = cfg.dataset, cfg.subset, cfg.target_tokens
        n_shards = 1 + target // cfg.shard_tokens                 # 31 or 181
        default_out = paths.pretrain500_shards if big else paths.pretrain_shards

    shard_tokens = 1_000_000 if test else cfg.shard_tokens
    if test:
        n_shards = 3
    out_dir = arg("out", default_out)
    if test:
        out_dir += "_test"
    os.makedirs(out_dir, exist_ok=True)

    tok = ChatTokenizer(f"{paths.tokenizer_dir}/tokenizer.json")
    assert tok.vocab_size < 2**16, "vocab too big for uint16"

    # resume from where we stopped last time
    progress_file = os.path.join(out_dir, "progress.json")
    shard, docs_done = 0, 0
    if os.path.exists(progress_file):
        with open(progress_file) as f:
            p = json.load(f)
        shard, docs_done = p["next_shard"], p["docs_done"]
        print(f"resuming at shard {shard}, skipping {docs_done:,} pages")
    if shard >= n_shards:
        print("already done")
        return

    print(f"{dataset} {subset} -> {out_dir} | {n_shards} shards of {shard_tokens:,} tokens")
    ds = load_dataset(dataset, name=subset, split="train", streaming=True)
    if docs_done:
        ds = ds.skip(docs_done)

    buf = np.empty(shard_tokens, dtype=np.uint16)
    filled = 0
    docs_seen = docs_done
    bar = tqdm(total=n_shards * shard_tokens, initial=shard * shard_tokens,
               unit="tok", unit_scale=True)

    batch = []
    for doc in ds:
        batch.append(doc["text"])
        if len(batch) < DOCS_PER_BATCH:
            continue

        for ids in tok.encode_batch(batch, prepend_bos=True):
            docs_seen += 1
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
                    with open(progress_file, "w") as f:
                        json.dump({"next_shard": shard, "docs_done": docs_seen}, f)
                    if shard == n_shards:
                        bar.close()
                        print(f"done: {shard} shards saved in {out_dir}")
                        return
        batch = []


if __name__ == "__main__":
    main()

"""
Loaders that feed batches to the GPU.
"""
import os
from glob import glob

import numpy as np
import torch
import random


class PretrainLoader:
    """Reads .npy shards with memory mapping, so 6 GB of tokens never sits in RAM."""

    def __init__(self, shard_dir, split, batch, seq_len, device,
                 first_shard=1, rank=0, world=1):
        files = sorted(glob(os.path.join(shard_dir, "shard_*.npy")))
        assert files, f"no shards found in {shard_dir}"
        if split == "val":
            self.files = files[:1]
        elif split == "train":
            self.files = files[first_shard:]
        else:                                    # "all"
            self.files = files
        assert self.files, f"no shards left for split {split}"
        self.B, self.T, self.device = batch, seq_len, device
        self.rank, self.world = rank, world      # which GPU this is, and how many in total
        self.reset()

    def reset(self, shard=0, pos=0):
        """Go to a shard and position. Used at the start, for each eval and when resuming."""
        self.shard = shard
        self.tokens = np.load(self.files[shard], mmap_mode="r")
        self.pos = pos

    def next_batch(self):
        B, T = self.B, self.T
        span = B * T * self.world                # tokens used by all GPUs together

        if self.pos + span + 1 > len(self.tokens):
            self.reset((self.shard + 1) % len(self.files), 0)

        start = self.pos + self.rank * B * T     # each GPU takes its own slice
        chunk = self.tokens[start:start + B * T + 1].astype(np.int64)
        buf = torch.from_numpy(chunk)
        self.pos += span

        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        return (x.pin_memory().to(self.device, non_blocking=True),
                y.pin_memory().to(self.device, non_blocking=True))

    def state_dict(self):
        return {"shard": self.shard, "pos": self.pos}

    def load_state_dict(self, state):
        self.reset(state["shard"], state["pos"])


class ChatPackedLoader:
    """Stage 2. Conversations packed end to end into rows of 1024, with a mask."""

    def __init__(self, ids, mask, batch, seq_len, device):
        self.ids, self.mask = ids, mask
        self.B, self.T, self.device = batch, seq_len, device
        self.pos = 0

    def reset(self):
        self.pos = 0

    def next_batch(self):
        B, T = self.B, self.T
        need = B * T + 1
        if self.pos + need > len(self.ids):
            self.pos = 0

        ids = torch.from_numpy(self.ids[self.pos:self.pos + need].astype(np.int64))
        m = torch.from_numpy(self.mask[self.pos + 1:self.pos + need].astype(np.int64))
        self.pos += B * T

        x, y, m = ids[:-1].view(B, T), ids[1:].view(B, T), m.view(B, T)
        to = lambda t: t.pin_memory().to(self.device, non_blocking=True)
        return to(x), to(y), to(m)

    def state_dict(self):
        return {"pos": self.pos}

    def load_state_dict(self, state):
        self.pos = state["pos"]


class SFTLoader:
    """Stage 3. One conversation per row, padded to the longest in the batch."""

    def __init__(self, conversations, tokenizer, batch, device, shuffle=True):
        raise NotImplementedError

    def __iter__(self):
        # TODO 5: yield x, y, mask. Pad with pad_id and set mask 0 on padding.
        raise NotImplementedError
    
class MixLoader:
    """Picks each batch from one of several loaders, by weight."""

    def __init__(self, loaders, weights, seed=1337):
        self.loaders, self.weights = loaders, weights
        self.rng = random.Random(seed)

    def next_batch(self):
        loader = self.rng.choices(self.loaders, weights=self.weights)[0]
        return loader.next_batch()

    def state_dict(self):
        return {"states": [l.state_dict() for l in self.loaders], "rng": self.rng.getstate()}

    def load_state_dict(self, state):
        for l, s in zip(self.loaders, state["states"]):
            l.load_state_dict(s)
        self.rng.setstate(state["rng"])
        
        
if __name__ == "__main__":
    from tokenizer.tokenizer import ChatTokenizer
    tok = ChatTokenizer()
    loader = PretrainLoader("artifacts/data/pretrain", "train", 8, 1024, "cuda")
    print("train shards:", len(loader.files))
    x, y = loader.next_batch()
    print(x.shape, y.shape, x.dtype, x.device)
    print("answers are inputs moved by one:", torch.equal(x[0, 1:], y[0, :-1]))
    print(tok.decode(x[0, :80].tolist()))
    print("position after one batch:", loader.state_dict())
"""
Loaders that feed batches to the GPU.
"""
import os
from glob import glob

import numpy as np
import torch


class PretrainLoader:
    """Reads .npy shards with memory mapping, so 6 GB of tokens never sits in RAM."""

    def __init__(self, shard_dir, split, batch, seq_len, device):
        files = sorted(glob(os.path.join(shard_dir, "shard_*.npy")))
        assert len(files) > 1, f"no shards found in {shard_dir}"
        self.files = files[:1] if split == "val" else files[1:]
        self.B, self.T, self.device = batch, seq_len, device
        self.reset()

    def reset(self, shard=0, pos=0):
        """Go to a shard and position. Used at the start, for each eval and when resuming."""
        self.shard = shard
        self.tokens = np.load(self.files[shard], mmap_mode="r")
        self.pos = pos

    def next_batch(self):
        B, T = self.B, self.T
        need = B * T + 1                       # one extra token for the last answer

        if self.pos + need > len(self.tokens):
            self.reset((self.shard + 1) % len(self.files), 0)

        chunk = self.tokens[self.pos:self.pos + need].astype(np.int64)
        buf = torch.from_numpy(chunk)
        self.pos += B * T

        x = buf[:-1].view(B, T)                # inputs
        y = buf[1:].view(B, T)                 # answers, moved one step right
        return (x.pin_memory().to(self.device, non_blocking=True),
                y.pin_memory().to(self.device, non_blocking=True))

    def state_dict(self):
        return {"shard": self.shard, "pos": self.pos}

    def load_state_dict(self, state):
        self.reset(state["shard"], state["pos"])


class ChatPackedLoader:
    """Stage 2. Packs many tokenized conversations end to end into 1024 token rows."""

    def __init__(self, conversations, tokenizer, batch, seq_len, device):
        raise NotImplementedError

    def next_batch(self):
        # TODO 4: return x, y, mask. Loss on all tokens is fine in stage 2.
        raise NotImplementedError


class SFTLoader:
    """Stage 3. One conversation per row, padded to the longest in the batch."""

    def __init__(self, conversations, tokenizer, batch, device, shuffle=True):
        raise NotImplementedError

    def __iter__(self):
        # TODO 5: yield x, y, mask. Pad with pad_id and set mask 0 on padding.
        raise NotImplementedError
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
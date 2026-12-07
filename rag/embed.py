"""
Turns text into search vectors with bge-small, using plain transformers.
This skips the sentence-transformers library, which pulls in TensorFlow on this machine.
bge-small reads the text and we keep the vector of its first token, then scale it to length 1.
"""
import torch   # must load first on Windows
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import numpy as np
from tqdm import tqdm

from rag import EMBED_MODEL


class Embedder:
    def __init__(self, device="cuda", max_length=320):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
        self.model = AutoModel.from_pretrained(EMBED_MODEL, torch_dtype=torch.float16).to(device).eval()
        self.device, self.max_length = device, max_length

    @torch.no_grad()
    def encode(self, texts, batch_size=256, progress=False):
        # sort by length so each batch has similar sizes, which is much faster
        order = np.argsort([len(t) for t in texts])[::-1]
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float16)
        batches = range(0, len(texts), batch_size)
        for i in (tqdm(batches, desc="embedding") if progress else batches):
            idx = order[i:i + batch_size]
            enc = self.tok([texts[j] for j in idx], padding=True, truncation=True,
                           max_length=self.max_length, return_tensors="pt").to(self.device)
            cls = self.model(**enc).last_hidden_state[:, 0]
            cls = torch.nn.functional.normalize(cls.float(), dim=-1)
            out[idx] = cls.cpu().numpy().astype(np.float16)
        return out

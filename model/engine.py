"""
Fast text generation with a KV cache.
Without a cache, every new token reruns the whole conversation. With it, each new
token only runs one position and reuses saved keys and values.
"""
import torch


class KVCache:
    def __init__(self, n_layer, batch, n_head, max_len, head_dim, device, dtype):
        # TODO 1: self.k and self.v as zeros of shape
        #   (n_layer, batch, n_head, max_len, head_dim)
        #   self.pos = 0
        raise NotImplementedError

    def update(self, layer_idx, k, v):
        """Write new k, v at self.pos and return everything cached so far for this layer."""
        # TODO 2: T = k.size(2); write into [pos : pos+T]
        #   return self.k[layer_idx, :, :, :pos+T], self.v[layer_idx, :, :, :pos+T]
        #   Note: only move self.pos forward after the LAST layer, see advance()
        raise NotImplementedError

    def advance(self, T):
        self.pos += T


@torch.no_grad()
def sample_next(logits, temperature, top_k):
    """logits shape (B, vocab) for the last position. Return (B, 1) token ids."""
    # TODO 3: if temperature == 0: argmax
    #   logits = logits / temperature
    #   keep top_k, set the rest to -inf
    #   probs = softmax; torch.multinomial(probs, 1)
    raise NotImplementedError


@torch.no_grad()
def generate(model, tokens, max_new_tokens, temperature=0.8, top_k=50, stop_ids=()):
    """
    tokens: list of ints for the prompt.
    Yields one new token id at a time so the web app can stream it.
    Stops at any id in stop_ids, for example <|assistant_end|>.
    """
    # TODO 4:
    #   build KVCache sized len(tokens) + max_new_tokens
    #   prefill: logits, _ = model(prompt_tensor, kv_cache=cache); cache.advance(len(tokens))
    #   loop: next = sample_next(logits[:, -1, :]); yield it; stop if in stop_ids
    #         logits, _ = model(next, kv_cache=cache); cache.advance(1)
    # Check: output with cache and without cache must match when temperature = 0.
    raise NotImplementedError

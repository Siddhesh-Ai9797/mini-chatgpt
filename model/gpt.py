"""
The GPT model. A decoder only transformer with modern upgrades:
RMSNorm, rotary positions, no bias, tied embeddings, fast attention.
About 110 million parameters with the numbers in config.py.
Test: python -m model.gpt
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.type_as(x) * self.weight


def precompute_rope(head_dim, seq_len, theta):
    """One angle for every position and every pair of channels."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(seq_len).float()
    angles = torch.outer(positions, inv_freq)          # shape seq_len, head_dim / 2
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs of channels in x by the angle for their position."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head          # 64
        self.layer_idx = layer_idx
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.proj.IS_RESIDUAL = True

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)

        # split 768 into 12 heads of 64, then put heads before time
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        # block the future when q and k cover the same positions
        is_causal = q.size(2) == k.size(2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0,
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)   # glue 12 heads back into 768
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, cfg.mlp_ratio * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.mlp_ratio * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.proj.IS_RESIDUAL = True

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg, layer_idx)
        self.norm2 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, kv_cache=None):
        x = x + self.attn(self.norm1(x), cos, sin, kv_cache)
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight

        head_dim = cfg.n_embd // cfg.n_head
        cos, sin = precompute_rope(head_dim, cfg.context_len * 2, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        std = self.cfg.init_std
        if isinstance(m, nn.Linear):
            # 12 layers all add into x, so start their output layers smaller
            if getattr(m, "IS_RESIDUAL", False):
                std = std / math.sqrt(2 * self.cfg.n_layer)
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=std)

    def forward(self, idx, targets=None, loss_mask=None, kv_cache=None):
        B, T = idx.shape
        start = kv_cache.pos if kv_cache is not None else 0
        assert start + T <= self.cos.size(0), "sequence too long"
        cos, sin = self.cos[start:start + T], self.sin[start:start + T]

        x = self.wte(idx)
        for block in self.blocks:
            x = block(x, cos, sin, kv_cache)
        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            if loss_mask is not None:
                targets = targets.masked_fill(loss_mask == 0, -1)
            loss = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def configure_optimizer(self, lr, weight_decay, betas, eps, device_type):
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]       # big matrices
        no_decay = [p for p in params if p.dim() < 2]     # norm weights
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps,
                                 fused=(device_type == "cuda"))


if __name__ == "__main__":
    import time
    import numpy as np

    torch.manual_seed(1337)
    cfg = ModelConfig()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)

    # Test 1: size and starting loss
    model = GPT(cfg).cuda()
    print(f"params: {model.num_params() / 1e6:.1f}M, expected about 110M")
    x = torch.randint(0, cfg.vocab_size, (2, 64), device="cuda")
    _, loss = model(x, x)
    print(f"start loss: {loss.item():.2f}, expected about {math.log(cfg.vocab_size):.2f}")

    # Test 2: can it memorize one small batch of real text?
    data = np.load("artifacts/data/pretrain_test/shard_0001.npy")
    buf = torch.from_numpy(data[:4 * 256 + 1].astype(np.int64)).cuda()
    xb, yb = buf[:-1].view(4, 256), buf[1:].view(4, 256)
    opt = model.configure_optimizer(1e-3, 0.0, (0.9, 0.95), 1e-8, "cuda")
    for step in range(200):
        with autocast:
            _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == 199:
            print(f"memorize step {step}: loss {loss.item():.3f}")

    # Test 3: speed and memory at the real batch size
    del model, opt
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = GPT(cfg).cuda()
    model = torch.compile(model)
    opt = model.configure_optimizer(6e-4, 0.1, (0.9, 0.95), 1e-8, "cuda")
    xb = torch.randint(0, cfg.vocab_size, (8, 1024), device="cuda")
    for i in range(6):
        if i == 1:
            torch.cuda.synchronize()
            t0 = time.time()
        with autocast:
            _, loss = model(xb, xb)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    tok_per_sec = 5 * 8 * 1024 / (time.time() - t0)
    print(f"speed: {tok_per_sec:,.0f} tokens per second")
    print(f"peak memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    print(f"3B tokens would take about {3e9 / tok_per_sec / 3600:.1f} hours")
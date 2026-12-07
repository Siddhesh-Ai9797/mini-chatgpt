"""
LoRA: train small add-on matrices instead of the whole model.
For a frozen weight W, the layer computes W x + (B A x) * scale.
A and B are thin, so only about 1 percent of the weights train.
At the end, merge() adds B A into W, so the result is a normal checkpoint.
"""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        # A starts small and random, B starts at zero, so training starts from the original model
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.A.t().to(x.dtype) @ self.B.t().to(x.dtype)) * self.scale

    def delta(self):
        return (self.B @ self.A) * self.scale


TARGETS = ["attn.qkv", "attn.proj", "mlp.fc", "mlp.proj"]


def add_lora(model, r=16, alpha=32):
    """Freeze the whole model, then wrap the four big matrices in every block."""
    for p in model.parameters():
        p.requires_grad = False
    wrapped = {}
    for i, block in enumerate(model.blocks):
        for name in TARGETS:
            parent_name, child_name = name.split(".")
            parent = getattr(block, parent_name)
            lora = LoRALinear(getattr(parent, child_name), r, alpha)
            setattr(parent, child_name, lora)
            wrapped[f"blocks.{i}.{name}.weight"] = lora
    return wrapped


def lora_parameters(wrapped):
    return [p for m in wrapped.values() for p in (m.A, m.B)]


@torch.no_grad()
def merged_state(base_state, wrapped):
    """Return the original weights with every LoRA change added in, as full precision."""
    state = {k: v.clone() for k, v in base_state.items()}
    for key, lora in wrapped.items():
        state[key] = state[key].float() + lora.delta().float().cpu()
    return state

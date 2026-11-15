"""
Helpers shared by all four training stages.
"""
import math
import os
import sys
from pathlib import Path

import torch


def arg(name, default=None):
    """Read a setting like --out=/some/path from the command line."""
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


def load_model(path, device="cuda"):
    """Build a GPT with the size saved inside the checkpoint, then load its weights.
    Works for the 110M and the 514M models without changing any code."""
    from config import ModelConfig
    from model.gpt import GPT
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**state["config"]) if state.get("config") else ModelConfig()
    model = GPT(cfg).to(device)
    model.load_state_dict(state["model"])
    return model, cfg, state


def setup_device(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.set_float32_matmul_precision("high")      # faster matrix math on the GPU
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return "cuda", autocast


def cosine_lr(step, warmup, max_steps, max_lr, min_lr):
    """Climb in a straight line during warmup, then curve down to min_lr."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    ratio = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (max_lr - min_lr)


def flat_then_decay_lr(step, max_steps, max_lr, decay_last_frac):
    """Stage 2 schedule. Flat, then straight down to 0 over the last part."""
    decay_start = int(max_steps * (1 - decay_last_frac))
    if step < decay_start:
        return max_lr
    return max_lr * (max_steps - step) / max(1, max_steps - decay_start)


@torch.no_grad()
def estimate_loss(model, loader, batches, autocast):
    """Average loss over the same test batches every time, so numbers are comparable."""
    model.eval()
    loader.reset()
    total = 0.0
    for _ in range(batches):
        x, y = loader.next_batch()
        with autocast:
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / batches


def save_checkpoint(ckpt_dir, model, optimizer, step, config, loader_state=None,
                    weights_copy=True):
    os.makedirs(ckpt_dir, exist_ok=True)
    raw = getattr(model, "_orig_mod", model)          # unwrap torch.compile

    weights = {"model": raw.state_dict(), "step": step, "config": config}
    if weights_copy:                                   # small file to keep
        torch.save(weights, os.path.join(ckpt_dir, f"step_{step:05d}.pt"))

    # big file with everything needed to resume, overwritten each time
    full = {**weights, "optimizer": optimizer.state_dict(), "loader": loader_state}
    torch.save(full, os.path.join(ckpt_dir, "latest.pt"))


def load_checkpoint(path, model, optimizer=None):
    state = torch.load(path, map_location="cpu", weights_only=False)
    raw = getattr(model, "_orig_mod", model)
    raw.load_state_dict(state["model"])
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    return state


def start_mlflow(paths, run_name, params):
    import mlflow
    uri = paths.mlflow_uri
    if uri.startswith("file:"):
        uri = Path(uri[len("file:"):]).resolve().as_uri()   # Windows needs a full path
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(paths.mlflow_experiment)
    mlflow.start_run(run_name=run_name)
    mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
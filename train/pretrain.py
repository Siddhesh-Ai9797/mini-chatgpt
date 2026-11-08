"""
Stage 1: pretraining. The model reads 2.2 billion tokens and learns English.
Quick test: python -m train.pretrain --test
Real run:   python -m train.pretrain
Resume:     python -m train.pretrain --resume
"""
import torch   # must load first on Windows
import os
import sys
import time
from dataclasses import asdict

import mlflow

from config import ModelConfig, PretrainConfig, Paths
from model.gpt import GPT
from data.dataloader import PretrainLoader
from tokenizer.tokenizer import ChatTokenizer
from train.common import (setup_device, cosine_lr, estimate_loss,
                          save_checkpoint, load_checkpoint, start_mlflow)

PROMPTS = [
    "The meaning of life is",
    "Photosynthesis is the process",
    "In 1969, the first",
]


@torch.no_grad()
def sample(raw_model, tok, prompt, autocast, n_tokens=40):
    """Write a short continuation so we can read how the model is doing."""
    raw_model.eval()
    ids = torch.tensor([tok.encode(prompt, prepend_bos=True)], device="cuda")
    for _ in range(n_tokens):
        with autocast:
            logits, _ = raw_model(ids)
        probs = torch.softmax(logits[:, -1, :].float() / 0.8, dim=-1)
        ids = torch.cat([ids, torch.multinomial(probs, 1)], dim=1)
    raw_model.train()
    return tok.decode(ids[0, 1:].tolist())


def main():
    test = "--test" in sys.argv
    resume = "--resume" in sys.argv
    mcfg, cfg, paths = ModelConfig(), PretrainConfig(), Paths()

    if test:   # tiny version to check everything works
        cfg.max_steps, cfg.warmup_steps = 30, 5
        cfg.eval_every, cfg.sample_every, cfg.checkpoint_every = 10, 15, 30
        cfg.total_batch_tokens = cfg.micro_batch * cfg.seq_len * 4

    grad_accum = cfg.total_batch_tokens // (cfg.micro_batch * cfg.seq_len)
    ckpt_dir = paths.ckpt_pretrain + ("_test" if test else "")

    # 1. Build everything
    device, autocast = setup_device(cfg.seed)
    tok = ChatTokenizer(f"{paths.tokenizer_dir}/tokenizer.json")
    raw = GPT(mcfg).to(device)
    optimizer = raw.configure_optimizer(cfg.max_lr, cfg.weight_decay,
                                        (cfg.beta1, cfg.beta2), cfg.eps, device)
    train_loader = PretrainLoader(paths.pretrain_shards, "train", cfg.micro_batch, cfg.seq_len, device)
    val_loader = PretrainLoader(paths.pretrain_shards, "val", cfg.micro_batch, cfg.seq_len, device)

    # 2. Resume if asked
    start_step = 0
    if resume:
        state = load_checkpoint(os.path.join(ckpt_dir, "latest.pt"), raw, optimizer)
        start_step = state["step"] + 1
        train_loader.load_state_dict(state["loader"])
        print(f"resumed after step {state['step']}")

    model = torch.compile(raw) if cfg.compile else raw

    print(f"params {raw.num_params() / 1e6:.1f}M | grad_accum {grad_accum} | steps {cfg.max_steps}")
    start_mlflow(paths, "pretrain-test" if test else "pretrain",
                 {**asdict(mcfg), **asdict(cfg), "grad_accum": grad_accum})

    # 3. Train
    for step in range(start_step, cfg.max_steps):
        last = step == cfg.max_steps - 1

        # a. check the test loss now and then
        if step % cfg.eval_every == 0 or last:
            val_loss = estimate_loss(model, val_loader, cfg.eval_batches, autocast)
            print(f"step {step:5d} | VAL LOSS {val_loss:.4f}")
            mlflow.log_metric("val_loss", val_loss, step=step)

        # b. read some samples now and then
        if (step > 0 and step % cfg.sample_every == 0) or last:
            texts = [sample(raw, tok, p, autocast) for p in PROMPTS]
            for t in texts:
                print("    ", repr(t))
            mlflow.log_text("\n\n".join(texts), f"samples/step_{step:05d}.txt")

        # c. one training step = grad_accum small batches
        t0 = time.time()
        lr = cosine_lr(step, cfg.warmup_steps, cfg.max_steps, cfg.max_lr, cfg.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        loss_sum = 0.0
        for _ in range(grad_accum):
            x, y = train_loader.next_batch()
            with autocast:
                _, loss = model(x, y)
            loss = loss / grad_accum          # so the total matches one big batch
            loss_sum += loss.detach()
            loss.backward()                   # gradients add up across small batches

        norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

        dt = time.time() - t0
        tok_per_sec = grad_accum * cfg.micro_batch * cfg.seq_len / dt

        # d. print and log
        if step % 10 == 0 or last:
            hours_left = (cfg.max_steps - step - 1) * dt / 3600
            print(f"step {step:5d} | loss {loss_sum.item():.4f} | lr {lr:.2e} | "
                  f"norm {norm:.2f} | {tok_per_sec:,.0f} tok/s | {hours_left:.1f} h left")
            mlflow.log_metrics({"train_loss": loss_sum.item(), "lr": lr,
                                "grad_norm": norm.item(), "tokens_per_sec": tok_per_sec},
                               step=step)

        # e. save now and then
        if (step > 0 and step % cfg.checkpoint_every == 0) or last:
            save_checkpoint(ckpt_dir, raw, optimizer, step, asdict(mcfg), train_loader.state_dict())
            print(f"    saved checkpoint at step {step}")

    mlflow.end_run()
    print("pretraining done")


if __name__ == "__main__":
    main()
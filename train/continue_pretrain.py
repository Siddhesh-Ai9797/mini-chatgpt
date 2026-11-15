"""
Stage 1b: continue pretraining on unused FineWeb pages plus Simple English Wikipedia.
Quick test: python -m train.continue_pretrain --test
Real run:   python -m train.continue_pretrain
Resume:     python -m train.continue_pretrain --resume
"""
import torch   # must load first on Windows
import os
import sys
import time
from dataclasses import asdict

import mlflow

from config import ModelConfig, ContinuePretrainConfig, Paths
from model.gpt import GPT
from data.dataloader import PretrainLoader, MixLoader
from tokenizer.tokenizer import ChatTokenizer
from train.common import (setup_device, cosine_lr, estimate_loss,
                          save_checkpoint, load_checkpoint, start_mlflow)
from train.pretrain import sample, PROMPTS
from eval.fact_probe import probe_score


def main():
    test = "--test" in sys.argv
    resume = "--resume" in sys.argv
    mcfg, cfg, paths = ModelConfig(), ContinuePretrainConfig(), Paths()

    if test:
        cfg.max_steps, cfg.warmup_steps = 30, 5
        cfg.eval_every, cfg.sample_every, cfg.checkpoint_every = 15, 15, 30
        cfg.total_batch_tokens = cfg.micro_batch * cfg.seq_len * 4

    grad_accum = cfg.total_batch_tokens // (cfg.micro_batch * cfg.seq_len)
    ckpt_dir = paths.ckpt_pretrain2 + ("_test" if test else "")

    # 1. Model starts from the first pretraining run
    device, autocast = setup_device(cfg.seed)
    tok = ChatTokenizer()
    raw = GPT(mcfg).to(device)
    load_checkpoint(cfg.base_ckpt, raw)
    optimizer = raw.configure_optimizer(cfg.max_lr, cfg.weight_decay,
                                        (cfg.beta1, cfg.beta2), cfg.eps, device)

    # 2. Data: 70 percent new FineWeb, 30 percent Simple Wikipedia
    web = PretrainLoader(paths.pretrain_shards, "train", cfg.micro_batch, cfg.seq_len,
                         device, first_shard=cfg.first_fineweb_shard)
    wiki = PretrainLoader(paths.wiki_shards, "all", cfg.micro_batch, cfg.seq_len, device)
    train_loader = MixLoader([web, wiki], [1 - cfg.wiki_fraction, cfg.wiki_fraction], cfg.seed)
    val_loader = PretrainLoader(paths.pretrain_shards, "val", cfg.micro_batch, cfg.seq_len, device)

    start_step = 0
    if resume:
        state = load_checkpoint(os.path.join(ckpt_dir, "latest.pt"), raw, optimizer)
        start_step = state["step"] + 1
        train_loader.load_state_dict(state["loader"])
        print(f"resumed after step {state['step']}")

    model = torch.compile(raw)
    print(f"grad_accum {grad_accum} | steps {cfg.max_steps}")
    start_mlflow(paths, "pretrain2-test" if test else "pretrain2",
                 {**asdict(cfg), "grad_accum": grad_accum})

    if start_step == 0:
        score = probe_score(raw, tok, autocast)
        print(f"fact score before: {score:.0%}")
        mlflow.log_metric("fact_score", score, step=0)

    # 3. Train
    for step in range(start_step, cfg.max_steps):
        last = step == cfg.max_steps - 1

        if (step > 0 and step % cfg.eval_every == 0) or last:
            val_loss = estimate_loss(model, val_loader, cfg.eval_batches, autocast)
            score = probe_score(raw, tok, autocast)
            print(f"step {step:5d} | VAL LOSS {val_loss:.4f} | fact score {score:.0%}")
            mlflow.log_metrics({"val_loss": val_loss, "fact_score": score}, step=step)

        if (step > 0 and step % cfg.sample_every == 0) or last:
            for p in PROMPTS:
                print("    ", repr(sample(raw, tok, p, autocast)))

        t0 = time.time()
        lr = cosine_lr(step, cfg.warmup_steps, cfg.max_steps, cfg.max_lr, cfg.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        loss_sum = 0.0
        for _ in range(grad_accum):
            x, y = train_loader.next_batch()
            with autocast:
                _, loss = model(x, y)
            loss = loss / grad_accum
            loss_sum += loss.detach()
            loss.backward()

        norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        tok_per_sec = cfg.total_batch_tokens / dt

        if step % 10 == 0 or last:
            mem = torch.cuda.max_memory_allocated() / 1e9
            print(f"step {step:5d} | loss {loss_sum.item():.4f} | lr {lr:.2e} | "
                  f"norm {norm:.2f} | {tok_per_sec:,.0f} tok/s | mem {mem:.1f} GB | "
                  f"{(cfg.max_steps - step - 1) * dt / 3600:.1f} h left")
            mlflow.log_metrics({"train_loss": loss_sum.item(), "lr": lr,
                                "tokens_per_sec": tok_per_sec}, step=step)

        if (step > 0 and step % cfg.checkpoint_every == 0) or last:
            save_checkpoint(ckpt_dir, raw, optimizer, step, asdict(mcfg),
                            train_loader.state_dict())
            print(f"    saved checkpoint at step {step}")

    mlflow.end_run()
    print("continued pretraining done")


if __name__ == "__main__":
    main()
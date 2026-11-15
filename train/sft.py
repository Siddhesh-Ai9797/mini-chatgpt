"""
Stage 3: instruction tuning on short, direct answers.
Quick test: python -m train.sft --test
Real run:   python -m train.sft
Other base: python -m train.sft artifacts/checkpoints/chat/step_01382.pt
Options:    --out=artifacts/checkpoints/sft500   folder to save into
            --micro=16                           bigger micro batch for a big GPU
"""
import torch   # must load first on Windows
import sys
import time
from dataclasses import asdict

import mlflow

from config import SFTConfig, Paths
from tokenizer.tokenizer import ChatTokenizer
from data.chat_datasets import prepare_sft_mix
from data.dataloader import ChatPackedLoader
from train.common import (arg, load_model, setup_device, flat_then_decay_lr,
                          save_checkpoint, start_mlflow)
from train.chat_train import estimate_chat_loss, show_replies
from eval.basic_qa import QA, answer


def basic_qa_score(raw, tok, autocast):
    raw.eval()
    correct = sum(any(k in answer(raw, tok, q, autocast).lower() for k in keys) for q, keys in QA)
    raw.train()
    return correct / len(QA)


def main():
    test = "--test" in sys.argv
    base = next((a for a in sys.argv[1:] if a.endswith(".pt")),
                "artifacts/checkpoints/chat2/step_01382.pt")
    cfg, paths = SFTConfig(), Paths()
    cfg.micro_batch = int(arg("micro", cfg.micro_batch))
    assert cfg.total_batch_tokens % (cfg.micro_batch * cfg.seq_len) == 0, "micro batch must divide the total batch"
    grad_accum = cfg.total_batch_tokens // (cfg.micro_batch * cfg.seq_len)   # 16 with micro 4
    ckpt_dir = arg("out", paths.ckpt_sft) + ("_test" if test else "")

    # 1. Data
    device, autocast = setup_device(1337)
    tok = ChatTokenizer()
    train_ids, train_mask, val_ids, val_mask = prepare_sft_mix(cfg, tok, paths, test=test)
    train_loader = ChatPackedLoader(train_ids, train_mask, cfg.micro_batch, cfg.seq_len, device)
    val_loader = ChatPackedLoader(val_ids, val_mask, cfg.micro_batch, cfg.seq_len, device)

    tokens_per_step = grad_accum * cfg.micro_batch * cfg.seq_len
    max_steps = int(cfg.epochs * len(train_ids) // tokens_per_step)
    if test:
        max_steps, cfg.eval_every = 20, 10

    # 2. Model, starting from the Stage 2 chat model
    raw, mcfg, _ = load_model(base, device)          # size comes from the checkpoint
    print(f"{raw.num_params() / 1e6:.1f}M params | saving to {ckpt_dir}")
    optimizer = raw.configure_optimizer(cfg.max_lr, cfg.weight_decay, (0.9, 0.95), 1e-8, device)
    model = torch.compile(raw)

    print(f"base {base} | grad_accum {grad_accum} | steps {max_steps}")
    start_mlflow(paths, "sft-test" if test else "sft",
                 {**asdict(cfg), "grad_accum": grad_accum, "max_steps": max_steps, "base": base})

    score = basic_qa_score(raw, tok, autocast)
    print(f"basic QA before: {score:.0%}")
    mlflow.log_metric("basic_qa", score, step=0)

    # 3. Train
    for step in range(max_steps):
        last = step == max_steps - 1

        t0 = time.time()
        lr = flat_then_decay_lr(step, max_steps, cfg.max_lr, cfg.decay_last_frac)
        for group in optimizer.param_groups:
            group["lr"] = lr

        loss_sum = 0.0
        for _ in range(grad_accum):
            x, y, m = train_loader.next_batch()
            with autocast:
                _, loss = model(x, y, loss_mask=m)
            loss = loss / grad_accum
            loss_sum += loss.detach()
            loss.backward()

        norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0

        if step % 10 == 0 or last:
            print(f"step {step:4d} | loss {loss_sum.item():.4f} | lr {lr:.2e} | "
                  f"norm {norm:.2f} | {tokens_per_step / dt:,.0f} tok/s | "
                  f"{(max_steps - step - 1) * dt / 60:.0f} min left")
            mlflow.log_metrics({"train_loss": loss_sum.item(), "lr": lr}, step=step)

        if (step > 0 and step % cfg.eval_every == 0) or last:
            val_loss = estimate_chat_loss(model, val_loader, cfg.eval_batches, autocast)
            score = basic_qa_score(raw, tok, autocast)
            print(f"step {step:4d} | VAL LOSS {val_loss:.4f} | basic QA {score:.0%}")
            mlflow.log_metrics({"val_loss": val_loss, "basic_qa": score}, step=step)
            show_replies(raw, tok, autocast, step)

        if (step > 0 and step % cfg.checkpoint_every == 0) or last:
            save_checkpoint(ckpt_dir, raw, optimizer, step, asdict(mcfg))
            print(f"    saved checkpoint at step {step}")

    mlflow.end_run()
    print("instruction tuning done")


if __name__ == "__main__":
    main()
"""
Stage 2: chat training. Teaches the conversation format and when to stop.
Quick test: python -m train.chat_train --test
Real run:   python -m train.chat_train
Options:    a base checkpoint path ending in .pt
            --out=artifacts/checkpoints/chat500   folder to save into
            --micro=16                            bigger micro batch for a big GPU
"""
import torch   # must load first on Windows
import sys
import time
from dataclasses import asdict

import mlflow

from config import ChatTrainConfig, Paths
from tokenizer.tokenizer import ChatTokenizer
from data.chat_datasets import prepare_chat_mix
from data.dataloader import ChatPackedLoader
from train.common import (arg, load_model, setup_device, flat_then_decay_lr,
                          save_checkpoint, start_mlflow)

QUESTIONS = [
    "What is the capital of France?",
    "Give me three tips for staying healthy.",
    "What is 12 plus 7?",
]


@torch.no_grad()
def chat_reply(raw, tok, question, autocast, max_tokens=80):
    raw.eval()
    ids = tok.render_for_completion([{"role": "user", "content": question}])
    ids = torch.tensor([ids], device="cuda")
    out = []
    for _ in range(max_tokens):
        with autocast:
            logits, _ = raw(ids)
        logits = logits[:, -1, :].float() / 0.7
        top, _ = torch.topk(logits, 50)
        logits[logits < top[:, [-1]]] = -float("inf")
        next_id = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        if next_id.item() == tok.assistant_end:
            break
        out.append(next_id.item())
        ids = torch.cat([ids, next_id], dim=1)
    raw.train()
    return tok.decode(out)


@torch.no_grad()
def estimate_chat_loss(model, loader, batches, autocast):
    model.eval()
    loader.reset()
    total = 0.0
    for _ in range(batches):
        x, y, m = loader.next_batch()
        with autocast:
            _, loss = model(x, y, loss_mask=m)
        total += loss.item()
    model.train()
    return total / batches


def show_replies(raw, tok, autocast, step):
    texts = []
    for q in QUESTIONS:
        reply = chat_reply(raw, tok, q, autocast)
        print(f"     Q: {q}\n     A: {reply!r}")
        texts.append(f"Q: {q}\nA: {reply}")
    mlflow.log_text("\n\n".join(texts), f"replies/step_{step:05d}.txt")


def main():
    test = "--test" in sys.argv
    cfg, paths = ChatTrainConfig(), Paths()
    cfg.micro_batch = int(arg("micro", cfg.micro_batch))
    assert cfg.total_batch_tokens % (cfg.micro_batch * cfg.seq_len) == 0, "micro batch must divide the total batch"
    grad_accum = cfg.total_batch_tokens // (cfg.micro_batch * cfg.seq_len)   # 64 with micro 4
    base = next((a for a in sys.argv[1:] if a.endswith(".pt")),
                "artifacts/checkpoints/pretrain2/step_01899.pt")
    ckpt_dir = arg("out", "artifacts/checkpoints/chat2") + ("_test" if test else "")

    # 1. Data
    device, autocast = setup_device(1337)
    tok = ChatTokenizer()
    train_ids, train_mask, val_ids, val_mask = prepare_chat_mix(cfg, tok, paths, test=test)
    train_loader = ChatPackedLoader(train_ids, train_mask, cfg.micro_batch, cfg.seq_len, device)
    val_loader = ChatPackedLoader(val_ids, val_mask, cfg.micro_batch, cfg.seq_len, device)

    tokens_per_step = grad_accum * cfg.micro_batch * cfg.seq_len
    max_steps = int(cfg.epochs * len(train_ids) // tokens_per_step)
    if test:
        max_steps, cfg.eval_every = 20, 10

    # 2. Model, starting from the pretrained weights
    raw, mcfg, _ = load_model(base, device)          # size comes from the checkpoint
    print(f"starting from {base} | {raw.num_params() / 1e6:.1f}M params | saving to {ckpt_dir}")
    optimizer = raw.configure_optimizer(cfg.max_lr, cfg.weight_decay, (0.9, 0.95), 1e-8, device)
    model = torch.compile(raw)

    print(f"grad_accum {grad_accum} | steps {max_steps}")
    start_mlflow(paths, "chat-test" if test else "chat",
                 {**asdict(cfg), "grad_accum": grad_accum, "max_steps": max_steps})

    print("before chat training:")
    show_replies(raw, tok, autocast, 0)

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
                  f"{(max_steps - step - 1) * dt / 3600:.1f} h left")
            mlflow.log_metrics({"train_loss": loss_sum.item(), "lr": lr,
                                "grad_norm": norm.item()}, step=step)

        if (step > 0 and step % cfg.eval_every == 0) or last:
            val_loss = estimate_chat_loss(model, val_loader, cfg.eval_batches, autocast)
            print(f"step {step:4d} | VAL LOSS {val_loss:.4f}")
            mlflow.log_metric("val_loss", val_loss, step=step)
            show_replies(raw, tok, autocast, step)

        if (step > 0 and step % cfg.checkpoint_every == 0) or last:
            save_checkpoint(ckpt_dir, raw, optimizer, step, asdict(mcfg))
            print(f"    saved checkpoint at step {step}")

    mlflow.end_run()
    print("chat training done")


if __name__ == "__main__":
    main()
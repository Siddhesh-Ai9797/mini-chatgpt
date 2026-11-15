"""
Pretrain the 514M model on many GPUs with DDP.
Home test, no DDP:   python -m train.pretrain_ddp --test
Cloud test, 8 GPUs:  torchrun --standalone --nproc_per_node=8 -m train.pretrain_ddp --test
                         --data=/path/pretrain500 --math=/path/math500 --wiki=/path/wiki
                         --out=/path/checkpoints
Cloud, 8 GPUs:       torchrun --standalone --nproc_per_node=8 -m train.pretrain_ddp
                         --data=/path/pretrain500 --math=/path/math500 --wiki=/path/wiki
                         --out=/path/checkpoints
Resume:              add --resume
Note: DDP does not work on Windows with GPUs. Test the DDP parts on Linux.
"""
import torch   # must load first on Windows
import os
import sys
import time
from dataclasses import asdict
from datetime import timedelta

import mlflow
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from config import ModelConfig, Model500Config, BigPretrainConfig, Paths
from model.gpt import GPT
from data.dataloader import PretrainLoader, MixLoader
from tokenizer.tokenizer import ChatTokenizer
from train.common import arg, cosine_lr, save_checkpoint, load_checkpoint, start_mlflow
from train.pretrain import sample, PROMPTS
from eval.fact_probe import probe_score


def setup_ddp():
    ddp = "RANK" in os.environ                 # torchrun sets RANK, plain python doesn't
    if ddp:
        backend = "gloo" if sys.platform == "win32" else "nccl"
        # GPUs wait up to 30 minutes for each other, so a slow checkpoint save can't crash the run
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world = int(os.environ["WORLD_SIZE"])
    else:
        rank, local_rank, world = 0, 0, 1
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(device)
    return ddp, rank, local_rank, world, device


@torch.no_grad()
def val_loss(model, loader, batches, autocast, ddp, world, device):
    """Every GPU tests on its own slice, then we average the results."""
    model.eval()
    loader.reset()
    total = torch.zeros(1, device=device)
    for _ in range(batches):
        x, y = loader.next_batch()
        with autocast:
            _, loss = model(x, y)
        total += loss.detach()
    total /= batches
    if ddp:
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        total /= world
    model.train()
    return total.item()


def main():
    test = "--test" in sys.argv
    resume = "--resume" in sys.argv
    ddp, rank, local_rank, world, device = setup_ddp()
    master = rank == 0                          # only GPU 0 prints, tests and saves

    paths, cfg, mcfg = Paths(), BigPretrainConfig(), Model500Config()
    data_dir = arg("data", paths.pretrain500_shards)
    math_dir = arg("math", paths.math500_shards)
    wiki_dir = arg("wiki", paths.wiki_shards)
    ckpt_dir = arg("out", paths.ckpt_pretrain500)

    if test:   # tiny model on your old 110M data, to check the code runs
        mcfg = ModelConfig(n_layer=4, n_head=4, n_embd=256, context_len=cfg.seq_len)
        cfg.micro_batch = 4
        cfg.total_batch_tokens = cfg.micro_batch * cfg.seq_len * world * 2
        cfg.max_steps, cfg.warmup_steps = 30, 5
        cfg.eval_every, cfg.sample_every, cfg.checkpoint_every = 10, 15, 15
        data_dir = arg("data", paths.pretrain_shards)   # on Lambda, pass --data
        ckpt_dir = ckpt_dir + "_test"

    per_step = cfg.micro_batch * cfg.seq_len * world
    assert cfg.total_batch_tokens % per_step == 0, "batch sizes don't divide evenly"
    grad_accum = cfg.total_batch_tokens // per_step

    def log(msg):
        if master:
            print(msg, flush=True)
            os.makedirs(ckpt_dir, exist_ok=True)
            with open(os.path.join(ckpt_dir, "train_log.txt"), "a") as f:
                f.write(msg + "\n")

    # 1. Same seed on every GPU, so all copies start identical
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    tok = ChatTokenizer()

    raw = GPT(mcfg).to(device)
    optimizer = raw.configure_optimizer(cfg.max_lr, cfg.weight_decay,
                                        (cfg.beta1, cfg.beta2), cfg.eps, "cuda")

    # 2. Data, split between GPUs, mixed by weight: FineWeb Edu, FineMath, Wikipedia
    def loader(folder, split):
        return PretrainLoader(folder, split, cfg.micro_batch, cfg.seq_len, device, rank=rank, world=world)

    loaders = [loader(data_dir, "train")]
    weights = [1 - cfg.math_fraction - cfg.wiki_fraction]
    names = ["fineweb"]
    for folder, frac, name in [(math_dir, cfg.math_fraction, "math"), (wiki_dir, cfg.wiki_fraction, "wiki")]:
        if os.path.isdir(folder) and any(f.startswith("shard_") for f in os.listdir(folder)):
            loaders.append(loader(folder, "all"))
            weights.append(frac)
            names.append(name)
        elif test:   # at home there is no math data yet, so its share goes to FineWeb Edu
            weights[0] += frac
            log(f"no {name} data in {folder}, skipping it for this test")
        else:
            raise FileNotFoundError(f"no {name} shards found in {folder}")
    train_loader = MixLoader(loaders, weights, cfg.seed)
    log("data mix: " + ", ".join(f"{n} {w:.1%}" for n, w in zip(names, weights)))
    val_loader = PretrainLoader(data_dir, "val", cfg.micro_batch, cfg.seq_len, device, rank=rank, world=world)

    # 3. Resume, on every GPU, before wrapping in DDP
    start_step = 0
    if resume:
        state = load_checkpoint(os.path.join(ckpt_dir, "latest.pt"), raw, optimizer)
        start_step = state["step"] + 1
        train_loader.load_state_dict(state["loader"])
        log(f"resumed after step {state['step']}")

    model = torch.compile(raw)
    if ddp:
        model = DDP(model, device_ids=[local_rank], broadcast_buffers=False)

    log(f"GPUs {world} | params {raw.num_params() / 1e6:.1f}M | micro_batch {cfg.micro_batch} | "
        f"grad_accum {grad_accum} | steps {cfg.max_steps}")
    if master:
        start_mlflow(paths, "pretrain500-test" if test else "pretrain500",
                     {**asdict(mcfg), **asdict(cfg), "gpus": world, "grad_accum": grad_accum})

    # 4. Train
    for step in range(start_step, cfg.max_steps):
        last = step == cfg.max_steps - 1

        if (step > 0 and step % cfg.eval_every == 0) or last:
            vl = val_loss(model, val_loader, cfg.eval_batches, autocast, ddp, world, device)
            if master:
                score = probe_score(raw, tok, autocast)
                log(f"step {step:5d} | VAL LOSS {vl:.4f} | fact score {score:.0%}")
                mlflow.log_metrics({"val_loss": vl, "fact_score": score}, step=step)

        if master and ((step > 0 and step % cfg.sample_every == 0) or last):
            for p in PROMPTS:
                log("     " + repr(sample(raw, tok, p, autocast)))

        t0 = time.time()
        lr = cosine_lr(step, cfg.warmup_steps, cfg.max_steps, cfg.max_lr, cfg.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        loss_sum = torch.zeros(1, device=device)
        for micro in range(grad_accum):
            x, y = train_loader.next_batch()
            if ddp:   # only share gradients on the last small batch, to save time
                model.require_backward_grad_sync = (micro == grad_accum - 1)
            with autocast:
                _, loss = model(x, y)
            loss = loss / grad_accum
            loss_sum += loss.detach()
            loss.backward()

        if ddp:   # average the loss across GPUs, only for printing
            dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
            loss_sum /= world

        norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0

        if step % 10 == 0 or last:
            tok_per_sec = cfg.total_batch_tokens / dt
            mem = torch.cuda.max_memory_allocated() / 1e9
            log(f"step {step:5d} | loss {loss_sum.item():.4f} | lr {lr:.2e} | norm {norm:.2f} | "
                f"{tok_per_sec:,.0f} tok/s | mem {mem:.1f} GB | "
                f"{(cfg.max_steps - step - 1) * dt / 3600:.1f} h left")
            if master:
                mlflow.log_metrics({"train_loss": loss_sum.item(), "lr": lr,
                                    "tokens_per_sec": tok_per_sec}, step=step)

        if master and ((step > 0 and step % cfg.checkpoint_every == 0) or last):
            keep = (step % 5_000 == 0) or last
            save_checkpoint(ckpt_dir, raw, optimizer, step, asdict(mcfg),
                            train_loader.state_dict(), weights_copy=keep)
            log(f"     saved checkpoint at step {step}")

    if master:
        mlflow.end_run()
    log("pretraining done")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
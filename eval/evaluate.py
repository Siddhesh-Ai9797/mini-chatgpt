"""
Score one checkpoint on every task and log results to MLflow.
Run: python -m eval.evaluate --ckpt artifacts/checkpoints/sft/latest.pt --full

Fill this table in your README as you go:

| Stage    | Val loss | HellaSwag | ARC Easy | ARC Chal | MMLU | GSM8K |
|----------|----------|-----------|----------|----------|------|-------|
| pretrain |          |           |          |          |      |       |
| chat     |          |           |          |          |      |       |
| sft      |          |           |          |          |      |       |
| dpo      |          |           |          |          |      |       |
"""
from config import EvalConfig, Paths


def main():
    # TODO 1: parse --ckpt and --full
    # TODO 2: load model and tokenizer
    # TODO 3: base checkpoint runs hellaswag only, chat checkpoints run every task
    # TODO 4: log each score to MLflow and save results.json next to the checkpoint
    raise NotImplementedError


if __name__ == "__main__":
    main()

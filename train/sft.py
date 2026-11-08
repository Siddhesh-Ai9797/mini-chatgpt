"""
Stage 3: instruction tuning. A smaller, cleaner set of examples. Loss only on the
assistant's words, so the model learns to answer, not to copy questions.
Starts from artifacts/checkpoints/chat/latest.pt.
Run: python -m train.sft
"""
from config import ModelConfig, SFTConfig, Paths


def main():
    mcfg, cfg, paths = ModelConfig(), SFTConfig(), Paths()

    # TODO 1: load chat checkpoint
    # TODO 2: load the four datasets with their limits, about 20.8K conversations
    # TODO 3: SFTLoader with micro_batch 8, grad_accum 4
    # TODO 4: loop: _, loss = model(x, y, loss_mask=mask)
    #   lr: warmup 20 steps, then straight line to 0
    # TODO 5: every eval_every steps run eval.evaluate quick mode on arc_easy and gsm8k
    # TODO 6: save to paths.ckpt_sft

    # What to expect: about 650 steps, under an hour.
    #   ARC Easy should go up a few points compared with the chat checkpoint.
    raise NotImplementedError


if __name__ == "__main__":
    main()

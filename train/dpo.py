"""
Stage 4: preference tuning with DPO. The model sees pairs of answers to one prompt,
a better one and a worse one, and learns to make the better one more likely.
Starts from artifacts/checkpoints/sft/latest.pt.
Run: python -m train.dpo
"""
import torch.nn.functional as F
from config import ModelConfig, DPOConfig, Paths


def sequence_logprob(model, ids, mask):
    """Sum of log probabilities of the response tokens only."""
    # TODO 1: logits = model(ids[:, :-1]); logp = log_softmax
    #   gather logp at ids[:, 1:], multiply by mask[:, 1:], sum over time
    raise NotImplementedError


def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta):
    # TODO 2:
    #   logits = beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected))
    #   loss = -F.logsigmoid(logits).mean()
    #   reward_acc = (logits > 0).float().mean()
    #   return loss, reward_acc, logits.mean()
    raise NotImplementedError


def main():
    mcfg, cfg, paths = ModelConfig(), DPOConfig(), Paths()

    # TODO 3: policy = SFT checkpoint, trainable
    #         reference = another copy of SFT checkpoint, eval mode, requires_grad False
    # TODO 4: load_preference_pairs, render chosen and rejected with the tokenizer
    # TODO 5: loop over pairs, micro_batch 4, grad_accum 8, lr 1e-6 with 50 warmup steps
    # TODO 6: log loss, reward_acc, reward margin to MLflow
    # TODO 7: save to paths.ckpt_dpo

    # What to expect: loss starts at ln(2) = 0.693 and goes down.
    #   reward accuracy climbs from 0.5 toward 0.65 to 0.75.
    #   If replies get strange or very long, lower lr or raise beta.
    raise NotImplementedError


if __name__ == "__main__":
    main()

"""
Stage 2: chat training. Teaches the model the conversation format and special tokens.
Starts from artifacts/checkpoints/pretrain/latest.pt.
Run: python -m train.chat_train
"""
from config import ModelConfig, ChatTrainConfig, Paths


def main():
    mcfg, cfg, paths = ModelConfig(), ChatTrainConfig(), Paths()
    grad_accum = cfg.total_batch_tokens // (cfg.micro_batch * cfg.seq_len)   # 16

    # TODO 1: load the pretrain checkpoint into a new GPT
    # TODO 2: load every dataset in cfg.datasets with data.chat_datasets, shuffle together
    #   hold out 1 percent as validation
    # TODO 3: ChatPackedLoader, compute max_steps from total tokens / total_batch_tokens
    # TODO 4: same loop as pretraining but use flat_then_decay_lr
    # TODO 5: every eval_every steps: val loss, and a sample reply to "What is the capital of France?"
    # TODO 6: save to paths.ckpt_chat

    # What to expect: the model now replies in turns and stops at <|assistant_end|>.
    #   Expect about 1000 to 1500 steps, a few hours.
    raise NotImplementedError


if __name__ == "__main__":
    main()

"""
All the numbers for Mini ChatGPT live in this one file.
Every other file imports from here. Change numbers here, never inside other files.

The 110M settings are sized for one RTX 5060 Ti with 8 GB of memory.
The 514M settings are sized for 8 H100 GPUs with 80 GB each.
"""
from dataclasses import dataclass


# ---------------------------------------------------------------- paths
@dataclass
class Paths:
    artifacts: str = "artifacts"
    tokenizer_dir: str = "artifacts/tokenizer"
    pretrain_shards: str = "artifacts/data/pretrain"      # .npy token shards
    chat_data: str = "artifacts/data/chat"
    ckpt_pretrain: str = "artifacts/checkpoints/pretrain"
    ckpt_chat: str = "artifacts/checkpoints/chat"
    ckpt_sft: str = "artifacts/checkpoints/sft"
    ckpt_dpo: str = "artifacts/checkpoints/dpo"
    mlflow_uri: str = "file:../mlruns"                    # reuses ML Projects/mlruns
    mlflow_experiment: str = "mini-chatgpt"
    wiki_shards: str = "artifacts/data/wiki"
    ckpt_pretrain2: str = "artifacts/checkpoints/pretrain2"
    pretrain500_shards: str = "artifacts/data/pretrain500"
    math500_shards: str = "artifacts/data/math500"
    ckpt_pretrain500: str = "artifacts/checkpoints/pretrain500"


# ---------------------------------------------------------------- tokenizer
@dataclass
class TokenizerConfig:
    vocab_size: int = 32768              # 2 to the power 15, includes special tokens
    train_chars: int = 2_000_000_000     # characters of FineWeb Edu used to learn merges
    doc_cap_chars: int = 10_000          # cut very long pages so one page does not dominate
    special_tokens: tuple = (
        "<|bos|>",                # start of every document and every conversation
        "<|user_start|>", "<|user_end|>",
        "<|assistant_start|>", "<|assistant_end|>",
        "<|python_start|>", "<|python_end|>",    # optional calculator tool, stage 6
        "<|output_start|>", "<|output_end|>",
        "<|pad|>",
    )
    # Check after training: about 4.3 to 4.8 characters per token on English web text.


# ---------------------------------------------------------------- model
@dataclass
class ModelConfig:
    vocab_size: int = 32768
    context_len: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768                # head size = 768 / 12 = 64
    mlp_ratio: int = 4               # hidden layer of MLP = 3072
    dropout: float = 0.0             # no dropout for pretraining on lots of data
    bias: bool = False
    tie_embeddings: bool = True      # input and output embedding share one matrix
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-6
    init_std: float = 0.02
    # Expected size: 85M in the 12 blocks + 25.2M embedding = about 110M parameters.
    # Expected loss at step 0 with random weights: ln(32768) = 10.40


# ---------------------------------------------------------------- stage 1: pretraining
@dataclass
class PretrainConfig:
    dataset: str = "HuggingFaceFW/fineweb-edu"
    subset: str = "sample-10BT"
    target_tokens: int = 3_000_000_000   # stop after 3 billion tokens
    shard_tokens: int = 100_000_000      # 100M tokens per .npy file, about 200 MB each
    # shard 0 = validation, shards 1 to 30 = training. Total disk about 6.2 GB.

    micro_batch: int = 8                 # sequences per forward pass, sized for an 8 GB card
    seq_len: int = 1024
    total_batch_tokens: int = 524_288    # 2 to the power 19, same as GPT 2 paper
    # grad_accum = 524288 / (8 * 1024) = 64
    max_steps: int = 4_200               # 2.2e9 / 524288, about 20 tokens per weight
    warmup_steps: int = 300
    max_lr: float = 6e-4
    min_lr: float = 6e-5                 # 10 percent of max, cosine decay
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0

    eval_every: int = 250
    eval_batches: int = 20
    hellaswag_every: int = 1_000
    sample_every: int = 500
    checkpoint_every: int = 1_000
    dtype: str = "bfloat16"
    compile: bool = True                 # needs triton-windows on Windows, set False if it fails
    seed: int = 1337
    # Targets at the end: HellaSwag about 28 to 30 percent. Random guessing is 25 percent.
    # Actual result: test loss 3.28 after about 14 hours with torch.compile.

@dataclass
class ContinuePretrainConfig:
    base_ckpt: str = "artifacts/checkpoints/pretrain/step_04199.pt"
    first_fineweb_shard: int = 23        # shards 1 to 22 were used in the first run
    wiki_dataset: str = "wikimedia/wikipedia"
    wiki_subset: str = "20231101.simple"
    wiki_fraction: float = 0.3           # 30 percent of batches come from Wikipedia

    micro_batch: int = 4                 # safe for an 8 GB card
    seq_len: int = 1024
    total_batch_tokens: int = 524_288    # grad_accum = 128
    max_steps: int = 1_900               # about 1 billion tokens
    warmup_steps: int = 100
    max_lr: float = 3e-4                 # half of the first run, so we don't wreck what it learned
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0

    eval_every: int = 250
    eval_batches: int = 20
    sample_every: int = 500
    checkpoint_every: int = 250          # save often in case Windows restarts
    seed: int = 1337
    
@dataclass
class Model500Config(ModelConfig):
    n_layer: int = 24
    n_head: int = 10                 # head size = 1280 / 10 = 128
    n_embd: int = 1280
    context_len: int = 2048          # twice the 110M model, so it remembers more of a chat
    # Expected size: 472M in the blocks + 42M embedding = about 514M weights


@dataclass
class BigPretrainConfig:
    dataset: str = "HuggingFaceFW/fineweb-edu"
    subset: str = "sample-100BT"         # the 10BT sample is too small for 20B tokens
    target_tokens: int = 18_000_000_000  # FineWeb Edu part: 181 shards, about 36 GB
    shard_tokens: int = 100_000_000

    math_dataset: str = "HuggingFaceTB/finemath"
    math_subset: str = "finemath-4plus"  # the highest quality part, about 9.6B tokens
    math_target_tokens: int = 2_100_000_000   # 21 shards, about 4 GB

    # How batches are mixed during training. 20B tokens in total:
    math_fraction: float = 0.10          # about 2.0B tokens of math
    wiki_fraction: float = 0.015         # about 0.3B tokens, about 4 passes over Wikipedia
    # FineWeb Edu gets the rest, about 17.7B tokens

    num_gpus: int = 8
    micro_batch: int = 16                # per GPU, fits in 80 GB. Use 8 if out of memory
    seq_len: int = 2048
    total_batch_tokens: int = 524_288    # grad_accum = 524288 / (8 * 16 * 2048) = 2
    max_steps: int = 38_147              # 20e9 / 524288
    warmup_steps: int = 1_000
    max_lr: float = 3e-4                 # bigger models need a gentler rate
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0

    eval_every: int = 500
    eval_batches: int = 20
    sample_every: int = 2_000
    checkpoint_every: int = 1_000        # about every 18 minutes on 8 H100s
    seed: int = 1337
# ---------------------------------------------------------------- stage 2: chat training
@dataclass
class ChatTrainConfig:
    # Teaches the conversation format and special tokens. Starts from the pretrain checkpoint.
    datasets: tuple = (
        ("HuggingFaceTB/smol-smoltalk", None, "train"),   # about 460K conversations
        ("cais/mmlu", "auxiliary_train", "train"),          # about 100K multiple choice
        ("openai/gsm8k", "main", "train"),                  # 7473 math word problems
    )
    micro_batch: int = 4
    seq_len: int = 1024
    total_batch_tokens: int = 262_144    # grad_accum = 262144 / (4 * 1024) = 64
    epochs: int = 1
    max_lr: float = 2e-4
    warmup_steps: int = 0
    decay_last_frac: float = 0.2         # flat LR, then linear decay over the last 20 percent
    weight_decay: float = 0.0
    eval_every: int = 150
    eval_batches: int = 20
    checkpoint_every: int = 500


# ---------------------------------------------------------------- stage 3: instruction tuning
@dataclass
class SFTConfig:
    micro_batch: int = 4                 # small, so it fits in 8 GB with room to spare
    seq_len: int = 1024
    total_batch_tokens: int = 65_536     # grad_accum = 16
    epochs: int = 2
    max_lr: float = 8e-5
    decay_last_frac: float = 0.3
    weight_decay: float = 0.0
    eval_every: int = 50
    eval_batches: int = 20
    checkpoint_every: int = 200
    smoltalk_limit: int = 5_000
    alpaca_max_chars: int = 600          # keep only short answers


# ---------------------------------------------------------------- stage 4: preference tuning
@dataclass
class DPOConfig:
    dataset: str = "HuggingFaceH4/ultrafeedback_binarized"
    split: str = "train_prefs"           # about 61K pairs before filtering
    max_len: int = 1024                  # drop pairs longer than this, about 40K remain
    beta: float = 0.1
    micro_batch: int = 4                 # pairs per pass
    grad_accum: int = 8                  # 32 pairs per step
    epochs: int = 1                      # about 1250 steps
    max_lr: float = 1e-6
    warmup_steps: int = 50
    eval_every: int = 200
    # Watch: reward accuracy should climb from 0.5 toward 0.65 to 0.75.


# ---------------------------------------------------------------- evaluation
@dataclass
class EvalConfig:
    tasks: tuple = ("hellaswag", "arc_easy", "arc_challenge", "mmlu", "gsm8k")
    quick_examples: int = 500            # per task during training
    full_examples: int = 0               # 0 means use every example
    gsm8k_max_new_tokens: int = 256
    # Rough targets after SFT: ARC Easy 35 to 45 percent, MMLU about 30, GSM8K 2 to 5.


# ---------------------------------------------------------------- serving
@dataclass
class ServeConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    checkpoint: str = "artifacts/checkpoints/dpo/latest.pt"
    temperature: float = 0.8
    top_k: int = 50
    max_new_tokens: int = 512
    max_history_tokens: int = 1024       # cut old turns when the chat gets too long

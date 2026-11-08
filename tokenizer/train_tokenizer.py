"""
Stage 0: train the tokenizer.
Quick test:  python -m tokenizer.train_tokenizer --test
Real run:    python -m tokenizer.train_tokenizer
"""
import torch
import os
import sys
import time

from datasets import load_dataset
from tokenizers import Tokenizer, Regex, models, pre_tokenizers, decoders, trainers

from config import TokenizerConfig, PretrainConfig, Paths

# Rule for cutting text before merging. It keeps words, numbers, spaces and
# punctuation apart, so a merge never glues "dog" to the "." after it.
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

HELD_OUT_DOCS = 1000   # first 1000 pages are kept for testing, never trained on


def stream_docs(pcfg):
    return load_dataset(pcfg.dataset, name=pcfg.subset, split="train", streaming=True)


def training_text(pcfg, max_chars, cap):
    """Yield pages until max_chars characters are used. Skips the held out pages."""
    total = 0
    for i, doc in enumerate(stream_docs(pcfg)):
        if i < HELD_OUT_DOCS:
            continue
        text = doc["text"][:cap]
        total += len(text)
        yield text
        if total >= max_chars:
            break
        if i % 50_000 == 0:
            print(f"  read {total / 1e6:.0f}M characters")


def held_out_text(pcfg):
    texts = []
    for i, doc in enumerate(stream_docs(pcfg)):
        if i >= HELD_OUT_DOCS:
            break
        texts.append(doc["text"])
    return texts


def build_tokenizer():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def main():
    test = "--test" in sys.argv
    cfg, pcfg, paths = TokenizerConfig(), PretrainConfig(), Paths()
    max_chars = 50_000_000 if test else cfg.train_chars
    os.makedirs(paths.tokenizer_dir, exist_ok=True)

    # 1. Train
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab_size,
        special_tokens=list(cfg.special_tokens),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    print(f"training on {max_chars / 1e6:.0f}M characters")
    t0 = time.time()
    tok.train_from_iterator(training_text(pcfg, max_chars, cfg.doc_cap_chars), trainer=trainer)
    print(f"done in {time.time() - t0:.0f} seconds, vocab size {tok.get_vocab_size()}")

    name = "tokenizer_test.json" if test else "tokenizer.json"
    tok.save(os.path.join(paths.tokenizer_dir, name))

    # 2. Check that decode gives back the exact same text
    held = held_out_text(pcfg)
    sample = held[0][:1000]
    assert tok.decode(tok.encode(sample).ids) == sample, "round trip failed"
    print("round trip: ok")

    # 3. Compare with GPT 2 on text neither has trained on
    import tiktoken
    gpt2 = tiktoken.get_encoding("gpt2")
    chars = sum(len(t) for t in held)
    ours = sum(len(tok.encode(t).ids) for t in held)
    theirs = sum(len(gpt2.encode_ordinary(t)) for t in held)
    print(f"ours:  {chars / ours:.2f} characters per token, vocab {cfg.vocab_size}")
    print(f"gpt2:  {chars / theirs:.2f} characters per token, vocab 50257")

    # 4. Show how a sentence gets split
    s = "The transformer architecture changed machine learning forever."
    pieces = [tok.decode([i]) for i in tok.encode(s).ids]
    print(pieces)

    # 5. Special token ids
    for t in cfg.special_tokens:
        print(t, tok.token_to_id(t))


if __name__ == "__main__":
    main()
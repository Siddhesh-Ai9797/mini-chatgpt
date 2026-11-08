"""
Turns every dataset into one common format:
[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
"""


def load_smoltalk(limit=None):
    # TODO 1: rows already have a "messages" list. Drop system messages or merge
    #   them into the first user message.
    raise NotImplementedError


def load_mmlu_aux(limit=None):
    # TODO 2: user = question + choices labeled A, B, C, D + "Answer with the letter."
    #   assistant = the single correct letter
    raise NotImplementedError


def load_gsm8k(split="train", limit=None):
    # TODO 3: user = question, assistant = worked solution ending with "#### <number>"
    #   Optional stage 6: turn <<48/2=24>> markers into python tool tokens
    raise NotImplementedError


def load_arc(subset="ARC-Easy", split="train", limit=None):
    # TODO 4: same multiple choice format as MMLU
    raise NotImplementedError


def load_preference_pairs(dataset, split, max_len, tokenizer):
    """Stage 4. Return list of dicts with prompt, chosen, rejected messages."""
    # TODO 5: ultrafeedback has "chosen" and "rejected" message lists sharing a prompt
    #   drop pairs where either side is longer than max_len tokens
    raise NotImplementedError

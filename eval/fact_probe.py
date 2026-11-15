"""
20 basic facts written as sentence starts, for models that can't chat yet.
Run: python -m eval.fact_probe artifacts/checkpoints/pretrain/step_04199.pt
"""
import torch   # must load first on Windows
import sys

from tokenizer.tokenizer import ChatTokenizer
from train.common import load_model

PROBES = [
    ("The capital of France is", ["paris"]),
    ("The capital of Japan is", ["tokyo"]),
    ("The capital of Italy is", ["rome"]),
    ("The largest planet in our solar system is", ["jupiter"]),
    ("We live on the planet", ["earth"]),
    ("Plants take in a gas from the air called", ["carbon dioxide", "co2"]),
    ("Water boils at a temperature of", ["100"]),
    ("The number of days in a week is", ["seven", "7"]),
    ("A spider has", ["eight", "8 legs"]),
    ("On a clear day, the color of the sky is", ["blue"]),
    ("Romeo and Juliet was written by", ["shakespeare"]),
    ("Water freezes at a temperature of", ["0 ", "zero", "0°", "32"]),
    ("The largest ocean on Earth is the", ["pacific"]),
    ("The animal known as the king of the jungle is the", ["lion"]),
    ("H2O is the chemical formula for", ["water"]),
    ("The number of continents on Earth is", ["seven", "7"]),
    ("The opposite of hot is", ["cold"]),
    ("The organ that pumps blood through the body is the", ["heart"]),
    ("The closest star to Earth is the", ["sun"]),
    ("The Mona Lisa was painted by", ["leonardo", "da vinci"]),
]


@torch.no_grad()
def complete_greedy(model, tok, prompt, autocast, n_tokens=12):
    ids = torch.tensor([tok.encode(prompt, prepend_bos=True)], device="cuda")
    out = []
    for _ in range(n_tokens):
        with autocast:
            logits, _ = model(ids)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        out.append(next_id.item())
        ids = torch.cat([ids, next_id], dim=1)
    return tok.decode(out)


def probe_score(model, tok, autocast, verbose=False):
    was_training = model.training
    model.eval()
    correct = 0
    for prompt, keys in PROBES:
        text = complete_greedy(model, tok, prompt, autocast)
        ok = any(k in text.lower() for k in keys)
        correct += ok
        if verbose:
            print(f"[{'OK' if ok else '  '}] {prompt}{text!r}")
    if was_training:
        model.train()
    return correct / len(PROBES)


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "artifacts/checkpoints/pretrain/step_04199.pt"
    tok = ChatTokenizer()
    model, _, _ = load_model(ckpt)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    score = probe_score(model, tok, autocast, verbose=True)
    print(f"\nfact score: {score:.0%}")
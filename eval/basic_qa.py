"""
20 very basic questions. Scores a checkpoint on how many it gets right.
Run: python -m eval.basic_qa
Or:  python -m eval.basic_qa artifacts/checkpoints/chat/step_01382.pt
"""
import torch   # must load first on Windows
import sys

from tokenizer.tokenizer import ChatTokenizer
from train.common import load_model

QA = [
    ("What is the capital of France?", ["paris"]),
    ("What is the capital of Japan?", ["tokyo"]),
    ("What is the capital of Italy?", ["rome"]),
    ("What is the largest planet in our solar system?", ["jupiter"]),
    ("What planet do we live on?", ["earth"]),
    ("What gas do plants take in from the air?", ["carbon dioxide", "co2"]),
    ("What is the boiling point of water in Celsius?", ["100"]),
    ("How many days are in a week?", ["seven", "7 days"]),
    ("How many legs does a spider have?", ["eight", "8 legs"]),
    ("What color is the sky on a clear day?", ["blue"]),
    ("Who wrote Romeo and Juliet?", ["shakespeare"]),
    ("What is the freezing point of water in Celsius?", ["0 ", "zero", "0°"]),
    ("What is the largest ocean on Earth?", ["pacific"]),
    ("Which animal is known as the king of the jungle?", ["lion"]),
    ("What is H2O commonly called?", ["water"]),
    ("How many continents are there?", ["seven", "7 continents"]),
    ("What is the opposite of hot?", ["cold"]),
    ("Which organ pumps blood through the body?", ["heart"]),
    ("What is the closest star to Earth?", ["sun"]),
    ("Who painted the Mona Lisa?", ["leonardo", "da vinci"]),
]


@torch.no_grad()
def answer(model, tok, question, autocast, max_tokens=60):
    ids = tok.render_for_completion([{"role": "user", "content": question}])
    ids = torch.tensor([ids], device="cuda")
    out = []
    for _ in range(max_tokens):
        with autocast:
            logits, _ = model(ids)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)   # always the top choice
        if next_id.item() == tok.assistant_end:
            break
        out.append(next_id.item())
        ids = torch.cat([ids, next_id], dim=1)
    return tok.decode(out)


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "artifacts/checkpoints/chat/step_01382.pt"
    tok = ChatTokenizer()
    model, _, _ = load_model(ckpt)
    model.eval()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)

    correct = 0
    for q, keys in QA:
        a = answer(model, tok, q, autocast)
        ok = any(k in a.lower() for k in keys)
        correct += ok
        print(f"[{'OK' if ok else '  '}] {q}\n       {a[:150]!r}")
    print(f"\nscore: {correct}/{len(QA)} = {100 * correct / len(QA):.0f}%")


if __name__ == "__main__":
    main()
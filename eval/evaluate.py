"""
Score checkpoints on every benchmark and build a results table.
One checkpoint: python -m eval.evaluate artifacts/checkpoints/sft/step_00250.pt
All of them:    python -m eval.evaluate --all
Quick check:    add --quick to use only 200 questions per task
"""
import torch   # must load first on Windows
import json
import os
import sys
import time

from tokenizer.tokenizer import ChatTokenizer
from train.common import load_model
from eval import benchmarks as B

CHECKPOINTS = {
    "pretrain":  "artifacts/checkpoints/pretrain/step_04199.pt",
    "pretrain2": "artifacts/checkpoints/pretrain2/step_01899.pt",
    "chat":      "artifacts/checkpoints/chat/step_01382.pt",
    "chat2":     "artifacts/checkpoints/chat2/step_01382.pt",
    "sft":       "artifacts/checkpoints/sft/step_00250.pt",
}

BASE_TASKS = ["hellaswag", "arc_easy_cloze", "arc_challenge_cloze"]
CHAT_TASKS = BASE_TASKS + ["arc_easy_letter", "arc_challenge_letter",
                           "sciq_letter", "sciq_open", "basic_qa"]

TASKS = {
    "hellaswag":            lambda m, t, a, n: B.hellaswag(m, t, a, n),
    "arc_easy_cloze":       lambda m, t, a, n: B.arc_cloze(m, t, a, "ARC-Easy", n),
    "arc_challenge_cloze":  lambda m, t, a, n: B.arc_cloze(m, t, a, "ARC-Challenge", n),
    "arc_easy_letter":      lambda m, t, a, n: B.arc_letter(m, t, a, "ARC-Easy", n),
    "arc_challenge_letter": lambda m, t, a, n: B.arc_letter(m, t, a, "ARC-Challenge", n),
    "sciq_letter":          lambda m, t, a, n: B.sciq_letter(m, t, a, n),
    "sciq_open":            lambda m, t, a, n: B.sciq_open(m, t, a, n),
    "basic_qa":             lambda m, t, a, n: B.basic_qa(m, t, a, n),
}

RANDOM = {"hellaswag": 25, "arc_easy_cloze": 25, "arc_challenge_cloze": 25,
          "arc_easy_letter": 25, "arc_challenge_letter": 25, "sciq_letter": 25,
          "sciq_open": 0, "basic_qa": 0}


def evaluate(name, path, limit, tok, autocast):
    model, _, _ = load_model(path)        # works for 110M and 514M checkpoints
    model.eval()
    tasks = BASE_TASKS if "pretrain" in path else CHAT_TASKS
    results = {}
    for t in tasks:
        t0 = time.time()
        results[t] = TASKS[t](model, tok, autocast, limit)
        print(f"  {name:10s} {t:22s} {results[t] * 100:5.1f}%   ({time.time() - t0:.0f}s)")
    del model
    torch.cuda.empty_cache()
    return results


def table(all_results):
    lines = ["| Model | " + " | ".join(CHAT_TASKS) + " |",
             "|---" * (len(CHAT_TASKS) + 1) + "|",
             "| random | " + " | ".join(str(RANDOM[t]) for t in CHAT_TASKS) + " |"]
    for name, res in all_results.items():
        cells = [f"{res[t] * 100:.1f}" if t in res else "" for t in CHAT_TASKS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    quick = "--quick" in sys.argv
    limit = 200 if quick else None
    if "--all" in sys.argv:
        targets = CHECKPOINTS
    else:
        path = next(a for a in sys.argv[1:] if a.endswith(".pt"))
        targets = {os.path.basename(os.path.dirname(path)): path}

    tok = ChatTokenizer()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    os.makedirs("eval_results", exist_ok=True)

    all_results = {}
    for name, path in targets.items():
        print(f"\n== {name}: {path}")
        all_results[name] = evaluate(name, path, limit, tok, autocast)
        suffix = "_quick" if quick else ""
        with open(f"eval_results/{name}{suffix}.json", "w") as f:
            json.dump(all_results[name], f, indent=2)

    md = table(all_results)
    print("\n" + md)
    with open("eval_results/results" + ("_quick" if quick else "") + ".md", "w") as f:
        f.write(md + "\n")


if __name__ == "__main__":
    main()
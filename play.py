import torch   # must load first on Windows
import sys

from tokenizer.tokenizer import ChatTokenizer
from train.common import load_model

ckpt = sys.argv[1] if len(sys.argv) > 1 else "artifacts/checkpoints/pretrain/step_04199.pt"
tok = ChatTokenizer()
model, _, state = load_model(ckpt)        # works for 110M and 514M checkpoints
model.eval()
print(f"loaded checkpoint from step {state['step']}")
autocast = torch.autocast("cuda", dtype=torch.bfloat16)


@torch.no_grad()
def complete(prompt, n_tokens=80, temperature=0.8, top_k=50):
    ids = torch.tensor([tok.encode(prompt, prepend_bos=True)], device="cuda")
    for _ in range(n_tokens):
        with autocast:
            logits, _ = model(ids[:, -1024:])
        logits = logits[:, -1, :].float() / temperature
        top_values, _ = torch.topk(logits, top_k)
        logits[logits < top_values[:, [-1]]] = -float("inf")   # keep only the 50 best
        next_id = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        if next_id.item() == tok.bos_id:                         # a new page would start
            break
        ids = torch.cat([ids, next_id], dim=1)
    return tok.decode(ids[0, 1:].tolist())


while True:
    prompt = input("\nprompt> ")
    if not prompt:
        break
    print(complete(prompt))
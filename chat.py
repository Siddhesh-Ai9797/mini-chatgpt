"""
Chat with your model in the terminal.
Run:   python chat.py
Other: python chat.py artifacts/checkpoints/pretrain/step_04199.pt
Type /reset to start a new chat. Press Enter on an empty line to quit.
"""
import torch   # must load first on Windows
import sys

from tokenizer.tokenizer import ChatTokenizer
from train.common import load_model

ckpt = sys.argv[1] if len(sys.argv) > 1 else "artifacts/checkpoints/chat/step_01382.pt"
tok = ChatTokenizer()
model, _, state = load_model(ckpt)        # works for 110M and 514M checkpoints
model.eval()
print(f"loaded {ckpt} from step {state['step']}")
autocast = torch.autocast("cuda", dtype=torch.bfloat16)

MAX_NEW = 300
MAX_CONTEXT = 1024


@torch.no_grad()
def reply(messages, temperature=0.7, top_k=50):
    # drop the oldest turns if the chat gets too long
    while True:
        ids = tok.render_for_completion(messages)
        if len(ids) + MAX_NEW <= MAX_CONTEXT or len(messages) <= 1:
            break
        messages = messages[2:]

    ids = torch.tensor([ids[-(MAX_CONTEXT - MAX_NEW):]], device="cuda")
    out = []
    for _ in range(MAX_NEW):
        with autocast:
            logits, _ = model(ids)
        logits = logits[:, -1, :].float() / temperature
        top, _ = torch.topk(logits, top_k)
        logits[logits < top[:, [-1]]] = -float("inf")
        next_id = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        if next_id.item() == tok.assistant_end:
            break
        out.append(next_id.item())
        print(tok.decode([next_id.item()]), end="", flush=True)   # stream word by word
        ids = torch.cat([ids, next_id], dim=1)
    print()
    return tok.decode(out)


messages = []
while True:
    user = input("\nyou> ")
    if not user:
        break
    if user == "/reset":
        messages = []
        print("new chat started")
        continue
    messages.append({"role": "user", "content": user})
    print("bot> ", end="")
    answer = reply(messages)
    messages.append({"role": "assistant", "content": answer})
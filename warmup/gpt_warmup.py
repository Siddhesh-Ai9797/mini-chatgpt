import torch

# 1. Read the whole file as one long string
with open("warmup/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

## print("length:", len(text))
## print(text[:200])

# 2. Find every unique character
chars = sorted(list(set(text)))
vocab_size = len(chars)
# print("vocab size:", vocab_size)
# print("".join(chars))

# 3. Character to number, and number to character
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join(itos[i] for i in l)

# print(encode("hii there"))
# print(decode(encode("hii there")))

# 4. The whole text as one long list of numbers
data = torch.tensor(encode(text), dtype=torch.long)
# print(data.shape)
# print(data[:9])

# 5. First 90 percent for training, last 10 percent for testing
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]
# print(len(train_data), len(val_data))

# 6. One chunk of 9 numbers gives 8 examples
block_size = 8
x = train_data[:block_size]
y = train_data[1:block_size + 1]

for t in range(block_size):
    context = x[:t + 1]
    target = y[t]
    # print(f"when input is {context.tolist()} the target is {target}")
    
# 7. Grab a batch of random chunks
torch.manual_seed(1337)
batch_size = 4

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y

xb, yb = get_batch("train")
# print("inputs:", xb.shape)
# print(xb)
# print("targets:", yb.shape)
# print(yb)


# 8. The bigram model
import torch.nn as nn
from torch.nn import functional as F

class BigramModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # the 65 by 65 table of scores
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # look up the row for every letter in the batch
        logits = self.table(idx)          # shape 4, 8, 65

        if targets is None:
            return logits, None

        B, T, C = logits.shape
        logits = logits.view(B * T, C)    # shape 32, 65
        targets = targets.view(B * T)     # shape 32
        loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]                  # scores for the last letter only
            probs = F.softmax(logits, dim=-1)          # scores into chances
            next_id = torch.multinomial(probs, 1)      # pick one using those chances
            idx = torch.cat((idx, next_id), dim=1)     # add it to the end
        return idx

model = BigramModel(vocab_size)
logits, loss = model(xb, yb)
print(logits.shape)
print(loss)

# 9. Write 100 letters before training, starting from a newline
start = torch.zeros((1, 1), dtype=torch.long)
print(decode(model.generate(start, max_new_tokens=100)[0].tolist()))

# 10. Training loop
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
batch_size = 32

for step in range(10000):
    xb, yb = get_batch("train")       # 1. get data
    logits, loss = model(xb, yb)      # 2. guess and measure the mistake
    optimizer.zero_grad()             # 3. clear old nudges
    loss.backward()                   # 4. work out which way to nudge each weight
    optimizer.step()                  # 5. nudge every weight a tiny bit

    if step % 1000 == 0:
        print(f"step {step}: loss {loss.item():.4f}")

print("final loss:", loss.item())
print(decode(model.generate(start, max_new_tokens=300)[0].tolist()))
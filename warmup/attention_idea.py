import torch
from torch.nn import functional as F

torch.manual_seed(1337)
B, T, C = 4, 8, 2          # 4 rows, 8 positions, 2 numbers per position
x = torch.randn(B, T, C)

# Version 1: plain loops, easy to read but slow
avg1 = torch.zeros((B, T, C))
for b in range(B):
    for t in range(T):
        past = x[b, :t + 1]           # every position up to and including t
        avg1[b, t] = past.mean(0)
# print(x[0])
# print(avg1[0])

# Version 2: the same thing with one matrix multiply
wei = torch.tril(torch.ones(T, T))        # 1s on and below the diagonal, 0s above
wei = wei / wei.sum(1, keepdim=True)      # make each row add up to 1
avg2 = wei @ x
# print(torch.allclose(avg1, avg2))

# Look at a small one to see the pattern
small = torch.tril(torch.ones(4, 4))
# print(small / small.sum(1, keepdim=True))

# Version 3: the same result, using softmax
tril = torch.tril(torch.ones(T, T))
wei = torch.zeros((T, T))
wei = wei.masked_fill(tril == 0, float("-inf"))   # block the future
wei = F.softmax(wei, dim=-1)                      # turn into weights that add to 1
avg3 = wei @ x
# print(torch.allclose(avg1, avg3))

# print((avg1 - avg2).abs().max())
# print((avg1 - avg3).abs().max())
# print(torch.allclose(avg1, avg2, atol=1e-6))
# print(torch.allclose(avg1, avg3, atol=1e-6))

# Lesson 5: one head of self attention
import torch.nn as nn

torch.manual_seed(1337)
B, T, C = 4, 8, 32           # each letter now has 32 numbers describing it
x = torch.randn(B, T, C)
head_size = 16

key = nn.Linear(C, head_size, bias=False)
query = nn.Linear(C, head_size, bias=False)
value = nn.Linear(C, head_size, bias=False)

k = key(x)          # every letter's label,    shape 4, 8, 16
q = query(x)        # every letter's question, shape 4, 8, 16
v = value(x)        # every letter's message,  shape 4, 8, 16

# compare every question with every label
scores = q @ k.transpose(-2, -1) * head_size ** -0.5   # shape 4, 8, 8

tril = torch.tril(torch.ones(T, T))
scores = scores.masked_fill(tril == 0, float("-inf"))  # block the future
wei = F.softmax(scores, dim=-1)                        # weights that add to 1

out = wei @ v        # collect the messages, shape 4, 8, 16
print(wei[0])
print(out.shape)

# Why we scale
k = torch.randn(B, T, head_size)
q = torch.randn(B, T, head_size)
raw = q @ k.transpose(-2, -1)
scaled = raw * head_size ** -0.5
print("raw spread:", raw.var().item())
print("scaled spread:", scaled.var().item())
print(F.softmax(torch.tensor([0.1, -0.2, 0.3, -0.2, 0.5]), dim=-1))
print(F.softmax(torch.tensor([0.1, -0.2, 0.3, -0.2, 0.5]) * 8, dim=-1))
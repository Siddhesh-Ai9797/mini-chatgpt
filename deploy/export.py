"""
Makes a small copy of the model for the cloud: same weights in bfloat16, half the size.
Run: python -m deploy.export
Writes D:\\medhaxis-deploy\\medhaxis.pt, about 1 GB.
"""
import torch
import os

SRC = r"D:\mini-chatgpt-ckpt\medhaxis_rag_v3.pt"
OUT = r"D:\medhaxis-deploy\medhaxis.pt"

state = torch.load(SRC, map_location="cpu", weights_only=False)
small = {"model": {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in state["model"].items()},
         "config": state["config"], "note": "Medhaxis RAG v3, bfloat16 for serving"}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
torch.save(small, OUT)
print(f"saved {OUT} | {os.path.getsize(OUT) / 1e9:.2f} GB")

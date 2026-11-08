# Mini ChatGPT TODO

Work top to bottom. Every file has numbered TODOs inside. Each phase ends with a check
so you know it works before you move on.

## Phase 0. Setup, 1 evening

* [ ] Create a GitHub repo called `mini-chatgpt` and push this folder
* [ ] `pip install torch --index-url https://download.pytorch.org/whl/cu128`
* [ ] `pip install -r requirements.txt` and `pip install triton-windows`
* [ ] Check: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"` prints True and RTX 5060 Ti
* [ ] Optional warmup: watch Karpathy's "Let's build GPT" video and train the tiny Shakespeare model once
  * batch 64, context 256, 6 layers, 6 heads, width 384, dropout 0.2, lr 3e-4, 5000 steps
  * Check: val loss about 1.48

## Phase 1. Tokenizer, 2 to 3 evenings

* [ ] Watch Karpathy's "Let's build the GPT Tokenizer" video
* [ ] Fill `tokenizer/bpe_from_scratch.py`, test with vocab 512 on any text file
* [ ] Check: decode of encode gives back the exact same text
* [ ] Fill `tokenizer/train_tokenizer.py` and run it
* [ ] Check: about 4.3 to 4.8 characters per token, close to or better than GPT 2
* [ ] Fill `tokenizer/tokenizer.py`
* [ ] Check: render one conversation, print tokens with their mask, only assistant words have mask 1

## Phase 2. Model, 2 to 3 evenings

* [ ] Fill `model/gpt.py` TODO 1 to 14
* [ ] Check: `python -m model.gpt` prints about 110M params and loss about 10.40
* [ ] Check: overfit one batch of 16 sequences for 200 steps, loss should drop below 0.5
* [ ] Fill `model/engine.py`
* [ ] Check: with temperature 0, output with cache matches output without cache

## Phase 3. Pretraining data, 1 evening plus waiting

* [ ] Fill `data/prepare_pretrain.py` and run it
* [ ] Check: 31 shard files, each about 200 MB, total about 6.2 GB
* [ ] Fill `PretrainLoader` in `data/dataloader.py`
* [ ] Check: decode the first row of one batch and read it, it should be real text

## Phase 4. Pretraining, 2 evenings plus 1 to 2 days of GPU time

* [ ] Fill `train/common.py`
* [ ] Fill `train/pretrain.py`
* [ ] Fill `hellaswag` in `eval/benchmarks.py`
* [ ] Test run with max_steps 50, check MLflow shows loss, lr and tokens per second
* [ ] Check: no out of memory error. If there is one, set micro_batch to 8
* [ ] Full run. Start it before bed
* [ ] While it trains, start Part 2 RAG
* [ ] Check at the end: HellaSwag about 28 to 30 percent, samples read like real English

## Phase 5. Chat training, 1 to 2 evenings

* [ ] Fill `data/chat_datasets.py` loaders for SmolTalk, MMLU and GSM8K
* [ ] Fill `ChatPackedLoader`
* [ ] Fill and run `train/chat_train.py`
* [ ] Check: ask "What is the capital of France?" and the reply stops at the end token

## Phase 6. Instruction tuning, 1 evening

* [ ] Fill ARC loader and `SFTLoader`
* [ ] Fill `multiple_choice` and `gsm8k` in `eval/benchmarks.py`
* [ ] Fill and run `train/sft.py`
* [ ] Check: ARC Easy above the chat checkpoint score

## Phase 7. Preference tuning, 1 to 2 evenings

* [ ] Fill `load_preference_pairs`
* [ ] Fill and run `train/dpo.py`
* [ ] Check: loss starts near 0.693 and drops, reward accuracy goes above 0.6

## Phase 8. Evaluate and serve, 2 evenings

* [ ] Fill and run `eval/evaluate.py --full` on all four checkpoints
* [ ] Fill the results table in README.md
* [ ] Fill `serve/app.py` and the script in `serve/static/index.html`
* [ ] Check: open localhost 8000 and chat, words appear one by one
* [ ] `docker build -t mini-chatgpt .` and run it
* [ ] Deploy on minikube with `k8s/deployment.yaml`
* [ ] Fill `dags/mini_chatgpt_pipeline.py`

## Phase 9. Show it off

* [ ] Record a 1 minute demo video of the chat app
* [ ] Add MLflow loss charts and the results table to README.md
* [ ] Write 3 resume lines with your real numbers

## Optional extras

* [ ] Stage 6 tool use: teach it to call a Python calculator for GSM8K
* [ ] Write one Triton kernel, for example fused RMSNorm, and compare speed with PyTorch
* [ ] Rent 8 H100s for about 4 hours and train a bigger version

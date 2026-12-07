# Medhaxis: a small language model built from scratch, with RAG

I built a 514M parameter chat model with no pretrained weights. The tokenizer, the transformer, every training stage and the Wikipedia search on top are my own code, written in PyTorch.

**Live demo:** https://sidpatil1-sp--medhaxis-web.us-east.modal.run/

The demo runs on a Modal GPU that turns off when nobody is using it, so the first message after a quiet spell takes about a minute to wake up.

## Results

| | Value |
|---|---|
| Parameters | 514M, 24 layers, width 1,280, 10 heads |
| Pretraining | 20B tokens on 8 NVIDIA H100 GPUs in 6.6 hours |
| Factual accuracy, 85 questions | **62% without search, 81% with RAG** |
| Refuses questions it cannot know | **11 of 12**, up from 0 of 12 |
| Basic QA, 20 questions | **80%**, up from 55% for my 110M model |
| HellaSwag | **39.8**, up from 27.4 for my 110M model |
| Total cloud cost for training | about $280 |

## How it was built

```mermaid
flowchart LR
    T[BPE tokenizer<br/>32,768 tokens] --> P[Pretraining<br/>20B tokens, 8 H100]
    P --> C[Chat training<br/>SmolTalk, MMLU, GSM8K]
    C --> S[Instruction tuning<br/>short answers]
    S --> I[Identity LoRA<br/>knows it is Medhaxis]
    I --> R[RAG LoRA<br/>reads passages, refuses what it cannot know]
    R --> W[FastAPI chat app<br/>on Modal]
```

| Stage | Code | Data |
|---|---|---|
| Tokenizer, BPE with 32,768 tokens | `tokenizer/train_tokenizer.py` | FineWeb Edu, 2B characters |
| Pretraining on one GPU, 110M | `train/pretrain.py` | FineWeb Edu |
| Pretraining on 8 GPUs with DDP, 514M | `train/pretrain_ddp.py` | FineWeb Edu 88.5%, FineMath 10%, Wikipedia 1.5% |
| Chat training | `train/chat_train.py` | SmolTalk, MMLU auxiliary, GSM8K |
| Instruction tuning | `train/sft.py` | Alpaca, SciQ, ARC, GSM8K, SmolTalk |
| Identity fine tune with LoRA | `train/identity_tune.py`, `train/lora.py` | `data/identity.py` |
| RAG fine tune with LoRA | `train/rag_tune.py` | MS MARCO, HotpotQA, SQuAD 2.0, neural-bridge, `data/honesty.py` |
| Evals | `eval/evaluate.py`, `eval/basic_qa.py`, `eval/fact_probe.py` | HellaSwag, ARC, SciQ, 20 basic questions |

The model uses RMSNorm, rotary positions, tied embeddings and PyTorch fast attention. Every setting lives in `config.py`.

## The two models

| | 110M | 514M |
|---|---|---|
| Layers, width, heads | 12, 768, 12 | 24, 1,280, 10 |
| Context length | 1,024 | 2,048 |
| Pretraining tokens | 2.2B, then 1B more with Wikipedia | 20B |
| Hardware | 1 RTX 5060 Ti, 8 GB | 8 H100 for pretraining, 1 H100 for chat stages, on RunPod |
| Pretraining val loss | 3.28 | 2.66 |

### Benchmarks

Full test sets. Cloze scoring compares how natural each answer sounds. Letter scoring asks the chat model to pick A, B, C or D.

| Model | HellaSwag | ARC Easy cloze | ARC Challenge cloze | ARC Easy letter | ARC Challenge letter | SciQ letter | SciQ written | Basic QA, 20 |
|---|---|---|---|---|---|---|---|---|
| random | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 | 0 | 0 |
| 110M pretrain | 27.4 | 42.2 | 23.7 | | | | | |
| 110M sft | 28.2 | 43.6 | 26.6 | 25.5 | | | 7.2 | 55 |
| **514M pretrain** | **39.8** | **54.3** | **29.6** | | | | | |
| **514M sft** | **37.9** | **57.2** | **31.5** | **43.6** | **28.1** | **46.8** | **20.7** | **80** |

### The 514M training run

| | Value |
|---|---|
| Pretraining | 38,147 steps of 524,288 tokens, 6.6 hours at about 840K tokens per second |
| Chat stages | 1,383 and 251 steps on 1 H100, about 50 minutes |
| Fact probe, 20 sentences | 70 to 80%, versus 35% for the 110M model |
| Cost | about $2 tokenizing, $270 pretraining, $5 for chat stages |

What the scale up showed:

1. Bigger was better on every test. HellaSwag rose from 27 to 40, and basic QA from 55 to 80%.
2. Answering by letter appeared at 514M. The 110M model guessed at 25%, while the 514M model scores 43.6 on ARC Easy and 46.8 on SciQ.
3. Chat training cost a little raw prediction skill, since HellaSwag fell from 39.8 to 37.9, but every question answering score went up.
4. The model was fluent but unreliable on facts. That is what the RAG step fixes.

## RAG with Wikipedia search

Medhaxis searches 462,706 Simple English Wikipedia passages before it answers.

```mermaid
flowchart LR
    Q[Question] --> E[bge-small-en-v1.5<br/>finds top 5 passages]
    E --> RR[bge-reranker-base<br/>scores the fit]
    RR -->|best score 0.8 or more| A[Medhaxis reads the best passage]
    RR -->|off topic| M[Medhaxis answers from memory]
    A -->|passage lacks the answer| M
    A --> Out[Answer with its source]
    M --> Out
```

1. **Index.** `rag/build_index.py` splits every article into passages of 100 to 180 words and turns each one into a vector of 384 numbers.
2. **Search.** The question becomes a vector, and the 5 closest passages come back from a GPU search over all 462K vectors.
3. **Check the match.** A reranker scores each passage against the question. Below 0.8, the passages are skipped as off topic.
4. **Read one passage.** Medhaxis answers from the single best passage. One passage beat two or three, because a small model gets confused by look-alike passages.
5. **Fall back.** If Medhaxis says the passage does not hold the answer, it answers from memory.
6. **Stay honest.** Medhaxis is trained to say it cannot know live, personal or future things, like the weather or who will win a match.

### RAG training data

LoRA on the identity model, about 25 minutes on an RTX 5060 Ti.

| Data | Examples | Why |
|---|---|---|
| MS MARCO | 11,000 | Real search questions with look-alike passages; a third have no answer |
| HotpotQA | 5,800 | Wikipedia questions with distractor passages |
| SQuAD 2.0 | 4,000 | Wrong passages from the same article, so they share the topic |
| neural-bridge | 2,000 | Full sentence answers |
| Honesty | 1,800 | Questions it must refuse, plus look-alikes it should answer |

### RAG results

Tested on 85 fact questions. 60 of them were written after every setting was chosen, and none of the test topics appear in the honesty data.

| Model | Fresh 60 | Original 25 | Total | Refuses what it cannot know |
|---|---|---|---|---|
| Medhaxis, no search | 34 | 19 | 53 of 85, 62% | 0 of 12 |
| Medhaxis RAG v3 | 49 | 20 | 69 of 85, 81% | 11 of 12 |

What the RAG work showed:

1. **Search was not the weak point.** The answer was in the top 3 passages for 23 of 23 questions. Every miss came from the model reading the wrong passage.
2. **A reranker score cannot decide what is answerable.** "What time is it in Chicago" scored 1.00, because Wikipedia has a good Chicago article. Only training the model to refuse fixed that.
3. **Tuning on the test set inflates scores.** 23 of 25 on the tuning questions became 49 of 60 on fresh ones, which is why the fresh 60 exist.
4. **The remaining misses are reading limits of a 514M model.** A bigger reader model is the next step.

## The chat app

`serve/app.py` is a FastAPI server that streams replies word by word. It shows the Wikipedia source for each answer and live stats. `deploy/modal_app.py` runs it on Modal:

* The GPU is the first free one of L4, A10 or L40S.
* It turns off after 5 idle minutes, so the bill stays small.
* At most one GPU runs at a time.
* The search and reranker models are baked into the image, so a cold start skips the download.
* `deploy/export.py` saves the weights in bfloat16, which halves the file to about 1 GB.

## Project layout

```
tokenizer/   BPE tokenizer training and the chat template
model/       Transformer and text generation
data/        Data prep for pretraining, chat, identity, RAG and honesty
train/       Pretraining, DDP pretraining, chat, SFT, LoRA, identity and RAG fine tunes
eval/        Benchmarks, basic QA and fact probe
eval_results/ Saved benchmark scores
rag/         Index building, retriever, reranker pipeline, prompt and RAG tests
serve/       FastAPI chat app and web page
deploy/      Model export and the Modal app
dags/        Airflow pipeline
k8s/         Kubernetes deployment
config.py    Every model and training setting
chat.py      Chat in the terminal
```

## Running it

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Chat in the terminal with search:

```
python -m rag.chat
```

Run the web app, with `MEDHAXIS_CKPT` pointing at a checkpoint:

```
python -m serve.app
```

Pretrain on 8 GPUs:

```
torchrun --standalone --nproc_per_node=8 -m train.pretrain_ddp --data=... --math=... --wiki=... --out=...
```

Deploy to Modal:

```
modal deploy deploy/modal_app.py
```

Newer MLflow needs `MLFLOW_ALLOW_FILE_STORE=true` for file based logging.

## Credits

Guided by Andrej Karpathy's nanoGPT and nanochat, and by Hugging Face's SmolLM work.

## Author

Siddhesh Patil, MS in Artificial Intelligence, DePaul University

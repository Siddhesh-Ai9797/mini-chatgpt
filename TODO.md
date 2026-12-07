# Mini ChatGPT TODO

## Done, 110M model on the RTX 5060 Ti

* [x] Tokenizer, 32,768 tokens, 4.61 characters per token
* [x] Pretraining on 2.2B tokens, test loss 3.28
* [x] More pretraining with Simple Wikipedia
* [x] Stage 2 chat training
* [x] Stage 3 instruction tuning, basic QA 35 to 55 percent
* [x] Eval suite: HellaSwag, ARC, SciQ, basic QA
* [x] 500M settings, resumable data prep, multi GPU training script

## Done, 514M model on RunPod

* [x] Tokenized 18B FineWeb Edu and 2.1B FineMath tokens on a CPU machine, about $2
* [x] Pretrained on 8x H100: 20B tokens, 6.6 hours, val loss 2.66, about $270
* [x] Stage 2 and Stage 3 on 1x H100, about $5
* [x] Full eval at home: HellaSwag 39.8, ARC Easy 57.2, basic QA 80 percent
* [x] README updated with the 110M versus 514M table

## Next

* [x] Identity fine tune: Medhaxis knows its name and maker
* [ ] Fix MLflow in code: set MLFLOW_ALLOW_FILE_STORE inside `train/common.py`
* [ ] Point `eval/evaluate.py --all` at the checkpoints now on the D drive
* [ ] Delete the RunPod volume once nothing more needs training, about 47 cents a day
* [x] Part 2: RAG, 81% with search against 62% without, see README
* [ ] RAG later: a bigger reader model, a calculator tool, USDA nutrition data
* [ ] Cyberpunk Terminal chat web app with streaming
* [ ] Part 3: MCP server
* [ ] Part 4: agent
* [ ] Part 5: evals

## Later: things we have not done yet

### Data curation
* [ ] Check for test leaks: search the training data for HellaSwag, ARC and SciQ test questions

### Model architecture
* [ ] Write the KV cache in `model/engine.py`, so chatting is fast
* [ ] Try SwiGLU in the MLP instead of GELU
* [ ] Try grouped query attention
* [ ] Long context phase: train at 8,192 tokens on long documents, raise `rope_theta`

### Training at scale
* [ ] Automatic restart after a crash
* [ ] Learn FSDP or ZeRO, which split a big model across GPUs
* [ ] Activation checkpointing, to save memory
* [ ] FP8 training on newer GPUs
* [ ] Training across several machines

### Post training
* [ ] Stage 4 preference tuning with DPO
* [ ] Calculator tool for math
* [ ] Less GSM8K in Stage 3, so the math format stops leaking into normal answers
* [ ] More multi turn chat data, so the model remembers earlier messages

### Evaluation
* [ ] Add MMLU, GSM8K, PIQA, Winogrande, OpenBookQA and CommonsenseQA
* [ ] Error bars on every score
* [ ] LLM judge, part of the Part 5 evals project
* [ ] Adapter for lm evaluation harness, to confirm my scores
* [ ] Adapter to score public models like SmolLM2 with my own eval code

### App
* [ ] Streaming chat web app in `serve/app.py`

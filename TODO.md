# Mini ChatGPT TODO

## Done, 110M model on the RTX 5060 Ti

* [x] Tokenizer, 32,768 tokens, 4.61 characters per token
* [x] Pretraining on 2.2B tokens, test loss 3.28
* [x] More pretraining with Simple Wikipedia
* [x] Stage 2 chat training
* [x] Stage 3 instruction tuning, basic QA 35 to 55 percent
* [x] Eval suite: HellaSwag, ARC, SciQ, basic QA
* [x] 500M settings, resumable data prep, multi GPU training script

## Next, 514M model on Lambda

* [ ] Push code to GitHub
* [ ] Create a Lambda filesystem in a region with 8x H100 available
* [ ] Launch a cheap machine with the filesystem attached
* [ ] Copy `tokenizer.json`, the Wikipedia shard and the Stage 2 and 3 data
* [ ] Tokenize 18B FineWeb Edu tokens: `python -m data.prepare_pretrain --big --out=/path/pretrain500`
* [ ] Tokenize 2.1B FineMath tokens: `python -m data.prepare_pretrain --math --out=/path/math500`
* [ ] Shut the cheap machine down
* [ ] Launch 8x H100 with the filesystem, run the DDP test with `--test`
* [ ] Full pretraining run at 2,048 context, about 11 to 13 hours
* [ ] Shut down, launch 1x H100, run Stage 2 and Stage 3 with `--out` and `--micro`
* [ ] Download the final checkpoints and shut everything down
* [ ] Run `eval/evaluate.py` at home and compare 110M with 514M

## Later

* [ ] Stage 4 preference tuning with DPO
* [ ] Calculator tool for math
* [ ] Adapter to score public models like SmolLM2 with the same eval code
* [ ] Streaming chat web app in `serve/app.py`

"""
Stage 5: the chat app. FastAPI server that streams replies word by word.
Run: uvicorn serve.app:app --host 0.0.0.0 --port 8000
Open http://localhost:8000
"""
from config import ServeConfig

# TODO 1: app = FastAPI(); load model from ServeConfig.checkpoint once at startup, eval mode

# TODO 2: GET /health returns {"status": "ok", "params": ..., "checkpoint": ...}

# TODO 3: POST /chat
#   body: {"messages": [...], "temperature": 0.8, "top_k": 50}
#   ids = tokenizer.render_for_completion(messages), keep the last max_history_tokens
#   return StreamingResponse that yields decoded text from model.engine.generate
#   stop at <|assistant_end|>

# TODO 4: GET / returns serve/static/index.html

# TODO 5: log every request and reply to a JSONL file. Part 5 evals will read these logs.

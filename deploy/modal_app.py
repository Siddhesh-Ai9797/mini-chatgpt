"""
Runs the Medhaxis web app on Modal with a GPU that turns off when nobody is using it.
One time setup:
    pip install modal
    modal setup
    python -m deploy.export
    modal volume create medhaxis
    modal volume put medhaxis D:\\medhaxis-deploy\\medhaxis.pt /medhaxis.pt
    modal volume put medhaxis D:\\medhaxis-rag\\wiki_simple /wiki_simple
Deploy, and again after any code change:
    modal deploy deploy/modal_app.py
"""
import os
import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = "/root/app"
IGNORE = ["**/__pycache__/**", "**/*.pyc"]


def download_models():
    """Bake the search and reranker models into the image, so a cold start skips the download."""
    from sentence_transformers import SentenceTransformer, CrossEncoder
    SentenceTransformer("BAAI/bge-small-en-v1.5")
    CrossEncoder("BAAI/bge-reranker-base")


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "sentence-transformers==3.4.1", "fastapi==0.115.6",
                 "tokenizers", "numpy")
    .run_function(download_models)
    .env({"MEDHAXIS_CKPT": "/data/medhaxis.pt", "MEDHAXIS_RAG": "/data/wiki_simple",
          "MEDHAXIS_LOG": "/tmp/chat_logs.jsonl", "USE_TF": "0", "TRANSFORMERS_NO_TF": "1"})
    .add_local_file(os.path.join(ROOT, "config.py"), f"{APP_DIR}/config.py")
    .add_local_dir(os.path.join(ROOT, "model"), f"{APP_DIR}/model", ignore=IGNORE)
    .add_local_dir(os.path.join(ROOT, "tokenizer"), f"{APP_DIR}/tokenizer", ignore=IGNORE)
    .add_local_dir(os.path.join(ROOT, "rag"), f"{APP_DIR}/rag", ignore=IGNORE)
    .add_local_dir(os.path.join(ROOT, "serve"), f"{APP_DIR}/serve", ignore=IGNORE)
    .add_local_dir(os.path.join(ROOT, "train"), f"{APP_DIR}/train", ignore=IGNORE)
    .add_local_dir(os.path.join(ROOT, "artifacts", "tokenizer"), f"{APP_DIR}/artifacts/tokenizer", ignore=IGNORE)
)

app = modal.App("medhaxis", image=image)
volume = modal.Volume.from_name("medhaxis")


@app.function(
    gpu=["L4", "A10", "L40S"],  # first free one wins; all support bfloat16, unlike the older T4
    volumes={"/data": volume},
    max_containers=1,         # never more than one GPU, so the bill stays small
    scaledown_window=300,     # turn the GPU off after 5 idle minutes
    timeout=600,
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def web():
    import sys
    os.chdir(APP_DIR)
    sys.path.insert(0, APP_DIR)
    from serve.app import app as fastapi_app
    return fastapi_app

import os

# The index lives on D, so the C drive stays free. Change it with the MEDHAXIS_RAG setting.
INDEX_DIR = os.environ.get("MEDHAXIS_RAG", r"D:\medhaxis-rag\wiki_simple")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

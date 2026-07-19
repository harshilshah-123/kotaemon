"""
config.py - Central config for the minimal RAG.
All local, no cloud APIs.

How to run Ollama (one time setup):
  1. Install Ollama from https://ollama.com
  2. Pull models:
     ollama pull phi4-mini          # or llama3.1:8b - small QA model, ~ (2-4GB)
     ollama pull nomic-embed-text   # small embedding model (274M), best for RAG
  3. Ollama should be running at http://localhost:11434 (default)

You can swap models here to experiment.
"""
# ---- LLM (chat/completion) ----
OLLAMA_URL = "http://localhost:11434"  # base URL
LLM_MODEL = "phi4-mini"  # alternatives: "llama3.1:8b", "qwen2.5:3b", "gemma2:2b"
LLM_TEMPERATURE = 0.2
LLM_NUM_CTX = 4096  # context window size to send to Ollama

# ---- Embeddings ----
# Ollama embedding model - this is totally local, no cloud
EMBEDDING_MODEL = "nomic-embed-text"  # alternatives: "all-minilm", "mxbai-embed-large"
# If you want to use FastEmbed instead (pure python, no Ollama needed for embeddings),
# set USE_OLLAMA_EMBEDDING = False
USE_OLLAMA_EMBEDDING = True

# ---- Chunking ----
CHUNK_SIZE = 800        # characters per chunk (not tokens, for simplicity)
CHUNK_OVERLAP = 150     # overlap to preserve context across chunks

# ---- Retrieval ----
TOP_K = 4               # how many chunks to retrieve for Q&A
SCORE_THRESHOLD = 0.0   # minimum cosine similarity (0 = keep all)

# ---- Storage ----
STORAGE_DIR = "./storage"  # where vector store and docstore are saved

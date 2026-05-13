"""
config.py  -  All settings in one place. Edit this file only.
"""
import os

SOURCE_DB       = os.getenv("SOURCE_DB",       "transcriptions.db")
CHUNKS_DB       = os.getenv("CHUNKS_DB",       "super_chunks.db")
FAISS_INDEX     = os.getenv("FAISS_INDEX",     "rag_index.faiss")
FAISS_META      = os.getenv("FAISS_META",      "rag_index_meta.json")

# Embedding model (used for ENGLISH text after translation)
# Any good English sentence embedding model works here.
# intfloat/multilingual-e5-large  (~560 MB)  excellent, use this
# intfloat/multilingual-e5-base   (~270 MB)  smaller, slightly less accurate
# BAAI/bge-large-en-v1.5          (~335 MB)  great English-only option
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-large")

# Chunking
WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", "2"))
STEP_SIZE   = int(os.getenv("STEP_SIZE",   "1"))

# Retrieval
TOP_K           = int(os.getenv("TOP_K", "15"))
# Now that query and passages are both English, scores are higher.
# 0.80 is a safe threshold for English-English matching.
SCORE_THRESHOLD  = float(os.getenv("SCORE_THRESHOLD", "0.75"))
# FAISS fetches this many candidates before threshold filtering.
# Must be >= TOP_K; larger values surface results ranked beyond TOP_K in raw similarity.
FAISS_CANDIDATES = int(os.getenv("FAISS_CANDIDATES", "50"))
QUERY_REWRITE    = os.getenv("QUERY_REWRITE", "True").lower() in ("1", "true", "yes")

# FAISS GPU
USE_GPU_FAISS = os.getenv("USE_GPU_FAISS", "True").lower() in ("1", "true", "yes")
FAISS_GPU_ID  = int(os.getenv("FAISS_GPU_ID", "0"))

# IndicTrans2 translation model
# dist-200M is fast (~800 MB) — good default for RTX 3060
# indic-en-1B is higher quality (~2 GB in fp16)
INDICTRANS_MODEL = os.getenv(
    "INDICTRANS_MODEL",
    "ai4bharat/indictrans2-indic-en-dist-200M"
)

# Ollama (used for SUMMARY only - translation no longer needs Ollama)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
LLM_MODEL  = os.getenv("LLM_MODEL",  "qwen3.5:4b")

# Flask
PORT = int(os.getenv("PORT", "5001"))
"""
config.py  -  All settings in one place. Edit this file only.

Pipeline: Hindi ASR transcripts -> IndicTrans2 (Hindi->English) -> BGE-m3 dense
+ BM25 lexical (hybrid, RRF-fused) -> bge-reranker-v2-m3 cross-encoder ->
sentence/span extraction. English in, English out. Pure extractive (no LLM).
"""
import os
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_DIR = DATA_DIR / "db"


def _load_dotenv(path: Optional[Path] = None) -> None:
    """Minimal .env loader (no extra dependency). Existing env wins."""
    if path is None:
        path = PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val


_load_dotenv()
# huggingface_hub / transformers read HF_TOKEN (or HUGGING_FACE_HUB_TOKEN).
if os.environ.get("HF_TOKEN") and "HUGGING_FACE_HUB_TOKEN" not in os.environ:
    os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

# --------------------------------------------------------------------------- #
# Data + artifact paths
# --------------------------------------------------------------------------- #
SOURCE_DB = os.getenv("SOURCE_DB", str(DB_DIR / "transcriptions.db"))
CHUNKS_DB = os.getenv("CHUNKS_DB", str(DB_DIR / "chunks.db"))

VECTOR_STORE_DIR = os.getenv(
    "VECTOR_STORE_DIR",
    os.getenv("ARTIFACT_DIR", str(PROJECT_ROOT / "vector_store")),
)
FAISS_INDEX = os.path.join(VECTOR_STORE_DIR, "dense.faiss")
META_STORE = os.path.join(VECTOR_STORE_DIR, "meta.jsonl")
BM25_STORE = os.path.join(VECTOR_STORE_DIR, "bm25.pkl")
SYMSPELL_DICT = os.path.join(VECTOR_STORE_DIR, "symspell_dict.txt")
SENTENCE_STORE = os.path.join(VECTOR_STORE_DIR, "sentences.jsonl")
MANIFEST = os.path.join(VECTOR_STORE_DIR, "manifest.json")

# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
# Hindi -> English at build time.
#   ai4bharat/indictrans2-indic-en-1B           ~2 GB fp16, best quality (GPU)
#   ai4bharat/indictrans2-indic-en-dist-200M    ~800 MB, fast CPU fallback
INDICTRANS_MODEL = os.getenv("INDICTRANS_MODEL", "ai4bharat/indictrans2-indic-en-1B")

# Dense embeddings over the English text. BGE-m3: CLS pool, no prefix, 1024-d.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

# Cross-encoder reranker. Pairs with BGE-m3, multilingual, typo-robust.
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

# --------------------------------------------------------------------------- #
# Chunking (retrieval units built from ~30s ASR segments)
# --------------------------------------------------------------------------- #
WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", "3"))   # segments per retrieval unit
STEP_SIZE = int(os.getenv("STEP_SIZE", "2"))     # stride (overlap = window-step)
MIN_UNIT_CHARS = int(os.getenv("MIN_UNIT_CHARS", "60"))

# --------------------------------------------------------------------------- #
# Retrieval knobs
# --------------------------------------------------------------------------- #
DENSE_TOPK = int(os.getenv("DENSE_TOPK", "40"))    # dense candidates
BM25_TOPK = int(os.getenv("BM25_TOPK", "40"))     # lexical candidates
RRF_K = int(os.getenv("RRF_K", "60"))         # reciprocal-rank-fusion constant
RERANK_KEEP = int(os.getenv("RERANK_KEEP", "8"))   # units kept after cross-encoder
EXTRACT_MAX_SENTENCES = int(os.getenv("EXTRACT_MAX_SENTENCES", "3"))
# Cross-encoder score floor (sigmoid prob). Spans below this are dropped so an
# off-topic query returns "no confident answer" instead of noise.
RERANK_SCORE_FLOOR = float(os.getenv("RERANK_SCORE_FLOOR", "0.30"))
SPELL_MAX_EDIT = int(os.getenv("SPELL_MAX_EDIT", "2"))

# --------------------------------------------------------------------------- #
# Isolated translation environment
# --------------------------------------------------------------------------- #
# IndicTrans2's remote model code predates transformers>=5 (removed
# transformers.onnx, new Cache API). Rather than downgrade the main env (which
# would break sentence-transformers / the reranker), the one-time translation
# step runs in its own venv with a pinned old transformers stack. The venv is
# created with --system-site-packages so heavy torch/numpy are reused.
TRANSLATE_VENV_DIR = os.getenv("TRANSLATE_VENV_DIR", str(PROJECT_ROOT / ".venv_translate"))
TRANSLATE_PYTHON = os.path.join(TRANSLATE_VENV_DIR, "bin", "python")
# Coherent stack known to run IndicTrans2 remote code.
TRANSLATE_PINS = os.getenv(
    "TRANSLATE_PINS",
    "transformers==4.45.2 tokenizers==0.20.3 huggingface_hub==0.25.2",
).split()
# Small batch keeps IndicTrans2-1B (beam=5) within VRAM even when another
# process is sharing the GPU. Raise if the GPU is dedicated.
TRANSLATE_BATCH = int(os.getenv("TRANSLATE_BATCH", "4"))

# --------------------------------------------------------------------------- #
# Hardware
# --------------------------------------------------------------------------- #
USE_GPU_FAISS = os.getenv("USE_GPU_FAISS", "False").lower() in ("1", "true", "yes")
FAISS_GPU_ID = int(os.getenv("FAISS_GPU_ID", "0"))


def device() -> str:
    """Resolve compute device once. GPU if available, else CPU."""
    force = os.getenv("DEVICE", "").strip().lower()
    if force in ("cpu", "cuda"):
        return force
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# --------------------------------------------------------------------------- #
# Flask API
# --------------------------------------------------------------------------- #
PORT = int(os.getenv("PORT", "5001"))

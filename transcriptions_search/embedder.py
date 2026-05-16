"""
embedder.py  -  Dense embeddings for English text (sentences at index time).

Build: each row in chunks.db `sentences.text` is embedded (BGE-m3, 1024-d).
Query: the user question is embedded with the same model.

BAAI/bge-m3   : CLS-token pool, no prefix
intfloat/e5-* : average pool, "query:"/"passage:" prefix
"""

import logging

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoModel, AutoTokenizer

from . import config

log = logging.getLogger("embedder")

_tokenizer = None
_model     = None
_device    = None


def _load_model():
    global _tokenizer, _model, _device
    if _model is not None:
        return
    _device = config.device()
    log.info(f"Loading embedding model: {config.EMBEDDING_MODEL}  (device={_device})")
    _tokenizer = AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL)
    _model     = AutoModel.from_pretrained(config.EMBEDDING_MODEL).to(_device)
    _model.eval()


def _average_pool(last_hidden: Tensor, attention_mask: Tensor) -> Tensor:
    h = last_hidden.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return h.sum(dim=1) / attention_mask.sum(dim=1)[..., None]


def _cls_pool(last_hidden: Tensor) -> Tensor:
    return last_hidden[:, 0]


def _model_family() -> str:
    name = config.EMBEDDING_MODEL.lower()
    if "e5" in name:
        return "e5"
    if "bge-m3" in name or "bge_m3" in name:
        return "bge-m3"
    return "other"


def embed(texts: list[str], prefix: str = "passage", batch_size: int = 32) -> np.ndarray:
    """Return an (N, D) L2-normalised float32 array."""
    _load_model()
    family = _model_family()
    if _device == "cpu":
        batch_size = min(batch_size, 16)

    prefixed = [f"{prefix}: {t}" for t in texts] if family == "e5" else texts

    chunks = []
    for i in range(0, len(texts), batch_size):
        batch = prefixed[i : i + batch_size]
        enc = _tokenizer(
            batch, max_length=512, padding=True, truncation=True, return_tensors="pt"
        ).to(_device)
        with torch.no_grad():
            out = _model(**enc)
        if family == "bge-m3":
            emb = _cls_pool(out.last_hidden_state)
        else:
            emb = _average_pool(out.last_hidden_state, enc["attention_mask"])
        emb = F.normalize(emb, p=2, dim=1)
        chunks.append(emb.cpu().float().numpy())

    return np.vstack(chunks).astype("float32")


def embed_passages(texts: list[str]) -> np.ndarray:
    return embed(texts, prefix="passage")


def embed_query(query: str) -> np.ndarray:
    """Embed one query. Returns shape (1, D)."""
    return embed([query], prefix="query")

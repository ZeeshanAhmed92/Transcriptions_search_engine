"""
embedder.py  -  Correct e5-large embedding using the exact HuggingFace implementation.

Uses the average_pool + F.normalize pattern from the official e5-large docs:
https://huggingface.co/intfloat/multilingual-e5-large

Both pipeline.py and retriever.py import from here so the implementation
is consistent between index-build time and query time.
"""

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoTokenizer, AutoModel
import numpy as np
import logging
import config

log = logging.getLogger("embedder")

_tokenizer = None
_model     = None


def _load_model():
    global _tokenizer, _model
    if _model is not None:
        return

    log.info(f"Loading embedding model: {config.EMBEDDING_MODEL}")
    _tokenizer = AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL)
    _model     = AutoModel.from_pretrained(config.EMBEDDING_MODEL)

    if torch.cuda.is_available():
        _model = _model.cuda()
        log.info(f"Embedding model on GPU: {torch.cuda.get_device_name(0)}")
    else:
        log.info("Embedding model on CPU")
    _model.eval()


def _average_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    """
    Exact implementation from HuggingFace multilingual-e5-large docs.
    Masks padding tokens and averages over sequence length.
    """
    last_hidden = last_hidden_states.masked_fill(
        ~attention_mask[..., None].bool(), 0.0
    )
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]


def embed(texts: list[str], prefix: str = "passage", batch_size: int = 32) -> np.ndarray:
    """
    Embed a list of texts using multilingual-e5-large.

    Args:
        texts:      list of strings to embed
        prefix:     "passage" for documents, "query" for search queries
        batch_size: how many texts to process at once (reduce if OOM)

    Returns:
        numpy array of shape (N, 1024), L2-normalised, dtype float32
    """
    _load_model()
    use_prefix = "e5" in config.EMBEDDING_MODEL.lower()

    if use_prefix:
        prefixed = [f"{prefix}: {t}" for t in texts]
    else:
        prefixed = texts

    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = prefixed[i : i + batch_size]

        batch_dict = _tokenizer(
            batch,
            max_length=512,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        if torch.cuda.is_available():
            batch_dict = {k: v.cuda() for k, v in batch_dict.items()}

        with torch.no_grad():
            outputs = _model(**batch_dict)

        embeddings = _average_pool(
            outputs.last_hidden_state, batch_dict["attention_mask"]
        )
        embeddings = F.normalize(embeddings, p=2, dim=1)
        all_embeddings.append(embeddings.cpu().float().numpy())

    return np.vstack(all_embeddings).astype("float32")


def embed_passages(texts: list[str]) -> np.ndarray:
    """Embed document passages (index-build time)."""
    return embed(texts, prefix="passage")


def embed_query(query: str) -> np.ndarray:
    """Embed a single search query (search time). Returns shape (1, D)."""
    return embed([query], prefix="query")
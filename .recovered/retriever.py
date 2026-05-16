"""
retriever.py  -  Search + summarize.

Loads the FAISS index built from English-translated passages.
Embeds English queries using the same embedder module as pipeline.py.
"""

import json
import logging
import re
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import config
from embedder import embed_query as _embed_query_fn

log = logging.getLogger("retriever")

# ---------------------------------------------------------------------------
# FAISS state
# ---------------------------------------------------------------------------

_index   = None
_gpu_res = None
_meta: List[dict] = []


def _load_index() -> None:
    global _index, _gpu_res, _meta
    if _index is not None:
        return

    import os, faiss
    if not (os.path.exists(config.FAISS_INDEX) and os.path.exists(config.FAISS_META)):
        raise RuntimeError("Vector store not found. Run:  python pipeline.py")

    cpu_index = faiss.read_index(config.FAISS_INDEX)

    if config.USE_GPU_FAISS:
        try:
            _gpu_res = faiss.StandardGpuResources()
            _index   = faiss.index_cpu_to_gpu(_gpu_res, config.FAISS_GPU_ID, cpu_index)
            log.info(f"FAISS on GPU:{config.FAISS_GPU_ID}  ({_index.ntotal} vectors)")
        except Exception as exc:
            log.warning(f"GPU FAISS failed ({exc}), using CPU")
            _index = cpu_index
    else:
        _index = cpu_index
        log.info(f"FAISS on CPU  ({_index.ntotal} vectors)")

    with open(config.FAISS_META, encoding="utf-8") as f:
        _meta = json.load(f)


def reload() -> None:
    global _index, _gpu_res, _meta
    _index = None; _gpu_res = None; _meta = []
    _load_index()


def index_ready() -> bool:
    return _index is not None and bool(_meta)


# ---------------------------------------------------------------------------
# Chunk dataclass
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    rank:            int
    score:           float
    channel:         str
    filename:        str
    date:            str
    recorded_at:     Optional[str]
    start_sec:       float
    end_sec:         float
    broadcast_start: Optional[str]
    broadcast_end:   Optional[str]
    hindi_text:      str
    english_text:    str


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search(
    query: str,
    top_k: int = config.TOP_K,
    score_threshold: float = config.SCORE_THRESHOLD,
) -> List[Chunk]:
    """
    Embed the English query (same model + pooling as index-build time)
    and retrieve top-K most similar chunks.
    """
    _load_index()

    q_vec   = _embed_query_fn(query)   # shape (1, 1024), L2-normalised
    n_fetch = min(max(config.FAISS_CANDIDATES, top_k), _index.ntotal)
    scores, indices = _index.search(q_vec, n_fetch)

    chunks = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
        if int(idx) < 0:
            continue
        if float(score) < score_threshold:
            continue
        m = _meta[int(idx)]
        chunks.append(Chunk(
            rank            = rank,
            score           = round(float(score), 4),
            channel         = m["channel"],
            filename        = m["filename"],
            date            = m["date"],
            recorded_at     = m.get("recorded_at"),
            start_sec       = m["start_sec"],
            end_sec         = m["end_sec"],
            broadcast_start = m.get("broadcast_start"),
            broadcast_end   = m.get("broadcast_end"),
            hindi_text      = m["hindi_text"],
            english_text    = m.get("english_text", ""),
        ))
        if len(chunks) >= top_k:
            break
    return chunks


# ---------------------------------------------------------------------------
# Ollama  –  summary only (translation happens at pipeline build time)
# ---------------------------------------------------------------------------

def _ollama_ok() -> bool:
    try:
        urllib.request.urlopen(
            config.OLLAMA_URL.replace("/api/generate", "/api/tags"), timeout=3
        )
        return True
    except Exception:
        return False


def _ollama(prompt: str, timeout: int = 90) -> str:
    import json as _json
    payload = _json.dumps({
        "model":   config.LLM_MODEL,
        "prompt":  prompt,
        "stream":  False,
        "think":   False,
        "options": {"temperature": 0.1},
    }).encode()
    req = urllib.request.Request(
        config.OLLAMA_URL, data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = _json.loads(resp.read())["response"].strip()
            return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    except Exception as exc:
        log.warning(f"Ollama: {exc}")
        return ""


_REWRITE_PROMPT = """You are a search query optimizer for a Hindi news archive.

Fix any typos, spelling errors, or unclear phrasing in the following search query.
Normalize proper nouns, politician names, and place names to their standard English spelling.
Output ONLY the corrected query — no explanation, no quotes, no extra punctuation.
If the query is already correct, output it unchanged.

Query: {query}
Corrected query:"""


def rewrite_query(query: str) -> str:
    """Use the LLM to fix typos and normalize entity names before embedding."""
    if not _ollama_ok():
        return query

    rewritten = _ollama(_REWRITE_PROMPT.format(query=query), timeout=15)
    if not rewritten:
        return query

    rewritten = rewritten.strip().splitlines()[0].strip()
    if not rewritten or len(rewritten) > 3 * len(query):
        log.warning("Query rewrite produced unexpected output — using original")
        return query

    if rewritten != query:
        log.info("Query rewritten: %r -> %r", query, rewritten)
    return rewritten


_SUMMARY_PROMPT = """The user searched for: "{query}"

Below are the most relevant Hindi news transcript segments, already translated to English.
Write a concise 3-8 sentence English summary that directly answers the query
using ONLY facts from these segments. Do not invent anything.

SEGMENTS:
{context}

Summary:"""


def summarize(query: str, chunks: List[Chunk]) -> str:
    if not chunks:
        return "No relevant content found in transcripts for this query."

    context = "\n\n".join(
        f"[{c.rank}] {c.channel} | {c.broadcast_start}-{c.broadcast_end}\n{c.english_text}"
        for c in chunks
    )

    if not _ollama_ok():
        log.warning("Ollama not reachable. Run: ollama serve && ollama pull %s", config.LLM_MODEL)
        return f"[Ollama offline] Top result: {chunks[0].english_text[:500]}"

    return _ollama(_SUMMARY_PROMPT.format(query=query, context=context[:8000]))            or chunks[0].english_text[:500]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    top_k: int = config.TOP_K,
    score_threshold: float = config.SCORE_THRESHOLD,
    query_rewrite: bool = config.QUERY_REWRITE,
) -> dict:
    original_query = query
    if query_rewrite:
        query = rewrite_query(query)

    chunks  = search(query, top_k=top_k, score_threshold=score_threshold)
    summary = summarize(query, chunks)

    return {
        "query":            original_query,
        "rewritten_query":  query,
        "total":            len(chunks),
        "summary":          summary,
        "score_threshold":  score_threshold,
        "faiss_candidates": config.FAISS_CANDIDATES,
        "chunks": [
            {
                "rank":            c.rank,
                "score":           c.score,
                "channel":         c.channel,
                "filename":        c.filename,
                "date":            c.date,
                "broadcast_start": c.broadcast_start,
                "broadcast_end":   c.broadcast_end,
                "start_sec":       c.start_sec,
                "end_sec":         c.end_sec,
                "hindi_text":      c.hindi_text,
                "english_text":    c.english_text,
            }
            for c in chunks
        ],
    }
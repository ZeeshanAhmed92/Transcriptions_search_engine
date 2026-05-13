"""
app.py  –  Flask API server.

Endpoints
  POST /build   Rebuild vector store from transcriptions.db   (run once)
  POST /chat    Query — returns chunks + translations + summary
  GET  /health  Status check

Start:
  python app.py
"""

import logging
import os

from flask import Flask, jsonify, request

import config
import pipeline
import retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger("app")

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False   # allow Hindi in JSON responses


# ── POST /build ───────────────────────────────────────────────────────────────
#
# Rebuild everything from transcriptions.db.
# Call once before first use; call again when new transcriptions are added.
#
# Response:
#   {"status":"ok","chunks":384,"vectors":384,"model":"...","elapsed_s":150}
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/build")
def build():
    try:
        result = pipeline.run()
        retriever.reload()       # hot-load the new index into memory
        return jsonify(result)
    except Exception as exc:
        log.exception("Pipeline build failed")
        return jsonify({"status": "error", "message": str(exc)}), 500


# ── POST /chat ────────────────────────────────────────────────────────────────
#
# Main query endpoint. English query in, structured result out.
#
# Request:
#   {
#     "query":           "Vijay Tamil Nadu oath ceremony",
#     "top_k":           15,    ← optional, default 15
#     "score_threshold": 0.75,  ← optional, default 0.75 (lower = more results)
#     "query_rewrite":   true   ← optional, default true — LLM fixes typos/names
#   }
#
# Response:
#   {
#     "query":   "Vijay Tamil Nadu oath ceremony",
#     "total":   6,
#     "summary": "Thalapathi Vijay was sworn in as Tamil Nadu's 9th CM ...",
#     "chunks": [
#       {
#         "rank":            1,
#         "score":           0.8921,
#         "channel":         "AajTak",
#         "filename":        "1100.mpd.mp4",
#         "date":            "20260510",
#         "broadcast_start": "11:02:30",
#         "broadcast_end":   "11:05:05",
#         "start_sec":       150.0,
#         "end_sec":         305.0,
#         "hindi_text":      "तमिलनाडु के नए सीएम बने थलापति विजय ...",
#         "english_text":    "Thalapathi Vijay was sworn in as Tamil Nadu's new CM ..."
#       },
#       ...
#     ]
#   }
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/chat")
def chat():
    body            = request.get_json(silent=True) or {}
    query           = str(body.get("query", "")).strip()
    top_k           = int(body.get("top_k", config.TOP_K))
    score_threshold = float(body.get("score_threshold", config.SCORE_THRESHOLD))
    query_rewrite   = bool(body.get("query_rewrite", config.QUERY_REWRITE))

    if not query:
        return jsonify({"error": "query is required"}), 400

    try:
        result = retriever.retrieve(
            query,
            top_k=top_k,
            score_threshold=score_threshold,
            query_rewrite=query_rewrite,
        )
        return jsonify(result)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        log.exception("Chat error")
        return jsonify({"error": str(exc)}), 500


# ── GET /debug ────────────────────────────────────────────────────────────────
#
# Returns raw FAISS scores for a query with NO threshold filtering.
# Use this to diagnose score ranges after a model change.
#
# Request:  POST /debug  {"query": "anything on Blinkit", "top_k": 10}
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/debug")
def debug():
    body  = request.get_json(silent=True) or {}
    query = str(body.get("query", "")).strip()
    top_k = int(body.get("top_k", 10))

    if not query:
        return jsonify({"error": "query is required"}), 400

    retriever._load_index()
    from embedder import embed_query
    import numpy as np

    q_vec = embed_query(query)
    n     = min(top_k, retriever._index.ntotal)
    scores, indices = retriever._index.search(q_vec, n)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if int(idx) < 0:
            continue
        m = retriever._meta[int(idx)]
        results.append({
            "score":        round(float(score), 4),
            "filename":     m["filename"],
            "english_text": m.get("english_text", "")[:120],
        })

    return jsonify({
        "query":        query,
        "embedding_model": config.EMBEDDING_MODEL,
        "vector_count": retriever._index.ntotal,
        "results":      results,
    })


# ── GET /health ───────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    idx_ok = retriever.index_ready()
    return jsonify({
        "ok":              os.path.exists(config.SOURCE_DB) and idx_ok,
        "index_ready":     idx_ok,
        "vector_count":    retriever._index.ntotal if idx_ok else 0,
        "source_db":       config.SOURCE_DB,
        "chunks_db":       config.CHUNKS_DB,
        "embedding_model": config.EMBEDDING_MODEL,
        "llm_model":       config.LLM_MODEL,
        "ollama_url":      config.OLLAMA_URL,
    })


# ── Startup ───────────────────────────────────────────────────────────────────

def _startup():
    if os.path.exists(config.FAISS_INDEX) and os.path.exists(config.FAISS_META):
        try:
            retriever._load_index()
            log.info("Cached vector index loaded on startup")
        except Exception as exc:
            log.warning(f"Could not load cached index at startup: {exc}")
    else:
        log.info("No cached index found — call POST /build to create it")


if __name__ == "__main__":
    _startup()
    log.info(f"Server listening on port {config.PORT}")
    app.run(host="0.0.0.0", port=config.PORT, debug=False)

"""
routes.py  -  Flask API endpoints and application factory.
"""

import logging
import os

from flask import Blueprint, Flask, jsonify, request

from . import config
from .pipeline import run, run_chunks, run_vector_store
from .retriever import get_retriever, reset_retriever

log = logging.getLogger("routes")

api = Blueprint("api", __name__)


@api.get("/health")
def health():
    """Check server status and whether the vector store is built."""
    try:
        r = get_retriever()
        return jsonify({
            "status": "ok",
            "units": len(r.meta),
            "manifest": r.manifest,
            "chunks_db": config.CHUNKS_DB,
            "vector_store_dir": config.VECTOR_STORE_DIR,
        })
    except Exception as e:  # noqa: BLE001
        return jsonify({
            "status": "not_ready",
            "error": str(e),
            "chunks_db": config.CHUNKS_DB,
            "chunks_db_exists": os.path.isfile(config.CHUNKS_DB),
            "vector_store_dir": config.VECTOR_STORE_DIR,
            "manifest_exists": os.path.isfile(config.MANIFEST),
        }), 503


@api.post("/build/chunks")
def build_chunks():
    """
    Step 1: Read transcriptions.db, merge ASR segments, translate to English,
    write data/db/chunks.db.
    """
    try:
        result = run_chunks()
        return jsonify(result)
    except Exception as e:  # noqa: BLE001
        log.exception("build/chunks failed")
        return jsonify({"status": "error", "step": "chunks", "error": str(e)}), 500


@api.post("/build/vector-store")
def build_vector_store():
    """
    Step 2: Read chunks.db, embed units, build FAISS + BM25 + SymSpell indexes
    under vector_store/.
    """
    try:
        result = run_vector_store()
        reset_retriever()
        return jsonify(result)
    except FileNotFoundError as e:
        return jsonify({"status": "error", "step": "vector_store", "error": str(e)}), 400
    except Exception as e:  # noqa: BLE001
        log.exception("build/vector-store failed")
        return jsonify({"status": "error", "step": "vector_store", "error": str(e)}), 500


@api.post("/build")
def build_all():
    """Run both steps: chunks.db then vector_store/."""
    try:
        result = run()
        reset_retriever()
        return jsonify(result)
    except Exception as e:  # noqa: BLE001
        log.exception("build failed")
        return jsonify({"status": "error", "step": "full", "error": str(e)}), 500


@api.post("/search")
def search():
    """Search the archive.

    Body: {"query": "...", "top_k": 5}
    top_k=0  →  return ALL segments that clear the relevance floor (exhaustive).
    top_k>0  →  return at most top_k results (default 5, faster).
    """
    body = request.get_json(force=True, silent=True) or {}
    q = (body.get("query") or "").strip()
    if not q:
        return jsonify({"error": "missing 'query'"}), 400
    try:
        top_k = int(body.get("top_k", 5))
        return jsonify(get_retriever().search(q, top_k=top_k))
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 503


@api.post("/chat")
def chat():
    """
    RAG chat: retrieve relevant spans then ask a local Ollama LLM to synthesise an answer.
    Body: {"query": "...", "top_k": 3}
    Requires Ollama running: ollama serve && ollama pull llama3.2:3b
    """
    body = request.get_json(force=True, silent=True) or {}
    q = (body.get("query") or "").strip()
    if not q:
        return jsonify({"error": "missing 'query'"}), 400

    try:
        results = get_retriever().search(q, top_k=int(body.get("top_k", 3)))
    except Exception as e:
        return jsonify({"error": str(e)}), 503

    answers = results.get("answers", [])
    if not answers:
        return jsonify({
            "query": q,
            "answer": "No relevant information found in the archive for this query.",
            "sources": [],
        })

    context_blocks = []
    for i, a in enumerate(answers, 1):
        c = a["citation"]
        context_blocks.append(
            f"[Excerpt {i} | Channel: {c['channel']} | File: {c['filename']} "
            f"| Broadcast: {c['est_broadcast_time']}]\n{a['english_text']}"
        )
    context = "\n\n".join(context_blocks)

    system_prompt = (
        "You are an assistant that answers questions using only the provided Hindi news "
        "broadcast excerpts (already translated to English). "
        "Be concise and factual. Cite the broadcast time and channel when relevant. "
        "If the excerpts do not contain enough information, say so clearly."
    )

    try:
        import json as _json
        import requests as _req
        resp = _req.post(
            f"{config.OLLAMA_URL}/api/chat",
            json={
                "model": config.OLLAMA_MODEL,
                "stream": True,
                "think": config.LLM_THINK,
                "options": {
                    "num_predict": config.LLM_MAX_TOKENS,
                    "num_gpu": config.LLM_NUM_GPU,
                },
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"},
                ],
            },
            stream=True,
            timeout=(10, config.LLM_CHUNK_TIMEOUT),
        )
        resp.raise_for_status()
        parts = []
        for raw in resp.iter_lines():
            if not raw:
                continue
            chunk = _json.loads(raw)
            parts.append(chunk.get("message", {}).get("content", ""))
            if chunk.get("done"):
                break
        answer_text = "".join(parts).strip()
    except Exception as e:
        log.exception("LLM call failed")
        return jsonify({"error": f"LLM call failed: {e}"}), 503

    return jsonify({
        "query": q,
        "corrected_query": results.get("corrected_query", q),
        "corrections": results.get("corrections", []),
        "answer": answer_text,
        "sources": answers,
    })


@api.post("/debug")
def debug():
    """Raw retrieval scores for tuning. Body: {"query": "...", "top_k": 10}"""
    body = request.get_json(force=True, silent=True) or {}
    q = (body.get("query") or "").strip()
    if not q:
        return jsonify({"error": "missing 'query'"}), 400
    try:
        return jsonify(get_retriever().debug(q, top_k=int(body.get("top_k", 10))))
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 503


def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.register_blueprint(api)
    return app

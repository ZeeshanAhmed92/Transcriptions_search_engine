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
    """Search the archive. Body: {"query": "...", "top_k": 5}"""
    body = request.get_json(force=True, silent=True) or {}
    q = (body.get("query") or "").strip()
    if not q:
        return jsonify({"error": "missing 'query'"}), 400
    try:
        return jsonify(get_retriever().search(q, top_k=int(body.get("top_k", 5))))
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 503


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

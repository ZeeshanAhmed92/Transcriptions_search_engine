"""
pipeline.py  -  Two-step build pipeline.

  Step 1  run_chunks()         -> data/db/chunks.db
  Step 2  run_vector_store()  -> vector_store/ (FAISS, BM25, SymSpell, sentences, manifest)

Run:  python app.py build-chunks | build-vector-store | build
"""

import json
import logging
import os
import pickle
import sqlite3
import time

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from . import config, xlate
from .chunking import build_units, parse_segments, split_sentences_en, tokenize_bm25, broadcast_str
from .embedder import embed_passages
from .spell import build_frequency_dict, save_dict

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger("pipeline")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS units (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    source_trans_id INTEGER NOT NULL,
    job_id          TEXT,
    channel         TEXT    NOT NULL,
    filename        TEXT    NOT NULL,
    date            TEXT,
    recorded_at     TEXT,
    window_index    INTEGER NOT NULL,
    start_sec       REAL    NOT NULL,
    end_sec         REAL    NOT NULL,
    broadcast_start TEXT,
    broadcast_end   TEXT,
    hindi_text      TEXT    NOT NULL,
    english_text    TEXT,
    UNIQUE (source_trans_id, window_index)
);
"""


def build_chunks(
    source_db: str = config.SOURCE_DB,
    chunks_db: str = config.CHUNKS_DB,
) -> int:
    log.info(f"Building units (window={config.WINDOW_SIZE}, step={config.STEP_SIZE})")
    src = sqlite3.connect(source_db)
    src.row_factory = sqlite3.Row
    rows = src.execute(
        "SELECT id, job_id, channel, filename, date, recorded_at, content "
        "FROM transcriptions WHERE file_status = 'success' ORDER BY recorded_at"
    ).fetchall()
    src.close()
    log.info(f"Found {len(rows)} successful transcription(s)")

    units = []
    for row in rows:
        segs = parse_segments(row["content"])
        if not segs:
            log.warning(f"  {row['filename']}: no usable segments")
            continue
        u = build_units(
            segs, dict(row), config.WINDOW_SIZE, config.STEP_SIZE, config.MIN_UNIT_CHARS
        )
        units.extend(u)
        log.info(f"  {row['filename']}: {len(segs)} segs -> {len(u)} units")

    if not units:
        log.warning("No units built - check source DB.")
        return 0

    log.info(f"Translating {len(units)} units  Hindi -> English ...")
    english = xlate.translate([u.hindi_text for u in units])

    os.makedirs(os.path.dirname(chunks_db) or ".", exist_ok=True)
    dst = sqlite3.connect(chunks_db)
    dst.executescript(_SCHEMA)
    dst.execute("DELETE FROM units")
    for u, eng in zip(units, english):
        u.english_text = eng
        dst.execute(
            """INSERT OR IGNORE INTO units
               (source_trans_id, job_id, channel, filename, date, recorded_at,
                window_index, start_sec, end_sec, broadcast_start, broadcast_end,
                hindi_text, english_text)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                u.source_trans_id, u.job_id, u.channel, u.filename, u.date,
                u.recorded_at, u.window_index, u.start_sec, u.end_sec,
                broadcast_str(u.recorded_at, u.start_sec),
                broadcast_str(u.recorded_at, u.end_sec),
                u.hindi_text, eng,
            ),
        )
    dst.commit()
    dst.close()
    log.info(f"Wrote {len(units)} units -> {chunks_db}")
    return len(units)


def _load_units(chunks_db: str) -> list[dict]:
    conn = sqlite3.connect(chunks_db)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, channel, filename, date, recorded_at, window_index, "
        "start_sec, end_sec, broadcast_start, broadcast_end, hindi_text, english_text "
        "FROM units ORDER BY id"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def build_dense_index() -> int:
    rows = _load_units(config.CHUNKS_DB)
    if not rows:
        raise RuntimeError("No units in chunks.db - run build_chunks() first.")

    texts = [r["english_text"] or r["hindi_text"] for r in rows]
    log.info(f"Embedding {len(texts)} units with {config.EMBEDDING_MODEL} ...")
    vectors = embed_passages(texts)
    dim = int(vectors.shape[1])

    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    faiss.write_index(index, config.FAISS_INDEX)
    log.info(f"FAISS index -> {config.FAISS_INDEX}  ({index.ntotal} vecs, dim={dim})")

    with open(config.META_STORE, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({
                "db_id": r["id"], "channel": r["channel"], "filename": r["filename"],
                "date": r["date"], "recorded_at": r["recorded_at"],
                "window_index": r["window_index"],
                "start_sec": r["start_sec"], "end_sec": r["end_sec"],
                "broadcast_start": r["broadcast_start"], "broadcast_end": r["broadcast_end"],
                "hindi_text": r["hindi_text"], "english_text": r["english_text"] or "",
            }, ensure_ascii=False) + "\n")
    return len(rows)


def build_bm25() -> int:
    rows = _load_units(config.CHUNKS_DB)
    corpus = [tokenize_bm25(r["english_text"] or r["hindi_text"]) for r in rows]
    bm25 = BM25Okapi(corpus)
    order = [r["id"] for r in rows]
    with open(config.BM25_STORE, "wb") as f:
        pickle.dump({"bm25": bm25, "order": order}, f)
    log.info(f"BM25 -> {config.BM25_STORE}  ({len(order)} docs)")
    return len(order)


def build_symspell() -> int:
    rows = _load_units(config.CHUNKS_DB)
    freq = build_frequency_dict([r["english_text"] or "" for r in rows])
    n = save_dict(freq, config.SYMSPELL_DICT)
    log.info(f"SymSpell dict -> {config.SYMSPELL_DICT}  ({n} terms)")
    return n


def build_sentence_index() -> int:
    rows = _load_units(config.CHUNKS_DB)
    total = 0
    with open(config.SENTENCE_STORE, "w", encoding="utf-8") as f:
        for r in rows:
            for idx, (sent, cs, ce) in enumerate(split_sentences_en(r["english_text"] or "")):
                f.write(json.dumps({
                    "unit_id": r["id"], "sent_idx": idx, "text": sent,
                    "char_start": cs, "char_end": ce,
                }, ensure_ascii=False) + "\n")
                total += 1
    log.info(f"Sentence index -> {config.SENTENCE_STORE}  ({total} sentences)")
    return total


def write_manifest(counts: dict) -> None:
    import faiss as _f
    idx = _f.read_index(config.FAISS_INDEX)
    manifest = {
        "embedding_model": config.EMBEDDING_MODEL,
        "reranker_model": config.RERANKER_MODEL,
        "indictrans_model": config.INDICTRANS_MODEL,
        "embedding_dim": idx.d,
        "window_size": config.WINDOW_SIZE,
        "step_size": config.STEP_SIZE,
        "counts": counts,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(config.MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def run_chunks() -> dict:
    """Build chunks.db: parse ASR segments, translate Hindi -> English."""
    t0 = time.time()
    os.makedirs(config.DB_DIR, exist_ok=True)
    n_units = build_chunks()
    return {
        "status": "ok",
        "step": "chunks",
        "chunks_db": config.CHUNKS_DB,
        "units": n_units,
        "elapsed_s": round(time.time() - t0, 1),
    }


def run_vector_store() -> dict:
    """Build vector_store/ indexes from chunks.db (FAISS, BM25, SymSpell, sentences)."""
    t0 = time.time()
    os.makedirs(config.VECTOR_STORE_DIR, exist_ok=True)

    if not os.path.isfile(config.CHUNKS_DB):
        raise FileNotFoundError(
            f"chunks.db not found at {config.CHUNKS_DB}. Run build/chunks first."
        )

    n_vec = build_dense_index()
    n_bm25 = build_bm25()
    n_terms = build_symspell()
    n_sent = build_sentence_index()

    counts = {
        "units": n_vec,
        "vectors": n_vec,
        "bm25_docs": n_bm25,
        "symspell_terms": n_terms,
        "sentences": n_sent,
    }
    write_manifest(counts)

    return {
        "status": "ok",
        "step": "vector_store",
        "vector_store_dir": config.VECTOR_STORE_DIR,
        "model": config.EMBEDDING_MODEL,
        "elapsed_s": round(time.time() - t0, 1),
        **counts,
    }


def run() -> dict:
    """Full pipeline: chunks.db then vector_store/."""
    t0 = time.time()
    chunks = run_chunks()
    vector = run_vector_store()
    return {
        "status": "ok",
        "step": "full",
        "elapsed_s": round(time.time() - t0, 1),
        "chunks": chunks,
        "vector_store": vector,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

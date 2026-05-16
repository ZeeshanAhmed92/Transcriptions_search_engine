"""
pipeline.py  -  Build the vector store from transcriptions.db.

Steps:
  1. Parse transcriptions.db  →  build overlapping super-chunks
  2. Translate each chunk Hindi → English  (Helsinki-NLP/opus-mt-hi-en)
  3. Embed English text with multilingual-e5-large  (HuggingFace official code)
  4. Build FAISS index  →  save to disk

Run once:
    python pipeline.py

Re-run whenever:
  - New transcriptions are added
  - EMBEDDING_MODEL is changed in config.py
"""

import json
import logging
import re
import sqlite3
import time
from datetime import datetime, timedelta
from typing import List, Optional

import numpy as np
import faiss
import config
from embedder    import embed_passages
from translator  import translate_batch, release as release_translator

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger("pipeline")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS super_chunks (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    source_trans_id INTEGER NOT NULL,
    job_id          TEXT    NOT NULL,
    channel         TEXT    NOT NULL,
    filename        TEXT    NOT NULL,
    date            TEXT    NOT NULL,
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
CREATE INDEX IF NOT EXISTS idx_channel  ON super_chunks (channel);
CREATE INDEX IF NOT EXISTS idx_filename ON super_chunks (filename);
"""

_MATRAS = set("ािीुूृॄेैोौॉॊंःँ्ॅॆॕ")


def _broadcast_time(recorded_at: Optional[str], offset_sec: float) -> Optional[str]:
    if not recorded_at:
        return None
    try:
        from datetime import timedelta
        dt = datetime.strptime(recorded_at.strip(), "%Y%m%d %H%M")
        dt += timedelta(seconds=offset_sec)
        return dt.strftime("%H:%M:%S")
    except ValueError:
        return None


def _heal_and_merge(texts: List[str]) -> str:
    result = ""
    for raw in texts:
        text = raw.strip()
        if not text:
            continue
        if not result:
            result = text
            continue
        i = 0
        while i < len(text) and text[i] in _MATRAS:
            i += 1
        text = text[i:].lstrip()
        if text:
            result = result.rstrip() + " " + text
    return re.sub(r"[ 	]+", " ", result).strip()


# ---------------------------------------------------------------------------
# Step 1  –  build super_chunks.db
# ---------------------------------------------------------------------------

def build_chunks(
    source_db:   str = config.SOURCE_DB,
    chunks_db:   str = config.CHUNKS_DB,
    window_size: int = config.WINDOW_SIZE,
    step_size:   int = config.STEP_SIZE,
) -> int:
    log.info(f"Building super-chunks  (window={window_size}, step={step_size})")

    src = sqlite3.connect(source_db)
    src.row_factory = sqlite3.Row

    dst = sqlite3.connect(chunks_db)
    dst.executescript(_SCHEMA)
    dst.execute("DELETE FROM super_chunks")
    dst.commit()

    rows = src.execute(
        "SELECT id, job_id, channel, filename, date, recorded_at, content "
        "FROM transcriptions WHERE file_status = 'success' ORDER BY recorded_at"
    ).fetchall()
    src.close()

    log.info(f"Found {len(rows)} transcription(s)")
    all_chunks = []

    for row in rows:
        try:
            segments = sorted(
                json.loads(row["content"] or "[]"),
                key=lambda s: float(s.get("start", 0)),
            )
        except (json.JSONDecodeError, TypeError):
            log.warning(f"  Skipping {row['filename']} — bad JSON")
            continue

        if not segments:
            continue

        w_idx = 0
        for pos in range(0, len(segments), step_size):
            window = segments[pos : pos + window_size]
            if not window:
                continue
            merged = _heal_and_merge([s.get("text", "") for s in window])
            if len(merged) < 60:
                continue

            start_sec = float(window[0].get("start", 0))
            end_sec   = float(window[-1].get("end",   0))

            all_chunks.append({
                "source_trans_id": row["id"],
                "job_id":          row["job_id"],
                "channel":         row["channel"],
                "filename":        row["filename"],
                "date":            row["date"],
                "recorded_at":     row["recorded_at"],
                "window_index":    w_idx,
                "start_sec":       round(start_sec, 2),
                "end_sec":         round(end_sec, 2),
                "broadcast_start": _broadcast_time(row["recorded_at"], start_sec),
                "broadcast_end":   _broadcast_time(row["recorded_at"], end_sec),
                "hindi_text":      merged,
            })
            w_idx += 1

        log.info(f"  {row['filename']}  →  {w_idx} super-chunks")

    if not all_chunks:
        log.warning("No chunks built. Check source DB.")
        return 0

    # Translate all Hindi → English in one batched pass
    log.info(f"Translating {len(all_chunks)} chunks  Hindi → English ...")
    english_texts = translate_batch([c["hindi_text"] for c in all_chunks])

    for chunk, eng in zip(all_chunks, english_texts):
        dst.execute(
            """INSERT OR IGNORE INTO super_chunks
               (source_trans_id, job_id, channel, filename, date, recorded_at,
                window_index, start_sec, end_sec,
                broadcast_start, broadcast_end, hindi_text, english_text)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                chunk["source_trans_id"], chunk["job_id"], chunk["channel"],
                chunk["filename"], chunk["date"], chunk["recorded_at"],
                chunk["window_index"], chunk["start_sec"], chunk["end_sec"],
                chunk["broadcast_start"], chunk["broadcast_end"],
                chunk["hindi_text"], eng,
            ),
        )
    dst.commit()
    dst.close()
    log.info(f"Done — {len(all_chunks)} super-chunks saved to {chunks_db}")
    return len(all_chunks)


# ---------------------------------------------------------------------------
# Step 2  –  build FAISS index  (embeds English text)
# ---------------------------------------------------------------------------

def build_index(
    chunks_db:  str = config.CHUNKS_DB,
    index_path: str = config.FAISS_INDEX,
    meta_path:  str = config.FAISS_META,
) -> int:
    conn = sqlite3.connect(chunks_db)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, channel, filename, date, recorded_at, window_index, "
        "start_sec, end_sec, broadcast_start, broadcast_end, hindi_text, english_text "
        "FROM super_chunks ORDER BY id"
    ).fetchall()
    conn.close()

    if not rows:
        raise RuntimeError(f"No chunks in {chunks_db}. Run build_chunks() first.")

    log.info(f"Embedding {len(rows)} chunks (English) ...")
    texts = [r["english_text"] or r["hindi_text"] for r in rows]

    vectors = embed_passages(texts)   # shape (N, 1024), L2-normalised

    dim       = vectors.shape[1]
    cpu_index = faiss.IndexFlatIP(dim)   # cosine on L2-normalised vecs
    cpu_index.add(vectors)
    faiss.write_index(cpu_index, index_path)
    log.info(f"FAISS index saved → {index_path}  ({len(rows)} vectors, dim={dim})")

    if config.USE_GPU_FAISS:
        try:
            res = faiss.StandardGpuResources()
            gpu = faiss.index_cpu_to_gpu(res, config.FAISS_GPU_ID, cpu_index)
            log.info(f"GPU index verified on GPU:{config.FAISS_GPU_ID}  ✓")
            del gpu, res
        except Exception as exc:
            log.warning(f"GPU verification failed: {exc}")

    meta = [
        {
            "db_id":           r["id"],
            "channel":         r["channel"],
            "filename":        r["filename"],
            "date":            r["date"],
            "recorded_at":     r["recorded_at"],
            "window_index":    r["window_index"],
            "start_sec":       r["start_sec"],
            "end_sec":         r["end_sec"],
            "broadcast_start": r["broadcast_start"],
            "broadcast_end":   r["broadcast_end"],
            "hindi_text":      r["hindi_text"],
            "english_text":    r["english_text"] or "",
        }
        for r in rows
    ]
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return len(rows)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run() -> dict:
    t0 = time.time()
    n_chunks = build_chunks()

    # Free IndicTrans2 from GPU before loading the embedding model.
    # Both models together with Ollama would exceed 12 GB VRAM.
    release_translator()

    n_vectors = build_index()
    return {
        "status":    "ok",
        "chunks":    n_chunks,
        "vectors":   n_vectors,
        "model":     config.EMBEDDING_MODEL,
        "elapsed_s": round(time.time() - t0, 1),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
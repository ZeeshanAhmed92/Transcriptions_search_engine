"""
pipeline.py  -  Two-step build pipeline.

  Step 1  run_chunks()        -> chunks.db (units + sentences tables)
  Step 2  run_vector_store()  -> vector_store/ (FAISS, BM25, SymSpell, manifest)

Both steps are INCREMENTAL:
  - run_chunks(): skips source_trans_ids already present in units table.
  - run_vector_store(): embeds only units where faiss_idx IS NULL, appending
    to the existing FAISS index.  BM25 and SymSpell are always rebuilt from
    the full corpus (fast; BM25 can't be updated incrementally with rank_bm25).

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

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #

_UNITS_DDL = """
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
    faiss_idx       INTEGER,
    UNIQUE (source_trans_id, window_index)
);
"""

_SENTENCES_DDL = """
CREATE TABLE IF NOT EXISTS sentences (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    unit_id     INTEGER NOT NULL REFERENCES units(id),
    sent_idx    INTEGER NOT NULL,
    text        TEXT    NOT NULL,
    char_start  INTEGER NOT NULL,
    char_end    INTEGER NOT NULL,
    faiss_idx   INTEGER,
    UNIQUE (unit_id, sent_idx)
);
CREATE INDEX IF NOT EXISTS sentences_unit_id ON sentences(unit_id);
"""


def _open_chunks_db(path: str) -> sqlite3.Connection:
    """Open chunks.db, create/migrate schema, return connection."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_UNITS_DDL + _SENTENCES_DDL)
    # Migrations for older DBs.
    unit_cols = {r[1] for r in conn.execute("PRAGMA table_info(units)").fetchall()}
    if "faiss_idx" not in unit_cols:
        conn.execute("ALTER TABLE units ADD COLUMN faiss_idx INTEGER")
    sent_cols = {r[1] for r in conn.execute("PRAGMA table_info(sentences)").fetchall()}
    if sent_cols and "faiss_idx" not in sent_cols:
        conn.execute("ALTER TABLE sentences ADD COLUMN faiss_idx INTEGER")
    conn.commit()
    return conn


# --------------------------------------------------------------------------- #
# Step 1: chunks (translation)
# --------------------------------------------------------------------------- #

def build_chunks(
    source_db: str = config.SOURCE_DB,
    chunks_db: str = config.CHUNKS_DB,
) -> int:
    log.info(f"Building units (window={config.WINDOW_SIZE}, step={config.STEP_SIZE})")
    src = sqlite3.connect(source_db)
    src.row_factory = sqlite3.Row
    all_rows = src.execute(
        "SELECT id, job_id, channel, filename, date, recorded_at, content "
        "FROM transcriptions WHERE file_status = 'success' ORDER BY recorded_at"
    ).fetchall()
    src.close()
    log.info(f"Found {len(all_rows)} successful transcription(s)")

    dst = _open_chunks_db(chunks_db)

    # Skip source rows already translated.
    done = {r[0] for r in dst.execute("SELECT DISTINCT source_trans_id FROM units").fetchall()}
    new_rows = [r for r in all_rows if r["id"] not in done]

    if not new_rows:
        total = dst.execute("SELECT COUNT(*) FROM units").fetchone()[0]
        log.info(f"All source rows already chunked ({total} units in DB) — skipping translation.")
        dst.close()
        return total

    log.info(f"{len(done)} source row(s) already done; processing {len(new_rows)} new one(s).")

    new_units = []
    for row in new_rows:
        segs = parse_segments(row["content"])
        if not segs:
            log.warning(f"  {row['filename']}: no usable segments")
            continue
        u = build_units(segs, dict(row), config.WINDOW_SIZE, config.STEP_SIZE, config.MIN_UNIT_CHARS)
        new_units.extend(u)
        log.info(f"  {row['filename']}: {len(segs)} segs -> {len(u)} units")

    if not new_units:
        dst.close()
        return 0

    log.info(f"Translating {len(new_units)} new units  Hindi -> English ...")
    english = xlate.translate([u.hindi_text for u in new_units])

    for u, eng in zip(new_units, english):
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

    # Index sentences for every newly inserted unit (look up by source_trans_id).
    _build_sentences_for_new(dst, new_units)

    total = dst.execute("SELECT COUNT(*) FROM units").fetchone()[0]
    dst.close()
    log.info(f"chunks.db now has {total} units ({len(new_units)} newly added)")
    return total


def _build_sentences_for_new(conn: sqlite3.Connection, new_units) -> None:
    """Insert sentence rows for units that were just translated."""
    stids = list({u.source_trans_id for u in new_units})
    placeholders = ",".join("?" * len(stids))
    rows = conn.execute(
        f"SELECT id, english_text FROM units "
        f"WHERE source_trans_id IN ({placeholders}) AND english_text IS NOT NULL",
        stids,
    ).fetchall()

    for row in rows:
        uid, text = row["id"], row["english_text"]
        for idx, (sent, cs, ce) in enumerate(split_sentences_en(text or "")):
            conn.execute(
                "INSERT OR IGNORE INTO sentences (unit_id, sent_idx, text, char_start, char_end) "
                "VALUES (?,?,?,?,?)",
                (uid, idx, sent, cs, ce),
            )
    conn.commit()
    log.info(f"Sentences indexed for {len(rows)} new units.")


# --------------------------------------------------------------------------- #
# Step 2: vector store
# --------------------------------------------------------------------------- #

def _load_all_units(chunks_db: str) -> list:
    conn = sqlite3.connect(chunks_db)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, channel, filename, date, recorded_at, window_index, "
        "start_sec, end_sec, broadcast_start, broadcast_end, "
        "hindi_text, english_text, faiss_idx "
        "FROM units ORDER BY id"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def build_dense_index() -> int:
    """Embed units not yet in FAISS (faiss_idx IS NULL); append to existing index."""
    conn = sqlite3.connect(config.CHUNKS_DB)
    conn.row_factory = sqlite3.Row

    # Find units that still need embedding.
    unindexed = conn.execute(
        "SELECT id, english_text, hindi_text FROM units WHERE faiss_idx IS NULL ORDER BY id"
    ).fetchall()

    if not unindexed:
        total = conn.execute("SELECT COUNT(*) FROM units WHERE faiss_idx IS NOT NULL").fetchone()[0]
        log.info(f"All {total} units already in FAISS index — skipping embedding.")
        conn.close()
        return total

    texts = [r["english_text"] or "" for r in unindexed]  # embed English only
    log.info(f"Embedding {len(texts)} new units with {config.EMBEDDING_MODEL} ...")
    vectors = embed_passages(texts)
    dim = int(vectors.shape[1])

    if os.path.isfile(config.FAISS_INDEX):
        index = faiss.read_index(config.FAISS_INDEX)
        if index.d != dim:
            raise RuntimeError(
                f"Existing FAISS index has dim={index.d} but new embeddings are dim={dim}. "
                "Delete the index and rebuild."
            )
        log.info(f"Appending to existing FAISS index ({index.ntotal} vectors already present).")
    else:
        index = faiss.IndexFlatIP(dim)

    start_idx = index.ntotal
    index.add(vectors)

    # Persist updated index.
    os.makedirs(config.VECTOR_STORE_DIR, exist_ok=True)
    faiss.write_index(index, config.FAISS_INDEX)

    # Update faiss_idx in DB.
    updates = [(start_idx + i, r["id"]) for i, r in enumerate(unindexed)]
    conn.executemany("UPDATE units SET faiss_idx=? WHERE id=?", updates)
    conn.commit()
    conn.close()

    log.info(f"FAISS index -> {config.FAISS_INDEX}  ({index.ntotal} total vecs, dim={dim})")
    return index.ntotal


def _build_faiss_index(vectors: np.ndarray, path: str, train_ivf: bool) -> faiss.Index:
    """Build flat or IVF inner-product index over L2-normalised vectors."""
    dim = int(vectors.shape[1])
    n = vectors.shape[0]
    use_ivf = train_ivf and n >= config.CLUSTER_MIN_SENTENCES
    if use_ivf:
        nlist = config.CLUSTER_NLIST or max(4, int(np.sqrt(n)))
        nlist = min(nlist, n // 10 or 1)
        nlist = max(nlist, 4)
        log.info(f"Training FAISS IVF index: n={n} nlist={nlist} dim={dim}")
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(vectors)
        index.add(vectors)
        index.nprobe = min(config.FAISS_NPROBE, nlist)
        log.info(f"IVF index ready (nprobe={index.nprobe})")
    else:
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
    return index


def build_sentence_dense_index() -> int:
    """Embed each English sentence; primary dense index for retrieval."""
    conn = sqlite3.connect(config.CHUNKS_DB)
    conn.row_factory = sqlite3.Row
    unindexed = conn.execute(
        "SELECT id, unit_id, text FROM sentences WHERE faiss_idx IS NULL ORDER BY id"
    ).fetchall()

    if not unindexed:
        total = conn.execute("SELECT COUNT(*) FROM sentences WHERE faiss_idx IS NOT NULL").fetchone()[0]
        log.info(f"All {total} sentences already in sentence FAISS — skipping.")
        conn.close()
        return total

    texts = [r["text"] or "" for r in unindexed]
    log.info(f"Embedding {len(texts)} English sentences with {config.EMBEDDING_MODEL} ...")
    vectors = embed_passages(texts)
    dim = int(vectors.shape[1])

    if os.path.isfile(config.SENTENCE_FAISS_INDEX):
        existing = faiss.read_index(config.SENTENCE_FAISS_INDEX)
        if existing.d != dim:
            raise RuntimeError(
                f"Sentence FAISS dim={existing.d} != new dim={dim}. Delete vector_store/ and rebuild."
            )
        start_idx = existing.ntotal
        existing.add(vectors)
        index = existing
        log.info(f"Appending {len(texts)} vectors to sentence FAISS ({start_idx} existing).")
    else:
        start_idx = 0
        train_ivf = len(texts) >= config.CLUSTER_MIN_SENTENCES and not os.path.isfile(
            config.SENTENCE_FAISS_INDEX
        )
        # For incremental first build on empty, train_ivf only when batch is large enough
        index = _build_faiss_index(vectors, config.SENTENCE_FAISS_INDEX, train_ivf=train_ivf)

    os.makedirs(config.VECTOR_STORE_DIR, exist_ok=True)
    faiss.write_index(index, config.SENTENCE_FAISS_INDEX)
    updates = [(start_idx + i, r["id"]) for i, r in enumerate(unindexed)]
    conn.executemany("UPDATE sentences SET faiss_idx=? WHERE id=?", updates)
    conn.commit()
    conn.close()
    log.info(f"Sentence FAISS -> {config.SENTENCE_FAISS_INDEX}  ({index.ntotal} vecs)")
    return index.ntotal


def build_bm25() -> int:
    """Full rebuild from all units in DB (rank_bm25 can't be incremented)."""
    rows = _load_all_units(config.CHUNKS_DB)
    corpus = [tokenize_bm25(r["english_text"] or r["hindi_text"]) for r in rows]
    bm25 = BM25Okapi(corpus)
    order = [r["id"] for r in rows]  # db_id; same key used everywhere else
    os.makedirs(config.VECTOR_STORE_DIR, exist_ok=True)
    with open(config.BM25_STORE, "wb") as f:
        pickle.dump({"bm25": bm25, "order": order}, f)
    log.info(f"BM25 -> {config.BM25_STORE}  ({len(order)} docs)")
    return len(order)


def build_bm25_sentences() -> int:
    """BM25 over English sentences (maps hits back to unit_id at query time)."""
    conn = sqlite3.connect(config.CHUNKS_DB)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, unit_id, text FROM sentences ORDER BY id"
    ).fetchall()
    conn.close()
    corpus = [tokenize_bm25(r["text"] or "") for r in rows]
    bm25 = BM25Okapi(corpus)
    meta = [{"sent_id": r["id"], "unit_id": r["unit_id"]} for r in rows]
    os.makedirs(config.VECTOR_STORE_DIR, exist_ok=True)
    with open(config.BM25_SENTENCES_STORE, "wb") as f:
        pickle.dump({"bm25": bm25, "meta": meta}, f)
    log.info(f"Sentence BM25 -> {config.BM25_SENTENCES_STORE}  ({len(meta)} sents)")
    return len(meta)


def build_symspell() -> int:
    conn = sqlite3.connect(config.CHUNKS_DB)
    conn.row_factory = sqlite3.Row
    unit_texts = [r[0] or "" for r in conn.execute("SELECT english_text FROM units").fetchall()]
    sent_texts = [r[0] or "" for r in conn.execute("SELECT text FROM sentences").fetchall()]
    conn.close()
    freq = build_frequency_dict(unit_texts + sent_texts)
    os.makedirs(config.VECTOR_STORE_DIR, exist_ok=True)
    n = save_dict(freq, config.SYMSPELL_DICT)
    log.info(f"SymSpell dict -> {config.SYMSPELL_DICT}  ({n} terms)")
    return n


def write_manifest(counts: dict) -> None:
    import faiss as _f
    idx = _f.read_index(config.FAISS_INDEX)
    sent_idx = None
    if os.path.isfile(config.SENTENCE_FAISS_INDEX):
        sent_idx = faiss.read_index(config.SENTENCE_FAISS_INDEX)

    manifest = {
        "embedding_model": config.EMBEDDING_MODEL,
        "reranker_model": config.RERANKER_MODEL,
        "indictrans_model": config.INDICTRANS_MODEL,
        "embedding_dim": idx.d,
        "use_sentence_index": config.USE_SENTENCE_INDEX,
        "sentence_vectors": sent_idx.ntotal if sent_idx else 0,
        "index_type": type(sent_idx).__name__ if sent_idx else "none",
        "window_size": config.WINDOW_SIZE,
        "step_size": config.STEP_SIZE,
        "counts": counts,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    os.makedirs(config.VECTOR_STORE_DIR, exist_ok=True)
    with open(config.MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def run_chunks() -> dict:
    """Translate new source rows -> chunks.db (incremental)."""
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
    """Build/update vector_store/ indexes from chunks.db (FAISS incremental, BM25 full)."""
    t0 = time.time()

    if not os.path.isfile(config.CHUNKS_DB):
        raise FileNotFoundError(
            f"chunks.db not found at {config.CHUNKS_DB}. Run build/chunks first."
        )

    n_unit_vec = build_dense_index()
    n_sent_vec = build_sentence_dense_index() if config.USE_SENTENCE_INDEX else 0
    n_bm25 = build_bm25()
    n_bm25_sent = build_bm25_sentences() if config.USE_SENTENCE_INDEX else 0
    n_terms = build_symspell()

    conn = sqlite3.connect(config.CHUNKS_DB)
    n_sent = conn.execute("SELECT COUNT(*) FROM sentences").fetchone()[0]
    n_sent_indexed = conn.execute(
        "SELECT COUNT(*) FROM sentences WHERE faiss_idx IS NOT NULL"
    ).fetchone()[0]
    conn.close()

    counts = {
        "units": n_unit_vec,
        "unit_vectors": n_unit_vec,
        "sentence_vectors": n_sent_vec,
        "sentence_vectors_indexed": n_sent_indexed,
        "bm25_docs": n_bm25,
        "bm25_sentences": n_bm25_sent,
        "symspell_terms": n_terms,
        "sentences": n_sent,
        "use_sentence_index": config.USE_SENTENCE_INDEX,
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
    """Full pipeline: run_chunks() then run_vector_store()."""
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

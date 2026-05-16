"""
retriever.py  -  Hybrid retrieval + precise span extraction.

Query flow:
  SymSpell correct
    -> BGE-m3 dense top-K  +  BM25 lexical top-K
    -> Reciprocal Rank Fusion
    -> bge-reranker-v2-m3 cross-encoder rerank (keep best units)
    -> split winning units into sentences, score each with the SAME
       cross-encoder, return only the minimal contiguous span that
       answers the query (not the whole chunk)
    -> citation: channel, filename, absolute broadcast time, offset

English in, English out. Pure extractive - every returned word is verbatim
from the translated transcript and traceable to a broadcast timestamp.
"""

import json
import logging
import os
import pickle
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from . import config
from .chunking import (
    broadcast_str,
    estimate_sentence_span,
    fmt_offset,
    split_sentences_en,
    tokenize_bm25,
)
from .embedder import embed_query
from .query_utils import normalize_search_query, search_queries
from symspellpy import Verbosity

from .spell import correct_query, load_symspell

log = logging.getLogger("retriever")


@dataclass
class Citation:
    channel: str
    filename: str
    date: str
    recorded_at: str
    window_start_sec: float
    window_end_sec: float
    broadcast_window_start: Optional[str]
    broadcast_window_end: Optional[str]
    est_broadcast_time: Optional[str]
    offset_in_file: str


@dataclass
class Answer:
    english_text: str   # extracted span only (not the full unit)
    hindi_text: str     # proportional Hindi span corresponding to the extracted portion
    score: float
    citation: Citation


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))


class Retriever:
    def __init__(self):
        self._load_artifacts()
        self._reranker = None  # lazy (heavy model)

    # ----------------------------------------------------------------- load
    def _load_artifacts(self):
        import sqlite3

        with open(config.MANIFEST, encoding="utf-8") as f:
            self.manifest = json.load(f)

        if self.manifest["embedding_model"] != config.EMBEDDING_MODEL:
            raise RuntimeError(
                f"Embedding model mismatch: index built with "
                f"'{self.manifest['embedding_model']}' but config is "
                f"'{config.EMBEDDING_MODEL}'. Rebuild: python app.py build-vector-store"
            )

        self.use_sentence_index = (
            config.USE_SENTENCE_INDEX
            and os.path.isfile(config.SENTENCE_FAISS_INDEX)
            and os.path.isfile(config.BM25_SENTENCES_STORE)
        )
        if config.USE_SENTENCE_INDEX and not self.use_sentence_index:
            raise RuntimeError(
                "Sentence index not built. Run: python app.py build-vector-store"
            )

        conn = sqlite3.connect(config.CHUNKS_DB)
        conn.row_factory = sqlite3.Row

        unit_rows = conn.execute(
            "SELECT id AS db_id, faiss_idx, channel, filename, date, recorded_at, "
            "window_index, start_sec, end_sec, broadcast_start, broadcast_end, "
            "hindi_text, english_text FROM units ORDER BY id"
        ).fetchall()
        self.by_id: Dict[int, dict] = {r["db_id"]: dict(r) for r in unit_rows}
        self.meta = [self.by_id[r["db_id"]] for r in unit_rows if r["faiss_idx"] is not None]

        sent_rows = conn.execute(
            "SELECT unit_id, sent_idx, text, char_start, char_end "
            "FROM sentences ORDER BY unit_id, sent_idx"
        ).fetchall()
        self.sentences: Dict[int, List[dict]] = {}
        for s in sent_rows:
            self.sentences.setdefault(s["unit_id"], []).append(dict(s))

        if self.use_sentence_index:
            self.sentence_index = faiss.read_index(config.SENTENCE_FAISS_INDEX)
            if self.sentence_index.d != self.manifest["embedding_dim"]:
                raise RuntimeError("Sentence FAISS dim != manifest dim - rebuild.")
            if hasattr(self.sentence_index, "nprobe"):
                self.sentence_index.nprobe = min(
                    config.FAISS_NPROBE,
                    getattr(self.sentence_index, "nlist", config.FAISS_NPROBE),
                )
            sidx_rows = conn.execute(
                "SELECT id, unit_id, faiss_idx, text FROM sentences "
                "WHERE faiss_idx IS NOT NULL ORDER BY faiss_idx"
            ).fetchall()
            self.sentence_meta: List[dict] = [dict(r) for r in sidx_rows]
            with open(config.BM25_SENTENCES_STORE, "rb") as f:
                bm_s = pickle.load(f)
            self.bm25_sent = bm_s["bm25"]
            self.bm25_sent_meta = bm_s["meta"]
            self.index = self.sentence_index
        elif os.path.isfile(config.FAISS_INDEX):
            self.index = faiss.read_index(config.FAISS_INDEX)
            if self.index.d != self.manifest["embedding_dim"]:
                raise RuntimeError("FAISS dim != manifest dim - rebuild the index.")
        else:
            raise RuntimeError("No FAISS index found. Run build-vector-store.")

        conn.close()

        with open(config.BM25_STORE, "rb") as f:
            bm = pickle.load(f)
        self.bm25 = bm["bm25"]
        self.bm25_order: List[int] = bm["order"]

        self.sym = load_symspell(config.SYMSPELL_DICT, config.SPELL_MAX_EDIT)
        idx_kind = "sentence+IVF" if self.use_sentence_index else "unit"
        log.info(
            f"Retriever ready: {len(self.by_id)} units, "
            f"{sum(len(v) for v in self.sentences.values())} sentences, "
            f"dense={idx_kind}"
        )

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            device = config.device()
            log.info(f"Loading reranker: {config.RERANKER_MODEL}  (device={device})")
            try:
                self._reranker = CrossEncoder(config.RERANKER_MODEL, device=device)
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and device != "cpu":
                    log.warning("Reranker GPU OOM — falling back to CPU")
                    import torch; torch.cuda.empty_cache()
                    self._reranker = CrossEncoder(config.RERANKER_MODEL, device="cpu")
                else:
                    raise
        return self._reranker

    @staticmethod
    def _hindi_span(hindi: str, english: str, char_start: int, char_end: int) -> str:
        """Estimate the Hindi portion proportional to the extracted English span."""
        total_en = max(len(english), 1)
        hi_len = len(hindi)
        s = int(char_start / total_en * hi_len)
        e = int(char_end / total_en * hi_len)
        # Snap outward to whitespace / Devanagari punctuation boundaries.
        while s > 0 and hindi[s - 1] not in " \n।":
            s -= 1
        while e < hi_len and hindi[e] not in " \n।":
            e += 1
        span = hindi[s:e].strip()
        return span if span else hindi

    def _ce_prob(self, pairs: List[Tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.array([])
        raw = np.asarray(self.reranker.predict(pairs), dtype="float32").reshape(-1)
        return _sigmoid(raw)

    # -------------------------------------------------------------- retrieve
    @staticmethod
    def _collapse_sentences_to_units(
        faiss_indices: np.ndarray, scores: np.ndarray, sentence_meta: List[dict], k: int
    ) -> List[int]:
        """Map sentence hits to unit_ids; keep best sentence score per unit."""
        unit_best: Dict[int, float] = {}
        for i, fi in enumerate(faiss_indices):
            if fi < 0 or fi >= len(sentence_meta):
                continue
            uid = sentence_meta[fi]["unit_id"]
            sc = float(scores[i])
            if uid not in unit_best or sc > unit_best[uid]:
                unit_best[uid] = sc
        ranked = sorted(unit_best.items(), key=lambda kv: -kv[1])
        return [uid for uid, _ in ranked[:k]]

    def dense_search(self, query: str, k: int) -> List[int]:
        qv = embed_query(query)
        n = min(k, self.index.ntotal)
        scores, idx = self.index.search(qv, n)
        if self.use_sentence_index:
            return self._collapse_sentences_to_units(
                idx[0], scores[0], self.sentence_meta, k
            )
        return [self.meta[i]["db_id"] for i in idx[0] if i != -1]

    def bm25_search(self, query: str, k: int) -> List[int]:
        toks = tokenize_bm25(query)
        if not toks:
            return []
        if self.use_sentence_index:
            scores = self.bm25_sent.get_scores(toks)
            top = np.argsort(scores)[::-1][: min(k * 3, len(scores))]
            unit_best: Dict[int, float] = {}
            for i in top:
                if scores[i] <= 0:
                    continue
                uid = self.bm25_sent_meta[i]["unit_id"]
                sc = float(scores[i])
                if uid not in unit_best or sc > unit_best[uid]:
                    unit_best[uid] = sc
            ranked = sorted(unit_best.items(), key=lambda kv: -kv[1])
            return [uid for uid, _ in ranked[:k]]
        scores = self.bm25.get_scores(toks)
        top = np.argsort(scores)[::-1][:k]
        return [self.bm25_order[i] for i in top if scores[i] > 0]

    def keyword_search(self, query: str, k: int) -> List[int]:
        """
        Substring match on sentence text — catches ASR typos (blinkit vs Blinket)
        that BM25 token equality misses.
        """
        import sqlite3
        toks = [t for t in tokenize_bm25(query) if len(t) >= 4]
        if not toks:
            return []
        conn = sqlite3.connect(config.CHUNKS_DB)
        unit_ids: List[int] = []
        seen = set()
        for tok in toks:
            patterns = [f"%{tok}%"]
            if len(tok) >= 5:
                patterns.append(f"%{tok[:5]}%")  # blinkit -> %blink% matches Blinket
            sug = self.sym.lookup(
                tok.lower(), Verbosity.TOP, max_edit_distance=config.SPELL_MAX_EDIT,
                include_unknown=False,
            )
            if sug and sug[0].term != tok.lower():
                patterns.append(f"%{sug[0].term}%")
            rows = []
            for pattern in patterns:
                rows.extend(conn.execute(
                    "SELECT DISTINCT unit_id FROM sentences WHERE LOWER(text) LIKE LOWER(?)",
                    (pattern,),
                ).fetchall())
            for (uid,) in rows:
                if uid not in seen:
                    seen.add(uid)
                    unit_ids.append(uid)
                if len(unit_ids) >= k:
                    break
            if len(unit_ids) >= k:
                break
        conn.close()
        return unit_ids[:k]

    @staticmethod
    def rrf_fuse(dense: List[int], bm25: List[int], k: int) -> List[int]:
        fused: Dict[int, float] = {}
        for rank, did in enumerate(dense):
            fused[did] = fused.get(did, 0.0) + 1.0 / (k + rank + 1)
        for rank, did in enumerate(bm25):
            fused[did] = fused.get(did, 0.0) + 1.0 / (k + rank + 1)
        return [d for d, _ in sorted(fused.items(), key=lambda kv: -kv[1])]

    @staticmethod
    def _merge_ranked_lists(k: int, *lists: List[int]) -> List[int]:
        """RRF-merge multiple ranked id lists (e.g. dense hits for raw + normalized query)."""
        fused: Dict[int, float] = {}
        for lst in lists:
            for rank, did in enumerate(lst):
                fused[did] = fused.get(did, 0.0) + 1.0 / (k + rank + 1)
        return [d for d, _ in sorted(fused.items(), key=lambda kv: -kv[1])]

    def _qualify_units(self, reranked: List[Tuple[int, float]]) -> List[Tuple[int, float]]:
        """
        Keep units that clear an absolute floor AND stay within UNIT_SCORE_MARGIN
        of the top hit. Adapts per query — no fixed topic lists.
        """
        if not reranked:
            return []
        best_score = reranked[0][1]
        if best_score < config.UNIT_SCORE_FLOOR:
            return []
        adaptive_floor = max(config.UNIT_SCORE_FLOOR, best_score - config.UNIT_SCORE_MARGIN)
        return [(uid, s) for uid, s in reranked if s >= adaptive_floor]

    def rerank(self, query: str, unit_ids: List[int], keep: int) -> List[Tuple[int, float]]:
        pairs = [(query, self.by_id[d]["english_text"] or "")
                 for d in unit_ids]
        probs = self._ce_prob(pairs)
        ranked = sorted(zip(unit_ids, probs), key=lambda kv: -kv[1])
        return [(d, float(p)) for d, p in ranked[:keep]]

    # --------------------------------------------------------- span extract
    def _extract_span(
        self,
        query: str,
        unit_id: int,
        unit_score: Optional[float] = None,
    ) -> Optional[Tuple[str, float, int, int]]:
        """Return (span_text, best_prob, char_start, char_end) or None."""
        meta = self.by_id[unit_id]
        sents = self.sentences.get(unit_id)
        eng = meta["english_text"] or ""
        if not sents:
            sents = [{"text": s, "char_start": cs, "char_end": ce}
                     for s, cs, ce in split_sentences_en(eng)]
        if not sents:
            return None

        probs = self._ce_prob([(query, s["text"]) for s in sents])
        best = int(np.argmax(probs))
        best_prob = float(probs[best])

        if best_prob < config.RERANK_SCORE_FLOOR:
            # Unit already passed the reranker gate — return its best sentence
            # rather than dropping a relevant hit (common with ASR-noisy text).
            if not (
                config.SPAN_FALLBACK_ON_UNIT_PASS
                and unit_score is not None
                and unit_score >= config.UNIT_SCORE_FLOOR
            ):
                return None
            chosen = sents[best : best + 1]
            text = chosen[0]["text"].strip()
            cs, ce = chosen[0]["char_start"], chosen[0]["char_end"]
            return text, round(max(best_prob, unit_score * 0.95), 4), cs, ce

        # Grow a contiguous span around the best sentence.
        # A neighbour is included only if it clears both the absolute floor AND
        # stays within SENT_EXPAND_MARGIN of the best sentence's score.
        # This prevents an unrelated adjacent sentence (different news story in the
        # same broadcast window) from being pulled into the returned span.
        expand_floor = max(config.RERANK_SCORE_FLOOR, probs[best] - config.SENT_EXPAND_MARGIN)
        lo = hi = best
        while (hi - lo + 1) < config.EXTRACT_MAX_SENTENCES:
            left = probs[lo - 1] if lo - 1 >= 0 else -1.0
            right = probs[hi + 1] if hi + 1 < len(sents) else -1.0
            if max(left, right) < expand_floor:
                break
            if right >= left:
                hi += 1
            else:
                lo -= 1

        chosen = sents[lo : hi + 1]
        text = " ".join(s["text"].strip() for s in chosen).strip()
        cs = min(s["char_start"] for s in chosen)
        ce = max(s["char_end"] for s in chosen)
        return text, float(probs[best]), cs, ce

    def _citation(self, unit_id: int, char_start: int, char_end: int) -> Citation:
        m = self.by_id[unit_id]
        total = len(m["english_text"] or "") or 1
        est_s, est_e = estimate_sentence_span(
            m["start_sec"], m["end_sec"], char_start, char_end, total
        )
        return Citation(
            channel=m["channel"], filename=m["filename"], date=m["date"],
            recorded_at=m["recorded_at"],
            window_start_sec=m["start_sec"], window_end_sec=m["end_sec"],
            broadcast_window_start=m["broadcast_start"],
            broadcast_window_end=m["broadcast_end"],
            est_broadcast_time=broadcast_str(m["recorded_at"], est_s),
            offset_in_file=fmt_offset(est_s),
        )

    # --------------------------------------------------------------- search
    def search(self, query: str, top_k: int = 5) -> dict:
        """Search the archive.

        top_k=0  →  return every segment that clears RERANK_SCORE_FLOOR
                    (reranks the full fused candidate pool; slower but exhaustive).
        top_k>0  →  return at most top_k results (faster; reranks only RERANK_KEEP
                    candidates).
        """
        search_q = normalize_search_query(query) or query
        corrected, fixes = correct_query(
            search_q,
            self.sym,
            config.SPELL_MAX_EDIT,
            config.SPELL_MIN_FREQ,
            config.SPELL_MIN_FREQ_SHORT,
            config.SPELL_SHORT_MAX_LEN,
        )
        rerank_q = corrected or search_q

        dense_lists = [self.dense_search(q, config.DENSE_TOPK) for q in search_queries(query)]
        dense = (
            self._merge_ranked_lists(config.RRF_K, *dense_lists)
            if len(dense_lists) > 1
            else dense_lists[0]
        )
        bm25 = self.bm25_search(corrected, config.BM25_TOPK)
        keyword = self.keyword_search(corrected, config.BM25_TOPK)
        fused = self.rrf_fuse(
            self.rrf_fuse(dense, bm25, config.RRF_K),
            keyword,
            config.RRF_K,
        )

        if not fused:
            return {"query": query, "corrected_query": corrected,
                    "search_query": search_q,
                    "corrections": fixes, "answers": [],
                    "message": "No matching content found."}

        return_all = (top_k == 0)
        keep = len(fused) if return_all else config.RERANK_KEEP
        reranked = self.rerank(rerank_q, fused, keep)

        qualified = self._qualify_units(reranked)
        if not qualified:
            return {"query": query, "corrected_query": corrected,
                    "search_query": search_q,
                    "corrections": [{"from": a, "to": b} for a, b in fixes],
                    "answers": [], "total": 0,
                    "message": "No confident answer in the archive."}

        answers: List[Answer] = []
        seen = set()
        for unit_id, unit_score in qualified:
            got = self._extract_span(rerank_q, unit_id, unit_score=unit_score)
            if not got:
                continue
            text, prob, cs, ce = got
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            m = self.by_id[unit_id]
            answers.append(Answer(
                english_text=text,
                hindi_text=self._hindi_span(
                    m["hindi_text"] or "", m["english_text"] or "", cs, ce
                ),
                score=round(prob, 4),
                citation=self._citation(unit_id, cs, ce),
            ))
            if not return_all and len(answers) >= top_k:
                break

        return {
            "query": query,
            "corrected_query": corrected,
            "search_query": search_q,
            "corrections": [{"from": a, "to": b} for a, b in fixes],
            "answers": [_answer_to_dict(a) for a in answers],
            "total": len(answers),
            "message": None if answers else "No confident answer in the archive.",
        }

    def debug(self, query: str, top_k: int = 10) -> dict:
        """Raw fused + rerank scores. Mirrors search() routing (no result floors)."""
        search_q = normalize_search_query(query) or query
        corrected, fixes = correct_query(
            search_q,
            self.sym,
            config.SPELL_MAX_EDIT,
            config.SPELL_MIN_FREQ,
            config.SPELL_MIN_FREQ_SHORT,
            config.SPELL_SHORT_MAX_LEN,
        )
        rerank_q = corrected or search_q
        dense_lists = [self.dense_search(q, config.DENSE_TOPK) for q in search_queries(query)]
        dense = (
            self._merge_ranked_lists(config.RRF_K, *dense_lists)
            if len(dense_lists) > 1
            else dense_lists[0]
        )
        bm25 = self.bm25_search(corrected, config.BM25_TOPK)
        keyword = self.keyword_search(corrected, config.BM25_TOPK)
        fused = self.rrf_fuse(
            self.rrf_fuse(dense, bm25, config.RRF_K),
            keyword,
            config.RRF_K,
        )
        reranked = self.rerank(rerank_q, fused, top_k)
        qualified = self._qualify_units(reranked)
        return {
            "query": query,
            "corrected_query": corrected,
            "search_query": search_q,
            "corrections": [{"from": a, "to": b} for a, b in fixes],
            "dense_ids": dense[:top_k],
            "bm25_ids": bm25[:top_k],
            "qualified_unit_ids": [d for d, _ in qualified],
            "reranked": [
                {"unit_id": d, "ce_prob": round(p, 4),
                 "would_return": any(d == qid for qid, _ in qualified),
                 "english": (self.by_id[d]["english_text"] or "")[:200]}
                for d, p in reranked
            ],
        }


def _answer_to_dict(a: Answer) -> dict:
    d = asdict(a)
    return d


_singleton: Optional[Retriever] = None


def get_retriever() -> Retriever:
    global _singleton
    if _singleton is None:
        _singleton = Retriever()
    return _singleton


def reset_retriever() -> None:
    """Drop cached retriever so the next query reloads vector_store artifacts."""
    global _singleton
    _singleton = None

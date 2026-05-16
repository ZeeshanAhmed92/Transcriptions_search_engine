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
    text: str
    score: float
    english_unit: str
    hindi_source: str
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
        with open(config.MANIFEST, encoding="utf-8") as f:
            self.manifest = json.load(f)

        if self.manifest["embedding_model"] != config.EMBEDDING_MODEL:
            raise RuntimeError(
                f"Embedding model mismatch: index built with "
                f"'{self.manifest['embedding_model']}' but config is "
                f"'{config.EMBEDDING_MODEL}'. Rebuild: python app.py build"
            )

        self.index = faiss.read_index(config.FAISS_INDEX)
        if self.index.d != self.manifest["embedding_dim"]:
            raise RuntimeError("FAISS dim != manifest dim - rebuild the index.")

        self.meta: List[dict] = []
        with open(config.META_STORE, encoding="utf-8") as f:
            for line in f:
                self.meta.append(json.loads(line))
        # FAISS row i  <->  meta[i]; index by unit db_id too.
        self.by_id: Dict[int, dict] = {m["db_id"]: m for m in self.meta}
        self.rowidx_by_id: Dict[int, int] = {m["db_id"]: i for i, m in enumerate(self.meta)}

        with open(config.BM25_STORE, "rb") as f:
            bm = pickle.load(f)
        self.bm25 = bm["bm25"]
        self.bm25_order: List[int] = bm["order"]

        self.sentences: Dict[int, List[dict]] = {}
        with open(config.SENTENCE_STORE, encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                self.sentences.setdefault(s["unit_id"], []).append(s)

        self.sym = load_symspell(config.SYMSPELL_DICT, config.SPELL_MAX_EDIT)
        log.info(f"Retriever ready: {len(self.meta)} units, "
                 f"{sum(len(v) for v in self.sentences.values())} sentences")

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            log.info(f"Loading reranker: {config.RERANKER_MODEL}")
            self._reranker = CrossEncoder(config.RERANKER_MODEL, device=config.device())
        return self._reranker

    def _ce_prob(self, pairs: List[Tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.array([])
        raw = np.asarray(self.reranker.predict(pairs), dtype="float32").reshape(-1)
        return _sigmoid(raw)

    # -------------------------------------------------------------- retrieve
    def dense_search(self, query: str, k: int) -> List[int]:
        qv = embed_query(query)
        scores, idx = self.index.search(qv, min(k, self.index.ntotal))
        return [self.meta[i]["db_id"] for i in idx[0] if i != -1]

    def bm25_search(self, query: str, k: int) -> List[int]:
        toks = tokenize_bm25(query)
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        top = np.argsort(scores)[::-1][:k]
        return [self.bm25_order[i] for i in top if scores[i] > 0]

    @staticmethod
    def rrf_fuse(dense: List[int], bm25: List[int], k: int) -> List[int]:
        fused: Dict[int, float] = {}
        for rank, did in enumerate(dense):
            fused[did] = fused.get(did, 0.0) + 1.0 / (k + rank + 1)
        for rank, did in enumerate(bm25):
            fused[did] = fused.get(did, 0.0) + 1.0 / (k + rank + 1)
        return [d for d, _ in sorted(fused.items(), key=lambda kv: -kv[1])]

    def rerank(self, query: str, unit_ids: List[int], keep: int) -> List[Tuple[int, float]]:
        pairs = [(query, self.by_id[d]["english_text"] or self.by_id[d]["hindi_text"])
                 for d in unit_ids]
        probs = self._ce_prob(pairs)
        ranked = sorted(zip(unit_ids, probs), key=lambda kv: -kv[1])
        return [(d, float(p)) for d, p in ranked[:keep]]

    # --------------------------------------------------------- span extract
    def _extract_span(self, query: str, unit_id: int) -> Optional[Tuple[str, float, int, int]]:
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
        if probs[best] < config.RERANK_SCORE_FLOOR:
            return None

        # Grow a contiguous span around the best sentence: add the stronger
        # neighbour while it clears the floor and we are under the cap.
        lo = hi = best
        while (hi - lo + 1) < config.EXTRACT_MAX_SENTENCES:
            left = probs[lo - 1] if lo - 1 >= 0 else -1.0
            right = probs[hi + 1] if hi + 1 < len(sents) else -1.0
            if max(left, right) < config.RERANK_SCORE_FLOOR:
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
        corrected, fixes = correct_query(query, self.sym, config.SPELL_MAX_EDIT)

        dense = self.dense_search(corrected, config.DENSE_TOPK)
        bm25 = self.bm25_search(corrected, config.BM25_TOPK)
        fused = self.rrf_fuse(dense, bm25, config.RRF_K)

        if not fused:
            return {"query": query, "corrected_query": corrected,
                    "corrections": fixes, "answers": [],
                    "message": "No matching content found."}

        reranked = self.rerank(corrected, fused[: max(20, config.RERANK_KEEP)],
                               config.RERANK_KEEP)

        answers: List[Answer] = []
        seen = set()
        for unit_id, _ in reranked:
            got = self._extract_span(corrected, unit_id)
            if not got:
                continue
            text, prob, cs, ce = got
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            m = self.by_id[unit_id]
            answers.append(Answer(
                text=text, score=round(prob, 4),
                english_unit=m["english_text"] or "",
                hindi_source=m["hindi_text"],
                citation=self._citation(unit_id, cs, ce),
            ))
            if len(answers) >= top_k:
                break

        return {
            "query": query,
            "corrected_query": corrected,
            "corrections": [{"from": a, "to": b} for a, b in fixes],
            "answers": [_answer_to_dict(a) for a in answers],
            "message": None if answers else "No confident answer in the archive.",
        }

    def debug(self, query: str, top_k: int = 10) -> dict:
        """Raw fused + rerank scores, no floor - for tuning."""
        corrected, fixes = correct_query(query, self.sym, config.SPELL_MAX_EDIT)
        dense = self.dense_search(corrected, config.DENSE_TOPK)
        bm25 = self.bm25_search(corrected, config.BM25_TOPK)
        fused = self.rrf_fuse(dense, bm25, config.RRF_K)
        reranked = self.rerank(corrected, fused[:20], top_k)
        return {
            "query": query, "corrected_query": corrected,
            "corrections": [{"from": a, "to": b} for a, b in fixes],
            "dense_ids": dense[:top_k], "bm25_ids": bm25[:top_k],
            "reranked": [
                {"unit_id": d, "ce_prob": round(p, 4),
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

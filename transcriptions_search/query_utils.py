"""
query_utils.py  -  Normalize user queries before retrieval.

Strips conversational filler so BM25, dense search, and the reranker see the
actual topic (e.g. "what do you get on mamta banerjee" -> "mamta banerjee").
Works on any corpus; no entity list required.
"""

import re
from typing import List, Tuple

# Leading filler phrases (news-room / chat style). Longest match first.
_LEADING_FILLERS: Tuple[str, ...] = (
    r"what do you get on",
    r"what do you get about",
    r"what do you get",
    r"do you get anything on",
    r"do you get anything about",
    r"do you have anything on",
    r"do you have anything about",
    r"anything on",
    r"anything about",
    r"can you tell me about",
    r"can you tell me",
    r"tell me about",
    r"tell me",
    r"i want to know about",
    r"i want to know",
    r"what about",
    r"search for",
    r"look for",
    r"find me",
    r"find",
    r"show me",
    r"give me",
    r"info on",
    r"information on",
    r"news on",
    r"news about",
    r"update on",
    r"updates on",
)

# Trailing noise
_TRAILING_FILLERS: Tuple[str, ...] = (
    r"please",
    r"thanks",
    r"thank you",
    r"\?",
)

_LEADING_RE = re.compile(
    r"^(" + "|".join(_LEADING_FILLERS) + r")\s+",
    re.IGNORECASE,
)
_TRAILING_RE = re.compile(
    r"\s+(" + "|".join(_TRAILING_FILLERS) + r")$",
    re.IGNORECASE,
)
_WS = re.compile(r"\s+")


def normalize_search_query(query: str) -> str:
    """
    Return a compact search string suitable for BM25 and reranking.
    The original query is still used for dense embedding (typo-tolerant).
    """
    q = (query or "").strip()
    if not q:
        return q

    prev = None
    while prev != q:
        prev = q
        q = _LEADING_RE.sub("", q).strip()
        q = _TRAILING_RE.sub("", q).strip()

    return _WS.sub(" ", q).strip()


def search_queries(query: str) -> List[str]:
    """
    Ordered unique queries to run retrieval against.
    [original, normalized] when they differ; else [original].
    """
    original = (query or "").strip()
    if not original:
        return []
    normalized = normalize_search_query(original)
    if normalized and normalized.lower() != original.lower():
        return [original, normalized]
    return [original]

"""
spell.py  -  SymSpell query correction.

The dictionary is built from the ENGLISH translated corpus (not a generic
English word list) so corrections favour terms that actually occur in this
news archive: names, places, domain words. This protects the BM25 branch;
BGE-m3 (subword) and the cross-encoder already tolerate typos on their own.
"""

import re
from collections import Counter
from typing import Dict, List, Tuple

from symspellpy import SymSpell, Verbosity

_WORD = re.compile(r"[A-Za-z][A-Za-z']+")
_TOKEN = re.compile(r"[A-Za-z']+|\d+|[^\sA-Za-z\d']+")


def build_frequency_dict(texts: List[str]) -> Dict[str, int]:
    """Token -> frequency over the English corpus (alpha words, len >= 2)."""
    counter: Counter = Counter()
    for t in texts:
        for w in _WORD.findall((t or "").lower()):
            if len(w) >= 2:
                counter[w] += 1
    return dict(counter)


def save_dict(freq: Dict[str, int], path: str) -> int:
    with open(path, "w", encoding="utf-8") as f:
        for term, count in sorted(freq.items(), key=lambda kv: -kv[1]):
            f.write(f"{term}\t{count}\n")
    return len(freq)


def _load_std_vocab() -> "frozenset[str]":
    """Return the standard-English word set from SymSpell's bundled dict."""
    import os, symspellpy as _sp_pkg
    std_dict = os.path.join(
        os.path.dirname(_sp_pkg.__file__), "frequency_dictionary_en_82_765.txt"
    )
    words: set = set()
    if os.path.isfile(std_dict):
        with open(std_dict, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if parts:
                    words.add(parts[0].lower())
    return frozenset(words)


_STD_VOCAB: "frozenset[str] | None" = None


def _std_vocab() -> "frozenset[str]":
    global _STD_VOCAB
    if _STD_VOCAB is None:
        _STD_VOCAB = _load_std_vocab()
    return _STD_VOCAB


def load_symspell(path: str, max_edit_distance: int = 2) -> SymSpell:
    sym = SymSpell(max_dictionary_edit_distance=max_edit_distance, prefix_length=7)
    sym.load_dictionary(path, term_index=0, count_index=1, separator="\t")
    return sym


def _min_freq_for_token(low: str, min_freq: int, min_freq_short: int, short_max_len: int) -> int:
    if len(low) <= short_max_len:
        return min_freq_short
    return min_freq


def correct_query(
    query: str,
    sym: SymSpell,
    max_edit_distance: int = 2,
    min_freq: int = 2,
    min_freq_short: int = 3,
    short_max_len: int = 5,
) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Token-wise spell correction. In-vocabulary words, numbers and punctuation
    are left untouched. Returns (corrected_query, [(original, fixed), ...]).

    min_freq: a suggested correction is only applied when the target word
    appears at least this many times in the corpus. This prevents ASR-noise
    words (freq 1-2) from acting as correction targets.
    """
    corrections: List[Tuple[str, str]] = []
    out_tokens: List[str] = []

    vocab = _std_vocab()
    for tok in _TOKEN.findall(query):
        low = tok.lower()
        if not low.isalpha() or len(low) < 3:
            out_tokens.append(tok)
            continue
        # In corpus -> keep as-is.
        exact = sym.lookup(low, Verbosity.TOP, max_edit_distance=0)
        if exact:
            out_tokens.append(tok)
            continue
        # Valid standard English word not in corpus -> keep, don't "correct" to
        # a corpus-specific term (e.g. "cricket" → "wicket").
        if low in vocab:
            out_tokens.append(tok)
            continue
        sug = sym.lookup(
            low, Verbosity.TOP, max_edit_distance=max_edit_distance,
            include_unknown=False, transfer_casing=False,
        )
        need = _min_freq_for_token(low, min_freq, min_freq_short, short_max_len)
        if (sug and sug[0].term != low and sug[0].distance > 0
                and sug[0].count >= need):
            fixed = sug[0].term
            out_tokens.append(fixed)
            corrections.append((tok, fixed))
        else:
            out_tokens.append(tok)

    rebuilt = " ".join(t for t in out_tokens if t.strip())
    rebuilt = re.sub(r"\s+([.,!?;:])", r"\1", rebuilt).strip()
    return rebuilt, corrections

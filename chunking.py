"""
chunking.py  -  Turn raw ASR segments into retrieval units, split English
units into sentences, and map offsets to absolute broadcast clock time.

The DB `content` column is a JSON array of ~30s ASR segments with ~5s overlap:
  [{"start": 0.0, "end": 30.0, "text": "<Hindi>"}, ...]
A retrieval *unit* merges WINDOW_SIZE consecutive segments (overlap healed).
Sentences are sub-units of a unit, used only at extraction time.
"""

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

# Devanagari combining vowel marks. ASR overlap often starts a segment with a
# dangling matra; stripping it before a join avoids garbled word fragments.
_MATRAS = set("ािीुूृॄेैोौॉॊंःँ्ॅॆॕ")

_RECORDED_FMT = "%Y%m%d %H%M"


@dataclass
class Unit:
    source_trans_id: int
    job_id: str
    channel: str
    filename: str
    date: str
    recorded_at: Optional[str]
    window_index: int
    start_sec: float
    end_sec: float
    hindi_text: str
    english_text: str = ""
    seg_span: Tuple[int, int] = field(default=(0, 0))


_BM25_TOK = re.compile(r"[a-z0-9]+")


def tokenize_bm25(text: str) -> List[str]:
    """Shared BM25 tokenizer - identical at build and query time."""
    return _BM25_TOK.findall((text or "").lower())


def parse_segments(content_json: Optional[str]) -> List[dict]:
    """Parse + sort ASR segments by start time, dropping empty text."""
    try:
        segs = json.loads(content_json or "[]")
    except (json.JSONDecodeError, TypeError):
        return []
    segs = [s for s in segs if str(s.get("text", "")).strip()]
    return sorted(segs, key=lambda s: float(s.get("start", 0)))


def heal_and_merge(texts: List[str]) -> str:
    """Concatenate segment texts, stripping a leading matra at each join."""
    result = ""
    for raw in texts:
        text = str(raw).strip()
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
    return re.sub(r"[ \t]+", " ", result).strip()


def build_units(
    segments: List[dict],
    row: dict,
    window: int,
    step: int,
    min_chars: int,
) -> List[Unit]:
    """Build overlapping retrieval units from one transcription's segments."""
    units: List[Unit] = []
    w_idx = 0
    for pos in range(0, len(segments), step):
        win = segments[pos : pos + window]
        if not win:
            continue
        merged = heal_and_merge([s.get("text", "") for s in win])
        if len(merged) < min_chars:
            continue
        units.append(
            Unit(
                source_trans_id=row["id"],
                job_id=row["job_id"],
                channel=row["channel"],
                filename=row["filename"],
                date=row["date"],
                recorded_at=row["recorded_at"],
                window_index=w_idx,
                start_sec=round(float(win[0].get("start", 0)), 2),
                end_sec=round(float(win[-1].get("end", 0)), 2),
                hindi_text=merged,
                seg_span=(pos, pos + len(win) - 1),
            )
        )
        w_idx += 1
    return units


# --------------------------------------------------------------------------- #
# Sentence splitting (English, post-translation)
# --------------------------------------------------------------------------- #

_SENT_END = re.compile(r"(?<=[.!?])\s+")
_MAX_SENT_CHARS = 320  # hard-split runaway sentences (ASR/MT lacks punctuation)


def split_sentences_en(text: str) -> List[Tuple[str, int, int]]:
    """
    Split English text into sentences. Returns [(sentence, char_start, char_end)]
    with offsets into `text` so a sentence's time can be estimated by position.
    """
    text = text.strip()
    if not text:
        return []

    spans: List[Tuple[int, int]] = []
    start = 0
    for m in _SENT_END.finditer(text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))

    out: List[Tuple[str, int, int]] = []
    for s, e in spans:
        seg = text[s:e].strip()
        if not seg:
            continue
        if len(seg) <= _MAX_SENT_CHARS:
            cs = text.find(seg, s)
            out.append((seg, cs, cs + len(seg)))
            continue
        # Long punctuation-free run: split on comma, else hard wrap.
        parts = [p.strip() for p in seg.split(",") if p.strip()]
        if len(parts) < 2:
            parts = [seg[i : i + _MAX_SENT_CHARS] for i in range(0, len(seg), _MAX_SENT_CHARS)]
        cursor = s
        for p in parts:
            cs = text.find(p, cursor)
            if cs < 0:
                continue
            out.append((p, cs, cs + len(p)))
            cursor = cs + len(p)
    return out


# --------------------------------------------------------------------------- #
# Broadcast time
# --------------------------------------------------------------------------- #

def broadcast_dt(recorded_at: Optional[str], offset_sec: float) -> Optional[datetime]:
    """recorded_at = 'YYYYMMDD HHMM' (file broadcast start) + offset seconds."""
    if not recorded_at:
        return None
    try:
        base = datetime.strptime(recorded_at.strip(), _RECORDED_FMT)
    except ValueError:
        return None
    return base + timedelta(seconds=max(0.0, offset_sec))


def broadcast_str(recorded_at: Optional[str], offset_sec: float) -> Optional[str]:
    dt = broadcast_dt(recorded_at, offset_sec)
    return dt.strftime("%Y-%m-%d %H:%M:%S") if dt else None


def fmt_offset(offset_sec: float) -> str:
    """Seconds -> HH:MM:SS offset within the source file."""
    s = int(round(max(0.0, offset_sec)))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def estimate_sentence_span(
    unit_start: float, unit_end: float, char_start: int, char_end: int, total_chars: int
) -> Tuple[float, float]:
    """
    ASR timestamps exist only per unit. Estimate a sentence's time by mapping
    its character position proportionally onto the unit's [start, end] window.
    """
    if total_chars <= 0 or unit_end <= unit_start:
        return unit_start, unit_end
    span = unit_end - unit_start
    est_s = unit_start + (char_start / total_chars) * span
    est_e = unit_start + (char_end / total_chars) * span
    return round(est_s, 2), round(est_e, 2)

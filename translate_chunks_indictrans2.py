import argparse
import os
import sqlite3
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
from dotenv import load_dotenv
from huggingface_hub import login, whoami
from huggingface_hub.errors import GatedRepoError
from IndicTransToolkit.processor import IndicProcessor
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

_SCRIPT_DIR = Path(__file__).resolve().parent


def _load_dotenv_files() -> None:
    """Load .env next to this script first, then CWD (later file can override)."""
    load_dotenv(_SCRIPT_DIR / ".env")
    load_dotenv()


def _resolve_hf_token(cli_token: Optional[str]) -> Optional[str]:
    raw = cli_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not raw:
        return None
    t = raw.strip().strip('"').strip("'")
    return t or None


def read_pending_rows(
    conn: sqlite3.Connection, limit: int, only_null: bool
) -> List[Tuple[int, str]]:
    where_clause = "translated_chunk_text IS NULL OR trim(translated_chunk_text) = ''"
    if not only_null:
        where_clause = "1=1"

    cursor = conn.execute(
        f"""
        SELECT id, chunk_text
        FROM transcription_chunks
        WHERE {where_clause}
          AND trim(chunk_text) <> ''
        ORDER BY id
        LIMIT ?
        """,
        (limit,),
    )
    return cursor.fetchall()


def batched(items: Sequence[Tuple[int, str]], batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def translate_batch(
    model,
    tokenizer,
    ip: IndicProcessor,
    device: str,
    texts: List[str],
    src_lang: str,
    tgt_lang: str,
    max_length: int,
    num_beams: int,
) -> List[str]:
    preprocessed = ip.preprocess_batch(
        texts,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
    )

    encoded = tokenizer(
        preprocessed,
        truncation=True,
        padding="longest",
        return_tensors="pt",
        return_attention_mask=True,
    ).to(device)

    with torch.no_grad():
        # IndicTrans2 remote modeling can crash with beam search + KV cache
        # (past_key_values None). use_cache=False avoids that.
        generated_tokens = model.generate(
            **encoded,
            use_cache=False,
            min_length=0,
            max_length=max_length,
            num_beams=num_beams,
            num_return_sequences=1,
        )

    decoded = tokenizer.batch_decode(
        generated_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )
    return ip.postprocess_batch(decoded, lang=tgt_lang)


def main():
    parser = argparse.ArgumentParser(
        description="Translate Hindi chunk_text to English using IndicTrans2."
    )
    parser.add_argument(
        "--db-path",
        default="transcriptions_chunks.db",
        help="Path to SQLite DB file.",
    )
    parser.add_argument(
        "--model-name",
        default="ai4bharat/indictrans2-indic-en-1B",
        help=(
            "Hugging Face model id. Use indic-en for Indic→English; "
            "en-indic for English→Indic."
        ),
    )
    parser.add_argument(
        "--src-lang",
        default="hin_Deva",
        help="Source language code for IndicTrans2.",
    )
    parser.add_argument(
        "--tgt-lang",
        default="eng_Latn",
        help="Target language code for IndicTrans2.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000000,
        help="Max rows to process in this run.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for generation.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="Max tokens for generation.",
    )
    parser.add_argument(
        "--num-beams",
        type=int,
        default=4,
        help="Beam size for generation.",
    )
    parser.add_argument(
        "--retranslate-all",
        action="store_true",
        help="If set, translate all rows even if translated text exists.",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help=(
            "Hugging Face access token for gated models. "
            "If omitted, uses HF_TOKEN or HUGGING_FACE_HUB_TOKEN "
            "(e.g. from .env next to this script or in the current directory)."
        ),
    )
    parser.add_argument(
        "--check-hf",
        action="store_true",
        help="Verify Hugging Face token and exit (prints your hub username if valid).",
    )
    args = parser.parse_args()
    _load_dotenv_files()

    hf_token = _resolve_hf_token(args.hf_token)

    if args.check_hf:
        if not hf_token:
            print(
                "No token: set HF_TOKEN in .env (project folder), export it, "
                "or pass --hf-token. See https://huggingface.co/settings/tokens",
                file=sys.stderr,
            )
            sys.exit(1)
        try:
            info = whoami(token=hf_token)
            name = info.get("name") or info.get("fullname") or info.get("email", "?")
            print(f"Hugging Face OK — logged in as: {name}")
        except Exception as e:
            print(f"Hugging Face token check failed: {e}", file=sys.stderr)
            sys.exit(1)
        sys.exit(0)

    if hf_token:
        login(token=hf_token, add_to_git_credential=False)
        print(f"Hugging Face: using token (length {len(hf_token)})")
        try:
            info = whoami(token=hf_token)
            hub_user = info.get("name") or info.get("fullname") or "?"
            print(
                f"Hugging Face: token is for hub user '{hub_user}' — "
                "this account must accept the model license on the model card."
            )
        except Exception as e:
            print(
                f"Hugging Face: could not verify token identity ({e}). "
                "If downloads fail, check the token at "
                "https://huggingface.co/settings/tokens",
                file=sys.stderr,
            )
    else:
        print(
            "Hugging Face: no HF_TOKEN / --hf-token — gated models may fail. "
            f"Put HF_TOKEN=... in {_SCRIPT_DIR / '.env'} or run: huggingface-cli login"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"Loading model on {device}: {args.model_name}")
    model_load_kw = dict(
        trust_remote_code=True,
        token=hf_token,
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, **model_load_kw)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            args.model_name,
            **model_load_kw,
            dtype=dtype,
        ).to(device)
    except (OSError, GatedRepoError) as e:
        if "gated" in str(e).lower() or isinstance(e, GatedRepoError):
            card = f"https://huggingface.co/{args.model_name}"
            print(
                "\nThis model is gated on Hugging Face. A token alone is not enough:\n"
                f"  1. Open {card}\n"
                "  2. Log in as the SAME account shown above (hub user for your token).\n"
                "  3. Accept the license / request access and wait if approval is required.\n"
                "  4. Re-run this script after access is granted.\n\n"
                f"Original error: {e}",
                file=sys.stderr,
            )
        raise
    model.eval()
    ip = IndicProcessor(inference=True)

    conn = sqlite3.connect(args.db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")

    rows = read_pending_rows(
        conn=conn,
        limit=args.limit,
        only_null=not args.retranslate_all,
    )
    total = len(rows)
    print(f"Rows selected for translation: {total}")
    if total == 0:
        conn.close()
        return

    processed = 0
    for batch in batched(rows, args.batch_size):
        ids = [row[0] for row in batch]
        texts = [row[1] for row in batch]

        translations = translate_batch(
            model=model,
            tokenizer=tokenizer,
            ip=ip,
            device=device,
            texts=texts,
            src_lang=args.src_lang,
            tgt_lang=args.tgt_lang,
            max_length=args.max_length,
            num_beams=args.num_beams,
        )

        conn.executemany(
            """
            UPDATE transcription_chunks
            SET translated_chunk_text = ?
            WHERE id = ?
            """,
            [(translations[i], ids[i]) for i in range(len(ids))],
        )
        conn.commit()

        processed += len(batch)
        print(f"Translated {processed}/{total}")

    conn.close()
    print("Translation completed.")


if __name__ == "__main__":
    main()

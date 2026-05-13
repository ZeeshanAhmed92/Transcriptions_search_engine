"""
translator.py  -  Hindi → English translation using AI4Bharat IndicTrans2.

Model options (set INDICTRANS_MODEL in config.py or env):
  ai4bharat/indictrans2-indic-en-dist-200M   ~200M params, ~800 MB, fast
  ai4bharat/indictrans2-indic-en-1B          ~1B params,  ~2 GB in fp16, best quality

Install:
    pip install IndicTransToolkit
    pip install flash-attn          (optional but recommended for RTX 3060)
    huggingface-cli login           (model is gated — accept terms at huggingface.co first)

HuggingFace model page (accept terms here before first use):
    https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M
    https://huggingface.co/ai4bharat/indictrans2-indic-en-1B
"""

import logging
from typing import List

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor

import config

log = logging.getLogger("translator")

# Language codes for IndicTrans2
SRC_LANG = "hin_Deva"   # Hindi in Devanagari script
TGT_LANG = "eng_Latn"   # English in Latin script

_tokenizer = None
_model     = None
_processor = None
_device    = None


def _load():
    global _tokenizer, _model, _processor, _device

    if _model is not None:
        return

    model_name = getattr(config, "INDICTRANS_MODEL",
                         "ai4bharat/indictrans2-indic-en-dist-200M")
    _device = "cuda" if torch.cuda.is_available() else "cpu"

    log.info(f"Loading IndicTrans2 model: {model_name}  (device={_device})")

    _tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True
    )
    _processor = IndicProcessor(inference=True)

    # Use flash_attention_2 if installed (faster on RTX 3060)
    # Falls back gracefully if not available
    load_kwargs = dict(
        trust_remote_code=True,
        torch_dtype=torch.float16 if _device == "cuda" else torch.float32,
    )
    try:
        import flash_attn  # noqa
        load_kwargs["attn_implementation"] = "flash_attention_2"
        log.info("flash_attn found — using FlashAttention-2")
    except ImportError:
        log.info("flash_attn not installed — using standard attention "
                 "(install with: pip install flash-attn)")

    _model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **load_kwargs).to(_device)
    _model.eval()
    log.info(f"IndicTrans2 loaded on {_device}")


def release() -> None:
    """Unload the translation model from GPU and free VRAM."""
    global _tokenizer, _model, _processor, _device
    import gc
    if _model is not None:
        _model.cpu()
        del _model
        _model = None
    _tokenizer = None
    _processor = None
    _device    = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    log.info("IndicTrans2 released from GPU")


def translate_batch(hindi_texts: List[str], batch_size: int = 16) -> List[str]:
    """
    Translate a list of Hindi strings to English using IndicTrans2.

    Uses the exact pipeline from the official AI4Bharat HuggingFace model card:
      1. ip.preprocess_batch()   - script normalisation, tokeniser prep
      2. tokenizer()             - encode to input IDs
      3. model.generate()        - beam search translation
      4. tokenizer.batch_decode() - decode output IDs
      5. ip.postprocess_batch()  - entity replacement, cleanup

    Args:
        hindi_texts: list of Hindi strings (ASR transcript super-chunks)
        batch_size:  reduce if GPU OOM; 16 is safe on RTX 3060 12GB

    Returns:
        list of English strings, same length as input
    """
    _load()

    all_translations: List[str] = []
    total = len(hindi_texts)

    for i in range(0, total, batch_size):
        batch = hindi_texts[i : i + batch_size]

        # Step 1: IndicTrans2 preprocessing (script normalisation etc.)
        preprocessed = _processor.preprocess_batch(
            batch, src_lang=SRC_LANG, tgt_lang=TGT_LANG
        )

        # Step 2: Tokenise
        inputs = _tokenizer(
            preprocessed,
            truncation=True,
            padding="longest",
            return_tensors="pt",
            return_attention_mask=True,
            max_length=256,
        ).to(_device)

        # Step 3: Generate translations
        with torch.no_grad():
            generated_tokens = _model.generate(
                **inputs,
                use_cache=True,
                min_length=0,
                max_length=256,
                num_beams=5,
                num_return_sequences=1,
            )

        # Step 4: Decode
        decoded = _tokenizer.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        # Step 5: IndicTrans2 postprocessing (entity replacement, cleanup)
        translations = _processor.postprocess_batch(decoded, lang=TGT_LANG)

        all_translations.extend(translations)

        done = min(i + batch_size, total)
        log.info(f"  Translated {done}/{total}")

    return all_translations
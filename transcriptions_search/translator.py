"""
translator.py  -  Hindi -> English translation using AI4Bharat IndicTrans2.

Model options (config.INDICTRANS_MODEL):
  ai4bharat/indictrans2-indic-en-1B          ~2 GB fp16, best quality (GPU)
  ai4bharat/indictrans2-indic-en-dist-200M   ~800 MB, fast CPU fallback

The gated model requires `huggingface-cli login` (or HF_TOKEN in .env) and
accepting terms on the model page once.
"""

import logging
import sys
import types
from typing import List

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def _install_onnx_shim() -> None:
    """
    IndicTrans2's remote code does `from transformers.onnx import ...` at module
    top level. transformers >=5 removed that module, but the imported symbols
    are only used by ONNX export code paths that inference never touches.
    Register a minimal stub so the model definition imports cleanly. This is
    scoped to this process and does not affect other transformers usage.
    """
    import importlib.util
    if importlib.util.find_spec("transformers.onnx") is not None:
        return
    if "transformers.onnx" in sys.modules:
        return

    onnx_mod = types.ModuleType("transformers.onnx")
    utils_mod = types.ModuleType("transformers.onnx.utils")

    class OnnxConfig:  # noqa: D401 - stub; real ONNX export is never used
        default_fixed_batch = 2
        default_fixed_sequence = 8

    class OnnxConfigWithPast(OnnxConfig):
        pass

    class OnnxSeq2SeqConfigWithPast(OnnxConfigWithPast):
        pass

    def compute_effective_axis_dimension(dimension, fixed_dimension, num_token_to_add=0):
        if dimension <= 0:
            dimension = fixed_dimension
        return dimension - num_token_to_add

    onnx_mod.OnnxConfig = OnnxConfig
    onnx_mod.OnnxConfigWithPast = OnnxConfigWithPast
    onnx_mod.OnnxSeq2SeqConfigWithPast = OnnxSeq2SeqConfigWithPast
    onnx_mod.utils = utils_mod
    utils_mod.compute_effective_axis_dimension = compute_effective_axis_dimension

    sys.modules["transformers.onnx"] = onnx_mod
    sys.modules["transformers.onnx.utils"] = utils_mod

try:  # IndicTransToolkit moved the processor module across versions
    from IndicTransToolkit.processor import IndicProcessor
except ImportError:  # pragma: no cover
    from IndicTransToolkit import IndicProcessor

from . import config

log = logging.getLogger("translator")

SRC_LANG = "hin_Deva"   # Hindi, Devanagari
TGT_LANG = "eng_Latn"   # English, Latin

_tokenizer = None
_model     = None
_processor = None
_device    = None


def _load():
    global _tokenizer, _model, _processor, _device
    if _model is not None:
        return

    _install_onnx_shim()
    model_name = config.INDICTRANS_MODEL
    _device = config.device()
    log.info(f"Loading IndicTrans2: {model_name}  (device={_device})")

    _tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    _processor = IndicProcessor(inference=True)

    load_kwargs = dict(
        trust_remote_code=True,
        torch_dtype=torch.float16 if _device == "cuda" else torch.float32,
    )
    try:
        import flash_attn  # noqa: F401
        load_kwargs["attn_implementation"] = "flash_attention_2"
        log.info("flash_attn found - using FlashAttention-2")
    except ImportError:
        log.info("flash_attn not installed - using standard attention")

    _model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **load_kwargs).to(_device)
    _model.eval()
    log.info(f"IndicTrans2 loaded on {_device}")


def release() -> None:
    """Unload the translation model and free VRAM before the embedder loads."""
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
    log.info("IndicTrans2 released")


def translate_batch(hindi_texts: List[str], batch_size: int = 16) -> List[str]:
    """
    Translate Hindi strings to English using the official IndicTrans2 pipeline:
    preprocess_batch -> tokenize -> generate (beam search) -> decode -> postprocess.
    Returns a list of English strings, same length as input.
    """
    _load()
    if _device == "cpu":
        batch_size = min(batch_size, 8)

    out: List[str] = []
    total = len(hindi_texts)
    for i in range(0, total, batch_size):
        batch = hindi_texts[i : i + batch_size]

        pre = _processor.preprocess_batch(batch, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
        inputs = _tokenizer(
            pre,
            truncation=True,
            padding="longest",
            return_tensors="pt",
            return_attention_mask=True,
            max_length=256,
        ).to(_device)

        with torch.no_grad():
            gen = _model.generate(
                **inputs,
                use_cache=True,
                min_length=0,
                max_length=256,
                num_beams=5,
                num_return_sequences=1,
            )

        decoded = _tokenizer.batch_decode(
            gen, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        out.extend(_processor.postprocess_batch(decoded, lang=TGT_LANG))
        log.info(f"  translated {min(i + batch_size, total)}/{total}")

    return out

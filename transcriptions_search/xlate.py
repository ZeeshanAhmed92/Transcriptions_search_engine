"""
xlate.py  -  Orchestrates Hindi->English translation in an isolated venv.

IndicTrans2's remote model code is incompatible with the main env's
transformers>=5. ensure_env() builds a small dedicated venv (sharing the base
env's heavy torch via --system-site-packages) with a pinned old transformers
stack; translate() runs translate_worker inside it as a subprocess. The
main/query process never imports transformers-for-translation.
"""

import json
import logging
import os
import subprocess
import sys
import tempfile
from typing import List

from . import config

log = logging.getLogger("xlate")

_MARKER = os.path.join(config.TRANSLATE_VENV_DIR, ".provisioned")


def env_ready() -> bool:
    return os.path.isfile(config.TRANSLATE_PYTHON) and os.path.isfile(_MARKER)


def ensure_env() -> None:
    """Idempotently create + provision the translation venv."""
    if env_ready():
        log.info(f"Translation venv ready: {config.TRANSLATE_VENV_DIR}")
        return

    if not os.path.isfile(config.TRANSLATE_PYTHON):
        log.info(f"Creating translation venv: {config.TRANSLATE_VENV_DIR} "
                 f"(--system-site-packages, reuses base torch)")
        subprocess.run(
            [sys.executable, "-m", "venv", "--system-site-packages",
             config.TRANSLATE_VENV_DIR],
            check=True,
        )

    pip = [config.TRANSLATE_PYTHON, "-m", "pip", "install", "--no-input"]
    log.info("Upgrading pip in translation venv ...")
    subprocess.run(pip + ["--quiet", "--upgrade", "pip"], check=True)
    log.info(f"Installing pinned translation stack: {' '.join(config.TRANSLATE_PINS)}")
    subprocess.run(pip + config.TRANSLATE_PINS, check=True)
    # IndicTransToolkit's import pulls transformers; install it into the venv so
    # it binds to the pinned version rather than the base one.
    subprocess.run(pip + ["--quiet", "IndicTransToolkit"], check=True)

    with open(_MARKER, "w", encoding="utf-8") as f:
        f.write(" ".join(config.TRANSLATE_PINS) + "\n")
    log.info("Translation venv provisioned")


def _worker_env() -> dict:
    sub_env = dict(os.environ)
    sub_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    root = str(config.PROJECT_ROOT)
    existing = sub_env.get("PYTHONPATH", "")
    sub_env["PYTHONPATH"] = f"{root}{os.pathsep}{existing}" if existing else root
    return sub_env


def translate(hindi_texts: List[str], batch_size: int = None) -> List[str]:
    """Translate Hindi -> English via the isolated venv subprocess."""
    if not hindi_texts:
        return []
    if batch_size is None:
        batch_size = config.TRANSLATE_BATCH
    ensure_env()

    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False, encoding="utf-8"
    ) as fin:
        json.dump(hindi_texts, fin, ensure_ascii=False)
        in_path = fin.name
    out_path = in_path + ".out"

    try:
        log.info(f"Translating {len(hindi_texts)} texts via {config.TRANSLATE_PYTHON} "
                 f"(batch={batch_size})")
        subprocess.run(
            [config.TRANSLATE_PYTHON, "-m", "transcriptions_search.translate_worker",
             in_path, out_path, str(batch_size)],
            check=True,
            cwd=str(config.PROJECT_ROOT),
            env=_worker_env(),
        )
        with open(out_path, encoding="utf-8") as f:
            english = json.load(f)
    finally:
        for p in (in_path, out_path):
            try:
                os.remove(p)
            except OSError:
                pass

    if len(english) != len(hindi_texts):
        raise RuntimeError(
            f"translation mismatch: {len(hindi_texts)} in, {len(english)} out"
        )
    return english

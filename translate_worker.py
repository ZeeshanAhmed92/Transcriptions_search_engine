"""
translate_worker.py  -  Hindi -> English translation worker.

Runs INSIDE the isolated translation venv (pinned old transformers stack that
is compatible with IndicTrans2's remote model code). Invoked as a subprocess
by xlate.py; never imported by the main/query process.

Usage:
    python translate_worker.py <input.json> <output.json> [batch_size]

input.json  : JSON list of Hindi strings
output.json : JSON list of English strings (same length/order)
"""

import json
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s  worker  %(message)s")


def main() -> int:
    in_path, out_path = sys.argv[1], sys.argv[2]
    batch_size = int(sys.argv[3]) if len(sys.argv) > 3 else 16

    with open(in_path, encoding="utf-8") as f:
        hindi = json.load(f)

    import translator  # imports transformers from THIS venv

    english = translator.translate_batch(hindi, batch_size=batch_size)
    translator.release()

    if len(english) != len(hindi):
        raise RuntimeError(
            f"translation count mismatch: {len(hindi)} in, {len(english)} out"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(english, f, ensure_ascii=False)
    logging.info(f"translated {len(english)} texts -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
app.py  -  CLI and Flask server entry point.

CLI
  python app.py build-chunks
  python app.py build-vector-store
  python app.py build
  python app.py query "your question"
  python app.py serve

API endpoints live in transcriptions_search/routes.py (see GUIDE.md).
"""

import os
# Must be set before torch initialises the CUDA allocator.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from transcriptions_search import config
from transcriptions_search.pipeline import run, run_chunks, run_vector_store
from transcriptions_search.retriever import get_retriever, reset_retriever
from transcriptions_search.routes import create_app

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger("app")


def _print_human(res: dict) -> None:
    print(f"\nQuery     : {res['query']}")
    if res.get("corrections"):
        fixes = ", ".join(f"{c['from']}->{c['to']}" for c in res["corrections"])
        print(f"Corrected : {res['corrected_query']}   [{fixes}]")
    if not res.get("answers"):
        print(f"\n  {res.get('message') or 'No answer.'}\n")
        return
    for i, a in enumerate(res["answers"], 1):
        c = a["citation"]
        print(f"\n--- Result {i}  (relevance {a['score']:.2f}) ---")
        print(f"  EN: {a['english_text']}")
        print(f"  HI: {a['hindi_text']}")
        print(f"  Channel  : {c['channel']}")
        print(f"  File     : {c['filename']}")
        print(f"  Aired at : {c['est_broadcast_time']}  "
              f"(offset {c['offset_in_file']})")
        print(f"  Window   : {c['broadcast_window_start']} -> "
              f"{c['broadcast_window_end']}")
    print()


def cmd_build_chunks() -> int:
    print(json.dumps(run_chunks(), indent=2))
    return 0


def cmd_build_vector_store() -> int:
    res = run_vector_store()
    reset_retriever()
    print(json.dumps(res, indent=2))
    return 0


def cmd_build() -> int:
    res = run()
    reset_retriever()
    print(json.dumps(res, indent=2))
    return 0


def cmd_query(args) -> int:
    res = get_retriever().search(args.text, top_k=args.top_k)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        _print_human(res)
    return 0


def cmd_serve() -> int:
    flask_app = create_app()
    log.info(f"Serving on http://0.0.0.0:{config.PORT}")
    flask_app.run(host="0.0.0.0", port=config.PORT)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Hindi-news RAG search")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build-chunks", help="create chunks.db from transcriptions.db")
    sub.add_parser("build-vector-store", help="build vector_store/ from chunks.db")
    sub.add_parser("build", help="run both build steps")

    q = sub.add_parser("query", help="search the archive")
    q.add_argument("text", help="English question")
    q.add_argument("--json", action="store_true", help="JSON output")
    q.add_argument("--top-k", type=int, default=5, dest="top_k",
                   help="Max results (0 = all segments above relevance floor)")

    sub.add_parser("serve", help="start the Flask API")

    args = p.parse_args()
    if args.cmd == "build-chunks":
        return cmd_build_chunks()
    if args.cmd == "build-vector-store":
        return cmd_build_vector_store()
    if args.cmd == "build":
        return cmd_build()
    if args.cmd == "query":
        return cmd_query(args)
    if args.cmd == "serve":
        return cmd_serve()
    return 1


if __name__ == "__main__":
    sys.exit(main())

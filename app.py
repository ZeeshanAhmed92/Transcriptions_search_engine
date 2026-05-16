"""
app.py  -  CLI + Flask API for the Hindi-news RAG search system.

CLI
  python app.py build                         build all artifacts
  python app.py query "your question"         pretty-printed answer + citation
  python app.py query --json "..."            machine-readable JSON
  python app.py query --top-k 3 "..."         return up to N spans
  python app.py serve                         start the Flask API

API
  POST /build                 -> run the pipeline
  POST /search {"query": ...} -> precise spans + citations
  POST /debug  {"query": ...} -> raw fused/rerank scores (no floor)
  GET  /health                -> status + model names
"""

import argparse
import json
import logging
import sys

import config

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
        print(f"  {a['text']}")
        print(f"  Channel  : {c['channel']}")
        print(f"  File     : {c['filename']}")
        print(f"  Aired at : {c['est_broadcast_time']}  "
              f"(file offset {c['offset_in_file']})")
        print(f"  Window   : {c['broadcast_window_start']} -> "
              f"{c['broadcast_window_end']}  "
              f"[{c['window_start_sec']}s-{c['window_end_sec']}s]")
    print()


def cmd_build() -> int:
    from pipeline import run
    res = run()
    print(json.dumps(res, indent=2))
    return 0


def cmd_query(args) -> int:
    from retriever import get_retriever
    res = get_retriever().search(args.text, top_k=args.top_k)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        _print_human(res)
    return 0


def cmd_serve() -> int:
    from flask import Flask, jsonify, request

    app = Flask(__name__)

    @app.get("/health")
    def health():
        try:
            from retriever import get_retriever
            r = get_retriever()
            return jsonify({"status": "ok", "units": len(r.meta),
                            "manifest": r.manifest})
        except Exception as e:  # noqa: BLE001
            return jsonify({"status": "not_built", "error": str(e)}), 503

    @app.post("/build")
    def build():
        from pipeline import run
        return jsonify(run())

    @app.post("/search")
    def search():
        body = request.get_json(force=True, silent=True) or {}
        q = (body.get("query") or "").strip()
        if not q:
            return jsonify({"error": "missing 'query'"}), 400
        from retriever import get_retriever
        return jsonify(get_retriever().search(q, top_k=int(body.get("top_k", 5))))

    @app.post("/debug")
    def debug():
        body = request.get_json(force=True, silent=True) or {}
        q = (body.get("query") or "").strip()
        if not q:
            return jsonify({"error": "missing 'query'"}), 400
        from retriever import get_retriever
        return jsonify(get_retriever().debug(q, top_k=int(body.get("top_k", 10))))

    log.info(f"Serving on http://0.0.0.0:{config.PORT}")
    app.run(host="0.0.0.0", port=config.PORT)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Hindi-news RAG search")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build", help="build all retrieval artifacts")

    q = sub.add_parser("query", help="search the archive")
    q.add_argument("text", help="English question")
    q.add_argument("--json", action="store_true", help="JSON output")
    q.add_argument("--top-k", type=int, default=5, dest="top_k")

    sub.add_parser("serve", help="start the Flask API")

    args = p.parse_args()
    if args.cmd == "build":
        return cmd_build()
    if args.cmd == "query":
        return cmd_query(args)
    if args.cmd == "serve":
        return cmd_serve()
    return 1


if __name__ == "__main__":
    sys.exit(main())

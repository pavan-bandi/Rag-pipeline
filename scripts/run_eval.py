"""Offline RAG-triad eval. Usage:

    python -m scripts.run_eval data/eval.jsonl
"""
from __future__ import annotations

import argparse
import json

from rag.eval.triad_eval import run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", help="Path to eval JSONL.")
    ap.add_argument("--suite", default="default")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    metrics = run(args.jsonl, suite=args.suite, limit=args.limit)
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()

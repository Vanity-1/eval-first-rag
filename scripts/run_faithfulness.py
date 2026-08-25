#!/usr/bin/env python3
"""
Faithfulness (groundedness) evaluation for the generation side of RAG.

Reads stored retrieval results (rrf context by default), generates an answer
with the local LLM, and judges whether it is supported by the context. Results
are cached to disk, so re-runs are free and reproducible.

Usage: python scripts/run_faithfulness.py [--limit N] [--strategy rrf]
"""
import argparse
import asyncio
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("OLLAMA_EMBED_MODEL", "nomic-embed-text")

import config                           # noqa: E402
from src import eval_set, faithfulness  # noqa: E402
from src.ollama import generate          # noqa: E402


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--strategy", default="rrf")
    args = ap.parse_args()

    results = json.load(open(config.OUTPUT_DIR / "results" / "retrieval_results.json", encoding="utf-8"))
    cases = eval_set.from_file()
    order = sorted(cases, key=lambda c: (c["level"], c["id"]))
    samples = order[: args.limit]

    out = []
    from collections import Counter
    labels = Counter()
    for case in samples:
        docs = results[case["id"]].get(args.strategy, [])[:5]
        prompt = faithfulness.answer_prompt(case["query"], docs)
        answer = (await asyncio.to_thread(generate, prompt)).strip()
        label = faithfulness.judge(case["query"], docs, answer)
        labels[label] += 1
        out.append({"id": case["id"], "query": case["query"],
                    "answer": answer, "label": label})
        print(f"[{case['id']}] {label:<10} | {case['query'][:40]}")

    n = len(out)
    print(f"\ngroundedness distribution ({args.strategy} context, n={n}):")
    for lab in ("grounded", "partially", "ungrounded"):
        print(f"  {lab:<10} {labels[lab]:3d}  {labels[lab]/n*100:.0f}%")

    payload = {"strategy": args.strategy, "n": n, "distribution": dict(labels), "cases": out}
    outfile = config.OUTPUT_DIR / "faithfulness.json"
    outfile.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {outfile}")


if __name__ == "__main__":
    asyncio.run(main())
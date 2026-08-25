#!/usr/bin/env python3
"""
Failure-pattern report.

Reads the stored retrieval results and writes outputs/failures.md — a deep list
of every recall failure (gold not recovered), grouped by suggested fix, so the
"what to do next" story is concrete, not hand-wavy.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("OLLAMA_EMBED_MODEL", "nomic-embed-text")

import config                            # noqa: E402
from src import audit, eval_set          # noqa: E402


def main():
    try:
        results = json.load(open(config.OUTPUT_DIR / "results" / "retrieval_results.json", encoding="utf-8"))
    except FileNotFoundError:
        print("no stored results; run scripts/run_benchmark.py first")
        return
    cases = eval_set.from_file()
    case_by_id = {c["id"]: c for c in cases}
    audits = audit.build_audit(results, cases)

    lines = ["# Failure-pattern report\n"]
    for strat in ("single", "plain", "rrf"):
        lines.append(f"\n## {strat} — recall failures\n")
        rows = []
        for qid, docs in results.items():
            case = case_by_id[qid]
            if audit.diagnose(docs.get(strat, []), case) != "recall_failure":
                continue
            rows.append((case, docs[strat]))
        rows.sort(key=lambda t: (t[0]["level"], t[0]["id"]))
        if not rows:
            lines.append("None.")
            continue
        for case, docs in rows:
            lines.append(f"- **[{case['id']}]** `{case['query']}` "
                         f"({case['level']}/{case['type']}, mode="
                         f"{'product' if case['gold']['mode']=='product_id' else 'terms'})")
            lines.append(f"  - gold ids: {case['gold'].get('ids', case['gold'].get('terms'))}")
            top = [d.get("text", "")[:95] for d in docs[:3]]
            for t in top:
                lines.append(f"  - top: `{t}`")
            lines.append(f"  - → {audit._suggest(case)}")
        lines.append("")

    # agency summary
    flags = audits["flagged"]
    lines.append("\n## Lever summary\n")
    lines.append(f"- RRF rescues {len(flags['rrf_rescues'])} queries the plain mode loses.")
    lines.append(f"- {len(flags['rrf_loses'])} queries RRF regresses (plain wins).")
    lines.append(f"- {len(flags['both_fail'])} queries fail under BOTH → those are "
                 "the retrieval-level gaps to fix (embedding/chunk/synonym), not fusion.")

    out = config.OUTPUT_DIR / "failures.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
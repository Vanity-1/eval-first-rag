"""
Failure attribution (audit) for retrieval misses.

Instead of a single "accuracy" number, split every miss into a diagnosable
bucket and surface the concrete lever that would fix it:

  recall_failure  : the gold doc is not in top-k at all → topic/mode-level
                    retrieval is wrong (embedding, chunking, synonym coverage).
  ranking_failure : the gold doc IS present but ranked deeper than top-1 →
                    the fusion/ordering is pushing it down (RRF helps here).

Also reports the plain→RRF delta: how many queries RRf rescues vs loses, which
is the money chart for the bench.
"""
import config
from src import eval_set


def _mode(case):
    return "cross" if case["gold"]["mode"] == "cross" else (
        "KIR" if case["gold"]["mode"] == "product_id" else "terms")


def _cross_cover_first(docs, case):
    """smallest k whose prefix covers every needed source; None if never."""
    sources = list(case["gold"]["need"])
    for i in range(1, len(docs) + 1):
        covered = {s: 0 for s in sources}
        for d in docs[:i]:
            c = d.get("collection")
            if c in covered and eval_set.is_relevant(d, case["gold"]):
                covered[c] = 1
        if all(covered.values()):
            return i
    return None


def diagnose(docs, case, ks=config.REPORT_K_VALUES):
    gold = case["gold"]
    if gold["mode"] == "cross":
        first = _cross_cover_first(docs, case)
        if first is None:
            return "recall_failure"
        return "hit" if first <= max(ks) else "ranking_failure"
    rel = [1 if eval_set.is_relevant(d, case["gold"]) else 0 for d in docs]
    k = max(ks)
    hit = sum(rel[:k]) > 0
    if not hit:
        return "recall_failure"
    first = next(i for i, r in enumerate(rel) if r)
    return "ranking_failure" if first > 0 else "hit"


def _suggest(case) -> str:
    gold = case["gold"]
    if gold["mode"] == "product_id":
        return "embedding can't map phrasing→product; try query rewrite / more index chunks."
    if gold["mode"] == "cross":
        return "multi-source coverage required; ensure the needed collection is actually retrieved " \
               "(check fusion + source weighting)."
    if "policies" in case["collections"]:
        return "policy terms too sparse; add policy-styled paraphrase to eval set or index."
    return "terms not covered by any chunk; broaden chunk granularity."


def build_audit(results: dict, cases: list[dict]):
    case_by_id = {c["id"]: c for c in cases}
    stats = {s: {"total": 0, "recall_failure": 0, "ranking_failure": 0, "hit": 0}
             for s in ("single", "plain", "rrf")}
    flagged = {"rrf_rescues": [], "rrf_loses": [], "both_fail": []}
    for qid, strat_docs in results.items():
        case = case_by_id[qid]
        per_strat = {s: diagnose(docs, case) for s, docs in strat_docs.items()}
        for s, diag in per_strat.items():
            stats[s]["total"] += 1
            stats[s][diag] += 1
        # plain→rrf delta over multi-source-relevant queries
        if "plain" not in per_strat or "rrf" not in per_strat:
            continue
        p, r = per_strat["plain"], per_strat["rrf"]
        entry = {"id": qid, "query": case["query"], "mode": _mode(case),
                 "level": case["level"], "type": case["type"]}
        if p == "recall_failure" and r == "hit":
            flagged["rrf_rescues"].append(entry)
        elif p == "hit" and r == "recall_failure":
            flagged["rrf_loses"].append(entry)
        # genuine retrieval gap: neither fusion nor ordering can fix it
        if r == "recall_failure" and p == "recall_failure":
            flagged["both_fail"].append({**entry, "diag": "recall_failure",
                                         "suggest": _suggest(case)})
    return {"stats": stats, "flagged": flagged}


def top_misses(results: dict, cases: list[dict], *, prefer: str = "rrf", limit: int = 12):
    """Top recall-failure examples for a strategy, with retrieved snippets."""
    case_by_id = {c["id"]: c for c in cases}
    misses = []
    for qid, strat_docs in results.items():
        case = case_by_id[qid]
        if prefer not in strat_docs:
            continue
        if diagnose(strat_docs[prefer], case) != "recall_failure":
            continue
        misses.append((case, strat_docs[prefer]))
    # bigger n_docs preference is noise; sort by level to keep it deterministic
    misses.sort(key=lambda t: (t[0]["level"], t[0]["id"]))
    out = []
    for case, docs in misses[:limit]:
        out.append({
            "id": case["id"], "query": case["query"], "level": case["level"],
            "type": case["type"], "gold": case["gold"],
            "top": [d.get("text", "")[:90] for d in docs[:3]],
        })
    return out
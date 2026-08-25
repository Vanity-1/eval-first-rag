"""
Ranking-quality metrics for a retrieval benchmark.

Per query we keep a flat list of docs in final order (top 1 is best). Relevance
is 0/1 per doc (from eval_set.is_relevant). Reported for every strategy:
  - hit@k       : any relevant in top-k            (bool → averaged)
  - recall@k    : |relevant ∩ top-k| / |relevant|  (1 for single-gold KIR)
  - precision@k : |relevant ∩ top-k| / k
  - MRR         : 1 / first relevant rank (0 if none)
  - nDCG@k      : DCG / ideal DCG (binary relevance)
"""
import math

import config
from src import eval_set, store


def _collection_texts(col):
    return store.load().get(col, {}).get("docs", [])


def _total_relevant(case, collections) -> int:
    gold = case["gold"]
    if gold["mode"] == "product_id":
        return len(gold["ids"])
    n = 0
    for col in collections:
        for text in _collection_texts(col):
            low = text.lower()
            n += any(t in low for t in gold["terms"])
    return max(n, 1)


def rel_list(docs, case) -> list[int]:
    gold = case["gold"]
    return [1 if eval_set.is_relevant(d, gold) else 0 for d in docs]


def per_query(docs, case, collections, ks=config.REPORT_K_VALUES):
    rel = rel_list(docs, case)
    gold = case["gold"]
    if gold["mode"] == "cross":
        return _cross(docs, rel, gold, ks)
    total_rel = _total_relevant(case, collections)
    out = {"n_docs": len(docs), "rel_in_return": sum(rel)}
    for k in ks:
        pref = rel[:k]
        out[f"hit@{k}"] = 1 if sum(pref) else 0
        out[f"recall@{k}"] = sum(pref) / total_rel
        out[f"precision@{k}"] = (sum(pref) / k) if k else 0.0
    first = next((i + 1 for i, r in enumerate(rel) if r), None)
    out["mrr"] = (1.0 / first) if first else 0.0
    k = max(ks)
    dcg = sum((r / math.log2(i + 2)) for i, r in enumerate(rel[:k]))
    ideal = sum((1.0 / math.log2(i + 2)) for i in range(min(k, total_rel)))
    out[f"ndcg@{k}"] = (dcg / ideal) if ideal else 0.0
    out["first_rel_rank"] = first or 0
    return out


def _cross(docs, rel, gold, ks):
    """cross-source: a query is 'hit' only when EVERY needed source is covered."""
    sources = list(gold["need"])
    out = {"n_docs": len(docs), "rel_in_return": sum(rel)}
    for kk in ks:
        covered = {s: 0 for s in sources}
        for d, r in zip(docs[:kk], rel[:kk]):
            c = d.get("collection")
            if c in covered and r:
                covered[c] = 1
        out[f"hit@{kk}"] = 1 if all(covered.values()) else 0
        out[f"recall@{kk}"] = sum(covered.values()) / len(sources)
        out[f"precision@{kk}"] = (sum(rel[:kk]) / kk) if kk else 0.0
    first = None
    for i in range(1, len(rel) + 1):
        cov = {s: 0 for s in sources}
        for d, r in zip(docs[:i], rel[:i]):
            c = d.get("collection")
            if c in cov and r:
                cov[c] = 1
        if all(cov.values()):
            first = i
            break
    out["mrr"] = (1.0 / first) if first else 0.0
    k = max(ks)
    dcg = sum((r / math.log2(i + 2)) for i, r in enumerate(rel[:k]))
    ideal = sum((1.0 / math.log2(i + 2)) for i in range(min(k, sum(rel))))
    out[f"ndcg@{k}"] = (dcg / ideal) if ideal else 0.0
    out["first_rel_rank"] = first or 0
    return out


class Benchmark:
    def __init__(self, eval_set_file=None):
        self.cases = eval_set.from_file()
        # store collections for relevant-count computation
        self._colset = {}

    def evaluate(self, results: dict) -> dict:
        """results: {query_id: {strategy: [docs]}} → summary + per-query."""
        case_by_id = {c["id"]: c for c in self.cases}
        summary = {}
        per_query_rows = {}
        for qid, strategy_docs in results.items():
            case = case_by_id[qid]
            for strat, docs in strategy_docs.items():
                q = per_query(docs, case, case["collections"])
                per_query_rows.setdefault(strat, {})[qid] = q
        for strat, rows in per_query_rows.items():
            summary[strat] = self._aggregate(rows)
        return {"summary": summary, "per_query": per_query_rows}

    def _aggregate(self, rows: dict):
        keys = [k for k, _ in rows.items()]
        fields = ("n_docs", "rel_in_return", "mrr", "ndcg@%d" % max(config.REPORT_K_VALUES))
        hit_fields = [f"hit@{k}" for k in config.REPORT_K_VALUES]
        rec_fields = [f"recall@{k}" for k in config.REPORT_K_VALUES]
        prec_fields = [f"precision@{k}" for k in config.REPORT_K_VALUES]
        aggs = {f: sum(r[f] for r in rows.values()) / len(rows) for f in
                [*hit_fields, *rec_fields, *prec_fields, "mrr",
                 f"ndcg@{max(config.REPORT_K_VALUES)}"]}
        return {
            "mean": aggs,
            "per_level": self._group(rows, "level"),
            "per_type": self._group(rows, "type"),
        }

    def _group(self, rows, field):
        import collections
        groups = collections.defaultdict(list)
        case_by_id = {c["id"]: c for c in self.cases}
        for qid, metrics in rows.items():
            groups[case_by_id[qid][field]].append(metrics)
        out = {}
        for name, ms in groups.items():
            agg = {}
            for f in [f"hit@{k}" for k in config.REPORT_K_VALUES] + ["mrr", f"ndcg@{max(config.REPORT_K_VALUES)}"]:
                agg[f] = sum(m[f] for m in ms) / len(ms)
            agg["n"] = len(ms)
            out[name] = agg
        return out
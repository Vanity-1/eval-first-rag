"""
Unified retrieval backends over the in-memory cosine store.

Three strategies are exposed, all sharing the same embed-once, query-many shape
so the benchmark can compare them apples-to-apples on one eval set:

  single  : retrieve only from one collection
  plain   : multi-source top-k concatenated, keep-first order (baseline)
  rrf     : multi-source top-k fused by Reciprocal Rank Fusion
"""
import config
from src import store
from src.ollama import embed_text


def _to_docs(r: dict, collection: str) -> list[dict]:
    docs = []
    for i in range(len(r["ids"])):
        docs.append(
            {
                "text": r["documents"][i],
                "meta": r["metadatas"][i],
                "id": r["ids"][i],
                "collection": collection,
                "similarity": r["similarities"][i],
            }
        )
    return docs


async def _per_source(query_vec, collections, k):
    """Raw top-k per source (identical pre-step for every strategy)."""
    return {
        name: _to_docs(store.cosine_search(name, query_vec, k=k), name)
        for name in collections
    }


def rrf_fuse(groups):
    """RRF over a list of ranked doc lists; returns fused ranked list."""
    k_damp = 60.0
    scores, by_key = {}, {}
    for group in groups:
        for rank, doc in enumerate(group):
            key = (doc.get("id"), doc.get("text", "").strip().lower())
            scores[key] = scores.get(key, 0.0) + 1.0 / (k_damp + rank + 1)
            by_key.setdefault(key, doc)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [by_key[k] for k, _ in ordered]


def _plain(per_source, top_k):
    seen, out = set(), []
    for c, docs in per_source.items():
        for doc in docs:
            key = (doc["id"], doc["text"].strip().lower())
            if key not in seen:
                seen.add(key)
                out.append(doc)
    return out[:top_k]


STRATEGY_NAMES = ("single", "plain", "rrf")


async def run_queries(cases: list[dict], top_k: int = config.BENCH_TOP_K,
                      k_per_source: int = config.K_PER_SOURCE):
    """Embed each query once, run every strategy over a FIXED corpus so the
    strategies are compared apples-to-apples.

    returns {query_id: {strategy: [docs]}}
    """
    sources = config.COLLECTIONS
    results = {}
    for case in cases:
        qv = embed_text(case["query"])
        per = {c: _to_docs(store.cosine_search(c, qv, k=k_per_source), c)
               for c in sources}
        row = {
            "single": _to_docs(
                store.cosine_search(case["collections"][0], qv, k=top_k),
                case["collections"][0],
            ),
            "plain": _plain(per, top_k),
            "rrf": rrf_fuse([per[c] for c in sources])[:top_k],
        }
        results[case["id"]] = row
    return results
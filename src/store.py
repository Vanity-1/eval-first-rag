"""Load the precomputed embedding cache into an in-memory cosine store.

Mirror of the sibling project's strategy (flat float32 scan), kept here so the
benchmark is a standalone, reproducible artifact instead of importing another
repo's code. Deterministic and offline.
"""
import json
import threading
import numpy as np
from pathlib import Path

import config

_lock = threading.Lock()
_STORE = None


def _load():
    global _STORE
    if _STORE is not None:
        return _STORE
    with _lock:
        if _STORE is not None:
            return _STORE
        vecs = np.load(config.EMB_NPY, allow_pickle=False)
        with open(config.INDEX_JSON, encoding="utf-8") as f:
            rows = json.load(f)
        cols = sorted({r.get("collection", "catalog_chunks") for r in rows})
        store = {}
        for c in cols:
            store[c] = {"ids": [], "docs": [], "metas": [], "vecs": None}
        order = {c: [] for c in cols}
        for i, r in enumerate(rows):
            order.setdefault(r.get("collection"), []).append(i)
        for c in cols:
            idx = order.get(c, [])
            if not idx:
                continue
            store[c]["ids"] = [rows[i]["id"] for i in idx]
            store[c]["docs"] = [rows[i]["text"] for i in idx]
            store[c]["metas"] = [rows[i].get("meta", {}) for i in idx]
            store[c]["vecs"] = vecs[idx]
        _STORE = store
    return _STORE


def load():
    return _load()


def collections():
    return sorted(load().keys())


def _norm(v):
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def cosine_search(collection, query_embedding, k=4):
    """top-k cosine hits -> {ids, documents, metadatas, similarities}."""
    store = load()
    if collection not in store:
        raise KeyError(f"collection '{collection}' not in cache: {list(store)}")
    col = store[collection]
    q = _norm(query_embedding)
    V = col["vecs"]
    if q.size != V.shape[1]:
        raise ValueError(
            f"dim mismatch: query {q.size} vs store {V.shape[1]} "
            f"(query must use the same embedding model as the cache)"
        )
    sims = V @ q
    top = np.argsort(-sims)[:k]
    return {
        "ids": [col["ids"][i] for i in top],
        "documents": [col["docs"][i] for i in top],
        "metadatas": [col["metas"][i] for i in top],
        "similarities": [float(sims[i]) for i in top],
    }
"""
Build the evaluation set.

A benchmark is only as good as its queries + gold labels. This module lays down
a two-part eval set with explicit difficulty levels so later failure analysis
can say *where* retrieval breaks, not just how often.

  Part 1 — programmatic known-item retrieval (KIR):
    Sample real catalog products. Each query's gold is a single product_id
    (the ground-truth document). Levels:
      easy   query = full product_name
      medium query = attribute + core-noun paraphrase (drops brand/noise words)
    This measures "can retrieval locate a known target" at scale.

  Part 2 - curated multi-relevant + cross-source (hard):
    Hand-written queries (policy, cross-source, confusable, noisy) whose gold is
    a *set* of relevant documents (term-based). This is where RRF vs plain
    concatenation and failure cases become visible.

Deterministic: sampling uses a seeded RNG, so the eval set reproduces exactly.
"""
import json
import random

from src import store
import config

LEVELS = ("easy", "medium", "hard")
TYPES = ("catalog", "policy", "cross")


# ----- Part 2: curated cases (hand-written, hard / policy / cross-source) -----
def _curated() -> list[dict]:
    cases = [
        # --- policy attribute queries (multi-relevant via terms) ---
        {
            "q": "how long do I have to return an item?",
            "terms": ["return", "30 days", "refund"],
            "cols": ["policies"],
            "note": "direct return-window question; only policies matter",
        },
        {
            "q": "can I get my money back?",
            "terms": ["refund", "refunds"],
            "cols": ["policies"],
            "note": "refund phrasing variety",
        },
        {
            "q": "is milk refundable if it goes bad?",
            "terms": ["perishable", "spoiled", "cannot be returned"],
            "cols": ["policies"],
            "note": "perishable exception — needs policy, not catalog",
        },
        {
            "q": "do you refund spoiled produce?",
            "terms": ["damaged or spoiled", "perishable"],
            "cols": ["policies"],
            "note": "perishable edge case phrasing",
        },
        {
            "q": "how fast does my order arrive?",
            "terms": ["delivery", "arrive"],
            "cols": ["policies"],
            "note": "delivery policy",
        },
        {
            "q": "minimum spend for free delivery?",
            "terms": ["delivery", "free"],
            "cols": ["policies"],
            "note": "free-delivery threshold",
        },
        # --- cross-source (needs catalog AND policy to satisfy gold) ---
        {
            "q": "can I return a broken organic avocado?",
            "need": {"policies": ["return", "perishable", "damaged or spoiled"],
                     "catalog_chunks": ["avocado"]},
            "cols": ["policies", "catalog_chunks"],
            "note": "cross-source: product + return exception (AND)",
        },
        {
            "q": "refund damaged frozen pizza",
            "need": {"policies": ["return", "damaged or spoiled", "perishable"],
                     "catalog_chunks": ["pizza"]},
            "cols": ["policies", "catalog_chunks"],
            "note": "cross-source: frozen (perishable) exception (AND)",
        },
        {
            "q": "my eggs arrived cracked, can I get a replacement",
            "need": {"policies": ["damaged or spoiled", "perishable", "cannot be returned"],
                     "catalog_chunks": ["egg"]},
            "cols": ["policies", "catalog_chunks"],
            "note": "cross-source: cracked dairy + policy exception (AND)",
        },
        {
            "q": "how long should I keep frozen shrimp after delivery",
            "need": {"catalog_chunks": ["frozen", "shrimp"],
                     "policies": ["delivery"]},
            "cols": ["catalog_chunks", "policies"],
            "note": "cross-source: product handling + delivery policy (AND)",
        },
        {
            "q": "do I need to be home for a cold item delivery",
            "need": {"policies": ["delivery"],
                     "catalog_chunks": ["cold", "frozen"]},
            "cols": ["policies", "catalog_chunks"],
            "note": "cross-source: delivery logistics + perishable care (AND)",
        },
        # --- confusable / noisy catalog retrievals ---
        {
            "q": "something sweet for a snack",
            "terms": ["cookies", "chocolate", "candy", "snacks"],
            "cols": ["catalog_chunks"],
            "note": "open-ended inten — early precision matters",
        },
        {
            "q": "put something caffeinated in my cart",
            "terms": ["coffee", "caffeine", "energy", "soda"],
            "cols": ["catalog_chunks"],
            "note": "attribute-not-in-name; tests semantic recall",
        },
        {
            "q": "baby food",
            "terms": ["baby", "infant", "jarred"],
            "cols": ["catalog_chunks"],
            "note": "category lookup",
        },
        {
            "q": "grnd beef 1 lb",
            "terms": ["beef", "ground"],
            "cols": ["catalog_chunks"],
            "note": "typo'd query — noisy embedding input",
        },
        {
            "q": "olive oil gallon",
            "terms": ["olive oil"],
            "cols": ["catalog_chunks"],
            "note": "confusable: gallon olive oil vs other oils",
        },
        {
            "q": "no dairy allergy safe butter substitute?",
            "terms": ["butter", "oil", "spread"],
            "cols": ["catalog_chunks"],
            "note": "paraphrased substitute intent",
        },
    ]
    out = []
    for i, c in enumerate(cases):
        if "need" in c:
            gold = {"mode": "cross", "need": c["need"]}
            qtype = "cross"
        else:
            gold = {"mode": "terms", "terms": c["terms"]}
            qtype = "policy" if c["cols"] == ["policies"] else "catalog"
        out.append(
            {
                "id": f"cur-{i + 1:03d}",
                "type": qtype,
                "level": "hard",
                "query": c["q"],
                "collections": c["cols"],
                "gold": gold,
                "note": c["note"],
            }
        )
    return out


# ----- Part 1: programmatic known-item sampling -----
_ATTR = {"organic", "low fat", "fat free", "free range", "cage free",
         "whole grain", "lean", "salted", "unsalted", "light"}


def _paraphrase(name: str) -> str:
    """Keep attribute words + the two most salient noun tokens (drops brand
    noise and long qualifiers) → a real paraphrasing difficulty bump."""
    lower = name.lower()
    attrs = [a for a in _ATTR if a in lower]
    tokens = [t for t in lower.split() if t not in {"&", ",", "with", "of"}]
    core = " ".join(tokens[-2:]) if len(tokens) >= 2 else " ".join(tokens)
    keep = (attrs + [core]) if attrs else [core]
    return " ".join(keep)


def _catalog_rows() -> list[dict]:
    rows = []
    for r in store.load()["catalog_chunks"]["metas"]:
        if r.get("product_name") is not None:
            rows.append(r)
    return rows


def _sample_kir(rng: random.Random) -> list[dict]:
    rows = _catalog_rows()
    rng.shuffle(rows)
    cases = []
    idx = 0
    # easy: first N_SAMPLE_EASY distinct products
    for r in rows[: config.N_SAMPLE_EASY]:
        pid = r["product_id"]
        cases.append(
            {
                "id": f"kir-e-{idx + 1:04d}",
                "type": "catalog",
                "level": "easy",
                "query": r["product_name"],
                "collections": ["catalog_chunks"],
                "gold": {"mode": "product_id", "ids": [pid]},
                "note": f'product_name exact ({r["department"]})',
            }
        )
        idx += 1
    # medium: next products whose name parses to a distinct paraphrase
    seen_queries = {c["query"] for c in cases}
    seen_pids = {pid for c in cases for pid in c["gold"]["ids"]}
    for r in rows[config.N_SAMPLE_EASY:]:
        if len(cases) >= config.N_SAMPLE_EASY + config.N_SAMPLE_MEDIUM:
            break
        pid = r["product_id"]
        if pid in seen_pids:
            continue
        q = _paraphrase(r["product_name"])
        if q in seen_queries or not q:
            continue
        seen_queries.add(q)
        cases.append(
            {
                "id": f"kir-m-{idx + 1 - config.N_SAMPLE_EASY:04d}",
                "type": "catalog",
                "level": "medium",
                "query": q,
                "collections": ["catalog_chunks"],
                "gold": {"mode": "product_id", "ids": [pid]},
                "note": f"attribute+core paraphrase of '{r['product_name']}'",
            }
        )
        idx += 1
    return cases


def build() -> list[dict]:
    rng = config.seed_rng()
    cases = _sample_kir(rng) + _curated()
    return cases


def is_relevant(doc: dict, gold: dict) -> bool:
    """True if a retrieved doc counts as a relevant hit for `gold`."""
    if gold["mode"] == "product_id":
        return doc.get("meta", {}).get("product_id") in gold["ids"]
    if gold["mode"] == "terms":
        text = (doc.get("text") or "").lower()
        return any(t in text for t in gold["terms"])
    if gold["mode"] == "cross":
        # relevance is source-aware: each needed collection must be covered
        terms = gold["need"].get(doc.get("collection", ""), [])
        if not terms:
            return False
        text = (doc.get("text") or "").lower()
        return any(t in text for t in terms)
    return False


def from_file() -> list[dict]:
    with open(config.EVAL_SET, encoding="utf-8") as f:
        return json.load(f)


def write(cases: list[dict]) -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.EVAL_SET, "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)


def main():
    cases = build()
    write(cases)
    from collections import Counter
    lvl = Counter(c["level"] for c in cases)
    typ = Counter(c["type"] for c in cases)
    kirs = sum(1 for c in cases if c["gold"]["mode"] == "product_id")
    terms = sum(1 for c in cases if c["gold"]["mode"] == "terms")
    print(f"eval set written: {len(cases)} queries")
    print(f"  levels : {dict(lvl)}")
    print(f"  types  : {dict(typ)}")
    print(f"  gold   : KIR(product_id)={kirs}  terms={terms}")


if __name__ == "__main__":
    main()
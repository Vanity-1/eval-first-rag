"""Smoke tests for metrics / audit — no network, no cache, pure math."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import audit, eval_set, metrics  # noqa: E402


def _case():
    return {"id": "t", "gold": {"mode": "product_id", "ids": [42]},
            "collections": ["catalog_chunks"], "level": "easy", "type": "catalog"}


def _docs():
    return [{"text": "a", "meta": {"product_id": 1}},
            {"text": "b", "meta": {"product_id": 42}},
            {"text": "c", "meta": {"product_id": 3}},
            {"text": "d", "meta": {"product_id": 4}},
            {"text": "e", "meta": {"product_id": 5}}]


def _call(docs, case=None):
    c = case or _case()
    return metrics.per_query(docs, c, c["collections"])


def test_hit_and_mrr():
    m = _call(_docs())
    assert m["hit@1"] == 0
    assert m["hit@3"] == 1
    assert m["mrr"] == 0.5
    assert m["recall@5"] == 1.0


def test_precision_and_ndcg():
    m = _call(_docs())
    # one relevant at rank 2, k=5 → dcg = 1/log2(3), ideal = 1
    assert abs(m["precision@5"] - 0.2) < 1e-9
    assert abs(m["ndcg@5"] - (1.0 / __import__("math").log2(3))) < 1e-9


def test_no_hit_zero_mrr():
    docs = _docs()  # 42 at index1
    docs = [docs[0], docs[2], docs[3], docs[4], {"text": "f", "meta": {"product_id": 6}}]
    m = _call(docs)
    assert m["hit@5"] == 0
    assert m["mrr"] == 0.0


def test_diagnose_buckets():
    assert audit.diagnose(_docs(), _case()) == "ranking_failure"
    bad = [{"text": "x", "meta": {"product_id": 1}}]
    assert audit.diagnose(bad, _case()) == "recall_failure"
    good = [{"text": "g", "meta": {"product_id": 42}}]
    assert audit.diagnose(good, _case()) == "hit"


def test_is_relevant_terms():
    case = {"gold": {"mode": "terms", "terms": ["return"]}}
    assert eval_set.is_relevant({"text": "Return policy ..."}, case["gold"])
    assert not eval_set.is_relevant({"text": "delivery time"}, case["gold"])


def test_cross_requires_all_sources():
    from src import metrics
    case = {"gold": {"mode": "cross",
                     "need": {"catalog_chunks": ["avocado"], "policies": ["return"]}},
            "collections": ["policies", "catalog_chunks"]}
    catalog = {"collection": "catalog_chunks", "meta": {},
               "text": "Organic Avocado, found in produce"}
    policy = {"collection": "policies", "meta": {},
              "text": "Return policy: unopened items within 30 days"}
    # policy doc alone is a relevant hit to the policy source, so eval snapshot:
    one_source = metrics.per_query([catalog], case, case["collections"])
    assert one_source["hit@5"] == 0          # not all sources covered
    assert one_source["recall@5"] == 0.5     # 1 of 2 sources
    both = metrics.per_query([catalog, policy], case, case["collections"])
    assert both["hit@5"] == 1
    assert both["mrr"] > 0


if __name__ == "__main__":
    for fn in (test_hit_and_mrr, test_precision_and_ndcg, test_no_hit_zero_mrr,
               test_diagnose_buckets, test_is_relevant_terms,
               test_cross_requires_all_sources):
        fn()
        print(f"ok {fn.__name__}")
    print("all smoke tests passed")
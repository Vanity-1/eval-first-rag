"""
Faithfulness (groundedness) evaluation for the *generation* side of RAG.

Retrieval metrics tell you how good the context is; faithfulness tells you
whether a generated answer is actually supported by that context — the second
half of an evaluation-first RAG. We use a tiny LLM judge (local, offline) that
reads query + context and labels the answer:

  grounded        every claim in the answer is supported by the context
  partially       at least one claim is unsupported / missing support
  ungrounded      the answer makes up facts not in the context

Calling a judge is stochastic and slow, so there is a deterministic seed, greedy
decoding, and a disk cache keyed by (query-text + trimmed context). Offline
runs reuse the cache and stay reproducible.
"""
import hashlib
import json
from pathlib import Path

import config
from src.ollama import generate

_JUDGE_SYSTEM = (
    "You are an expert RAG evaluator. Given a QUESTION, a RETRIEVED CONTEXT, "
    "and an ANSWER, decide whether every factual claim in the ANSWER is "
    "supported by the CONTEXT. Reply with exactly one word: "
    "grounded OR partially OR ungrounded. Do not explain."
)

_JUDGE_PROMPT = (
    "QUESTION:\n{q}\n\n"
    "RETRIEVED CONTEXT:\n{ctx}\n\n"
    "ANSWER:\n{a}\n\n"
)


def _section(text: str) -> str:
    return "\n".join(f"- {t}" for t in text)

def _serialize_context(docs) -> str:
    return _section([d.get("text", "") for d in docs])


def judge(query: str, docs, answer: str) -> str | None:
    """Return one of grounded/partially/ungrounded (cached, deterministic)."""
    key = hashlib.sha1(
        (query + "\n" + _serialize_context(docs) + "\n" + answer).encode()
    ).hexdigest()
    cache_path = config.CACHE_DIR / f"{key}.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))["label"]
    ctx = _serialize_context(docs)
    full = _JUDGE_SYSTEM + "\n\n" + _JUDGE_PROMPT.format(q=query, ctx=ctx, a=answer)
    out = generate(full, temperature=0.0).strip().lower().split()[0]
    label = out if out in ("grounded", "partially", "ungrounded") else "ungrounded"
    cache_path.write_text(json.dumps({"label": label}, ensure_ascii=False), encoding="utf-8")
    return label


def answer_prompt(query: str, docs) -> str:
    return (
        "Answer the question using ONLY the retrieved context. Be concise. "
        "If the context does not support an answer, say so.\n\n"
        "QUESTION:\n" + query + "\n\nCONTEXT:\n" + _serialize_context(docs)
    )
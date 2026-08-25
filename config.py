"""
Global configuration for the evaluation-first RAG benchmark.

The project is self-contained: it reuses ONLY the *data* files (precomputed
embedding cache + catalog) produced by the sibling retrieval demo, never its
code. Points to them via EMBED_CACHE_DIR so the repo stays portable.

Runtime notes:
  - Query embeddings are computed live with OLLAMA_EMBED_MODEL (nomic-embed-text)
    on top of the precomputed in-memory store — deterministic, no resident
    Chroma server.
  - Faithfulness judging uses OLLAMA_GENERATE_MODEL (qwen2.5) with a disk cache.
"""
import os
import random
from pathlib import Path

ROOT = Path(__file__).parent

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
CACHE_DIR = ROOT / "outputs" / "judge_cache"
EVAL_SET = DATA_DIR / "eval_set.json"

# Reuse the sibling retrieval demo's pure data files (no Chroma server).
def _default_cache_dir() -> Path:
    candidates = [
        ROOT / "cache",  # optional: vendor a copy here for full portability
        ROOT.parent / "ecommerce-retail-rag-mcp" / "scripts",
    ]
    for c in candidates:
        if (c / "embeddings_cache.npy").exists():
            return c
    return candidates[-1]

EMBED_CACHE_DIR = Path(os.environ.get("EMBED_CACHE_DIR", str(_default_cache_dir())))
EMB_NPY = EMBED_CACHE_DIR / "embeddings_cache.npy"
INDEX_JSON = EMBED_CACHE_DIR / "embedding_index.json"
CATALOG_JSONL = EMBED_CACHE_DIR / "catalog.jsonl"

# Ollama endpoints
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
GENERATE_MODEL = os.environ.get("OLLAMA_GENERATE_MODEL", "qwen2.5:3b")

# Defaults for eval-set construction.
SEED = int(os.environ.get("EVAL_SEED", "42"))
N_SAMPLE_EASY = int(os.environ.get("EVAL_N_SAMPLE_EASY", "300"))
N_SAMPLE_MEDIUM = int(os.environ.get("EVAL_N_SAMPLE_MEDIUM", "200"))

# Defaults for the benchmark.
COLLECTIONS = tuple(os.environ.get("EVAL_COLLECTIONS", "catalog_chunks:policies").split(":"))
K_PER_SOURCE = int(os.environ.get("EVAL_K_PER_SOURCE", "8"))
BENCH_TOP_K = int(os.environ.get("EVAL_TOP_K", "5"))
REPORT_K_VALUES = (1, 3, 5)

# Known attribute words used to produce paraphrasing variants for catalog queries.
ATTR_WORDS = {
    "organic", "low fat", "fat free", "free range", "cage free", "whole grain",
    "extra large", "lean", "salted", "unsalted", "light", "reduced",
}


def seed_rng():
    return random.Random(SEED)
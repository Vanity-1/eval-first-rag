#!/usr/bin/env python3
"""Build the eval set from the reused catalog cache and write data/eval_set.json."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OLLAMA_EMBED_MODEL", "nomic-embed-text")

from src import eval_set  # noqa: E402

if __name__ == "__main__":
    eval_set.main()
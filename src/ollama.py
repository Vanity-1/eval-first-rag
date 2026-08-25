"""Thin clients for the local Ollama runtime (embedding + generation)."""
import requests

import config


def embed_text(text: str):
    """Return a float32 vector for `text` via the configured embed model."""
    resp = requests.post(
        config.OLLAMA_BASE_URL + "/api/embed",
        json={"model": config.OLLAMA_EMBED_MODEL, "input": text},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("embeddings", [data.get("embedding")])[0]


def generate(prompt: str, *, model: str | None = None, temperature: float = 0.0):
    """Text generation via the configured (or given) model."""
    resp = requests.post(
        config.OLLAMA_BASE_URL + "/api/generate",
        json={
            "model": model or config.GENERATE_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json()["response"]
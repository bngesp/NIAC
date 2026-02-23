"""Local LLM helpers (Ollama + embedding fallbacks)."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
import subprocess
from functools import lru_cache
from typing import Iterable, List, Optional, Sequence

try:  # Optional sentence-transformers backend for embeddings
    from sentence_transformers import SentenceTransformer  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    SentenceTransformer = None

OLLAMA_BIN = shutil.which("ollama")

logger = logging.getLogger(__name__)
_FAILED_MODELS: set[str] = set()


def query_llm(prompt: str, model: str = "tinyllama", *, temperature: float = 0.0, timeout: int = 60) -> str:
    """Send a prompt to a local Ollama model.

    Raises RuntimeError if Ollama is unavailable. Keeps interface minimal so the
    rest of the prototype can mock or stub this function during tests.
    """

    if not OLLAMA_BIN:
        raise RuntimeError("Ollama binary not found on PATH. Install Ollama or mock query_llm().")
    cmd = [OLLAMA_BIN, "run", model]
    payload = json.dumps({"prompt": prompt, "temperature": temperature})
    proc = subprocess.run(
        cmd,
        input=payload,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Ollama call failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


@lru_cache(maxsize=2)
def _load_sentence_transformer(model: str) -> SentenceTransformer:
    if SentenceTransformer is None:  # pragma: no cover - optional dependency
        raise RuntimeError("sentence-transformers not installed")
    return SentenceTransformer(model)


def get_embedding(text: str, *, model: str = "all-MiniLM-L6-v2", dim: int = 128) -> List[float]:
    """Return an embedding for text, preferring sentence-transformers when available.

    Falls back to a deterministic hash-based embedding when no embedding backend
    is installed. The fallback keeps the prototype runnable offline.
    """

    text = text.strip()
    if not text:
        return [0.0] * dim
    if SentenceTransformer is not None and model not in _FAILED_MODELS:
        try:
            transformer = _load_sentence_transformer(model)
            vector = transformer.encode(text)
            return _truncate_or_pad(vector.tolist(), dim)
        except Exception as exc:  # pragma: no cover - depends on optional backend
            _FAILED_MODELS.add(model)
            logger.warning(
                "Fallback hash embedding for text (model=%s, reason=%s)",
                model,
                exc,
            )
    # Fallback: hash-based pseudo-embedding
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    floats = [_byte_to_unit_float(byte) for byte in digest]
    repeats = math.ceil(dim / len(floats))
    tiled = (floats * repeats)[:dim]
    return tiled


def _truncate_or_pad(vector: Sequence[float], dim: int) -> List[float]:
    if len(vector) == dim:
        return list(vector)
    if len(vector) > dim:
        return list(vector[:dim])
    padded = list(vector) + [0.0] * (dim - len(vector))
    return padded


def _byte_to_unit_float(byte: int) -> float:
    # Map byte 0..255 to -1..1 range
    return (byte / 255.0) * 2.0 - 1.0

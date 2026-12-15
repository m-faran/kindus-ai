"""768-dim text embeddings via local fastembed ONNX (default) or Gemini OpenAI-compat API."""

from __future__ import annotations

import os
import random
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from openai import APITimeoutError, APIStatusError, OpenAI, RateLimitError
from pydantic import BaseModel

DEFAULT_EMBEDDING_PROVIDER = "local"
DEFAULT_LOCAL_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
DEFAULT_LOCAL_CACHE_DIR = str(Path.home() / ".cache" / "fastembed")
DEFAULT_EMBEDDING_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768


class EmbeddingConfig(BaseModel):
    provider: str = DEFAULT_EMBEDDING_PROVIDER
    base_url: str = ""
    api_key: str = ""
    model: str = DEFAULT_LOCAL_EMBEDDING_MODEL
    dimensions: int = EMBEDDING_DIM


def resolve_embedding_config(provider: str | None = None) -> EmbeddingConfig:
    """Resolve local ONNX or cloud Gemini embedding configuration from env vars."""
    chosen = (
        (provider or os.getenv("EMBEDDING_PROVIDER", DEFAULT_EMBEDDING_PROVIDER))
        .strip()
        .lower()
    )
    if chosen == "local":
        local_model = (
            os.getenv("LOCAL_EMBEDDING_MODEL", "").strip()
            or DEFAULT_LOCAL_EMBEDDING_MODEL
        )
        return EmbeddingConfig(
            provider="local",
            model=local_model,
            dimensions=EMBEDDING_DIM,
        )

    if chosen not in ("gemini", "openai", "cloud"):
        raise RuntimeError(
            f"Unsupported EMBEDDING_PROVIDER '{chosen}'. Choose 'local' or 'gemini'."
        )

    base_url = (
        os.getenv("EMBEDDING_BASE_URL", "").strip() or DEFAULT_EMBEDDING_BASE_URL
    )
    api_key = (
        os.getenv("EMBEDDING_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )
    if not api_key or api_key.startswith("your_"):
        raise RuntimeError(
            "No cloud embedding API key configured. Set GEMINI_API_KEY (or EMBEDDING_API_KEY) in .env."
        )
    model = os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL
    return EmbeddingConfig(
        provider="gemini",
        base_url=base_url,
        api_key=api_key,
        model=model,
        dimensions=EMBEDDING_DIM,
    )


def get_embedding_signature(config: EmbeddingConfig | None = None) -> str:
    """Return a stable identifier for the active embedding space (invalidates hashes if switched)."""
    cfg = config or resolve_embedding_config()
    return f"{cfg.provider}:{cfg.model}:{cfg.dimensions}"


@lru_cache(maxsize=2)
def _get_local_embedder(model_name: str) -> Any:
    from fastembed import TextEmbedding

    cache_dir = os.getenv("FASTEMBED_CACHE_DIR", "").strip() or DEFAULT_LOCAL_CACHE_DIR
    Path(cache_dir).expanduser().mkdir(parents=True, exist_ok=True)
    return TextEmbedding(model_name=model_name, cache_dir=str(Path(cache_dir).expanduser()))


def embed_texts(
    texts: list[str],
    batch_size: int = 64,
    config: EmbeddingConfig | None = None,
    client: Any | None = None,
    inter_batch_delay: float = 0.0,
    mode: Literal["query", "passage"] = "passage",
) -> list[list[float]]:
    """Embed texts locally via fastembed ONNX or remotely via batched OpenAI-compat API."""
    if not texts:
        return []

    cfg = config or resolve_embedding_config()
    if client is None and cfg.provider == "local":
        embedder = _get_local_embedder(cfg.model)
        if mode == "query" and hasattr(embedder, "query_embed"):
            gen = embedder.query_embed(texts, batch_size=batch_size)
        elif mode == "passage" and hasattr(embedder, "passage_embed"):
            gen = embedder.passage_embed(texts, batch_size=batch_size)
        else:
            gen = embedder.embed(texts, batch_size=batch_size)
        vectors: list[list[float]] = []
        for vec in gen:
            vec_list = [float(x) for x in vec]
            if len(vec_list) != EMBEDDING_DIM:
                raise RuntimeError(
                    f"Local model '{cfg.model}' produced {len(vec_list)} dims, expected {EMBEDDING_DIM}."
                )
            vectors.append(vec_list)
        return vectors

    api_client = client or OpenAI(base_url=cfg.base_url, api_key=cfg.api_key)
    all_vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        last_exc: Exception | None = None
        for attempt in range(5):
            try:
                resp = api_client.embeddings.create(
                    model=cfg.model,
                    input=batch,
                    dimensions=cfg.dimensions,
                )
                ordered = sorted(
                    enumerate(resp.data),
                    key=lambda pair: pair[1].index if pair[1].index is not None else pair[0],
                )
                all_vectors.extend(list(item.embedding) for _, item in ordered)
                last_exc = None
                break
            except (RateLimitError, APITimeoutError) as exc:
                last_exc = exc
            except APIStatusError as exc:
                if exc.status_code < 500:
                    raise
                last_exc = exc

            if attempt < 4:
                delay = min(45.0, (2 ** attempt) + random.uniform(0.2, 0.8))
                time.sleep(delay)

        if last_exc is not None:
            raise last_exc
        if inter_batch_delay > 0 and (start + batch_size) < len(texts):
            time.sleep(inter_batch_delay)

    return all_vectors


def embed_text(
    text: str,
    config: EmbeddingConfig | None = None,
    client: Any | None = None,
    mode: Literal["query", "passage"] = "query",
) -> list[float]:
    """Embed a single text string and return its 768-dimensional float vector."""
    vectors = embed_texts([text], config=config, client=client, mode=mode)
    if not vectors:
        raise RuntimeError("Embedding model returned an empty vector list.")
    return vectors[0]

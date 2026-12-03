"""Cloud embedding client wrapper using OpenAI-compatible Gemini embeddings."""

from __future__ import annotations

import os
import random
import time
from typing import Any

from openai import APITimeoutError, APIStatusError, OpenAI, RateLimitError
from pydantic import BaseModel

DEFAULT_EMBEDDING_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768


class EmbeddingConfig(BaseModel):
    base_url: str
    api_key: str
    model: str
    dimensions: int = EMBEDDING_DIM


def resolve_embedding_config() -> EmbeddingConfig:
    """Resolve OpenAI-compatible embedding endpoint, key, and model from env vars."""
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
            "No embedding API key configured. Set GEMINI_API_KEY (or EMBEDDING_API_KEY) in .env."
        )
    model = os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL
    return EmbeddingConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        dimensions=EMBEDDING_DIM,
    )


def embed_texts(
    texts: list[str],
    batch_size: int = 20,
    config: EmbeddingConfig | None = None,
    client: Any | None = None,
) -> list[list[float]]:
    """Embed a list of texts in batches with exponential backoff on transient errors."""
    if not texts:
        return []

    cfg = config or resolve_embedding_config()
    api_client = client or OpenAI(base_url=cfg.base_url, api_key=cfg.api_key)
    all_vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        last_exc: Exception | None = None
        for attempt in range(4):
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

            if attempt < 3:
                delay = min(30.0, (2 ** attempt) + random.uniform(0.2, 0.8))
                time.sleep(delay)

        if last_exc is not None:
            raise last_exc

    return all_vectors


def embed_text(
    text: str,
    config: EmbeddingConfig | None = None,
    client: Any | None = None,
) -> list[float]:
    """Embed a single text string."""
    return embed_texts([text], batch_size=1, config=config, client=client)[0]

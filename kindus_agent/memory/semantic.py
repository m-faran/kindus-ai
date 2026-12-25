"""Read-only active Semantic Memory wrapper over Kindus OpenStax Hybrid RAG."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

import agent
import db
import embeddings
from kindus_agent.types import ToolObservation

_CURRICULUM_CHUNK_MAX_CHARS = 550

EmbedFn = Callable[..., list[float]]
SearchFn = Callable[..., Sequence[db.CurriculumChunk]]
FormatFn = Callable[..., str]


class SearchCurriculumArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, max_length=300)
    subject: str | None = None
    grade: str | None = None
    top_k: int = Field(default=3, ge=1, le=8)

    @field_validator("query")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        if len(value.strip()) < 2:
            raise ValueError("query must contain at least 2 non-whitespace characters.")
        return value


class CurriculumSourceSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_title: str
    section: str
    subject: str
    grade: str
    filter_tier: str
    similarity: float


class SemanticSearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_used: str
    normalized_subject: str | None
    matched_tier: str
    chunk_count: int
    curriculum_facts: str
    sources: list[CurriculumSourceSummary]


class SemanticMemory:
    """Active multi-query read-only facade over untouched OpenStax Hybrid RAG."""

    def __init__(
        self,
        embed_fn: EmbedFn | None = None,
        search_fn: SearchFn | None = None,
        format_fn: FormatFn | None = None,
    ) -> None:
        self._embed_fn: EmbedFn = embed_fn or embeddings.embed_text
        self._search_fn: SearchFn = search_fn or db.search_curriculum
        self._format_fn: FormatFn = format_fn or agent.format_curriculum_context

    def search(
        self,
        query: str,
        *,
        subject: str | None = None,
        grade: str | None = None,
        top_k: int = 3,
    ) -> SemanticSearchResult:
        args = SearchCurriculumArgs(
            query=query,
            subject=subject,
            grade=grade,
            top_k=top_k,
        )
        query_used = db.build_curriculum_query(args.query) or args.query.strip()
        normalized_subject = db.normalize_subject(args.subject)
        embedding = self._embed_fn(query_used, mode="query")
        chunks = list(
            self._search_fn(
                query=query_used,
                query_embedding=embedding,
                subject=args.subject,
                grade=args.grade,
                top_k=args.top_k,
            )
        )
        matched_tier = chunks[0].filter_tier if chunks else "abstained"
        curriculum_facts = (
            self._format_fn(chunks, max_chars_per_chunk=_CURRICULUM_CHUNK_MAX_CHARS)
            if chunks
            else ""
        )
        sources = [
            CurriculumSourceSummary(
                source_title=chunk.source_title,
                section=chunk.section_heading,
                subject=chunk.subject,
                grade=chunk.grade,
                filter_tier=chunk.filter_tier,
                similarity=float(chunk.cosine_sim),
            )
            for chunk in chunks
        ]
        return SemanticSearchResult(
            query_used=query_used,
            normalized_subject=normalized_subject,
            matched_tier=matched_tier,
            chunk_count=len(chunks),
            curriculum_facts=curriculum_facts,
            sources=sources,
        )

    def to_tool_observation(
        self,
        call_id: str,
        result: SemanticSearchResult,
    ) -> ToolObservation:
        if result.chunk_count == 0:
            summary = f"Curriculum search abstained for {result.query_used!r}."
        else:
            summary = (
                f"Retrieved {result.chunk_count} curriculum chunk(s) "
                f"(tier={result.matched_tier}) for {result.query_used!r}."
            )
        payload: dict[str, Any] = {
            "matched_tier": result.matched_tier,
            "query_used": result.query_used,
            "normalized_subject": result.normalized_subject,
            "chunk_count": result.chunk_count,
            "sources": [source.model_dump(mode="json") for source in result.sources],
            "curriculum_facts": result.curriculum_facts,
        }
        return ToolObservation(
            call_id=call_id,
            tool_name="search_curriculum",
            ok=True,
            summary=summary,
            payload=payload,
        )


__all__ = [
    "CurriculumSourceSummary",
    "SearchCurriculumArgs",
    "SemanticMemory",
    "SemanticSearchResult",
]

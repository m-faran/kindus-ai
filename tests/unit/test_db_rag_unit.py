from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import pytest

import db

pytestmark = pytest.mark.unit


class _FakeCursor:
    def __init__(self, row_batches: list[list[tuple[Any, ...]]], executed: list[tuple[str, Any]]) -> None:
        self._row_batches = row_batches
        self._executed = executed
        self._last_sql = ""

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self._last_sql = sql
        self._executed.append((sql, params))

    def fetchone(self) -> tuple[Any, ...] | None:
        return None

    def fetchall(self) -> list[tuple[Any, ...]]:
        if self._row_batches:
            return self._row_batches.pop(0)
        return []


class _FakeConnection:
    def __init__(self, row_batches: list[list[tuple[Any, ...]]], executed: list[tuple[str, Any]]) -> None:
        self._row_batches = row_batches
        self._executed = executed

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._row_batches, self._executed)

    def rollback(self) -> None:
        return None


def _patch_fake_db(row_batches: list[list[tuple[Any, ...]]]):
    executed: list[tuple[str, Any]] = []

    @contextmanager
    def _fake_conn():
        yield _FakeConnection(list(row_batches), executed)

    return patch("db.get_connection", side_effect=_fake_conn), executed


def _row(
    chunk_id: int,
    source_title: str,
    section_heading: str,
    subject: str = "biology",
    grade: str = "11",
    score: float = 0.03,
    cosine_sim: float = 0.85,
) -> tuple[Any, ...]:
    return (
        chunk_id,
        source_title,
        section_heading,
        f"Content for {section_heading}.",
        subject,
        grade,
        score,
        cosine_sim,
    )


def test_build_curriculum_query_normalizes_whitespace() -> None:
    assert (
        db.build_curriculum_query("  Double-Angle\n\tTrigonometric   Identities  ")
        == "Double-Angle Trigonometric Identities"
    )
    assert db.build_curriculum_query("   \n\t  ") == ""


def test_search_curriculum_dedupes_part_chunks_and_fills_top_k() -> None:
    rows = [
        _row(1, "OpenStax Biology 2e", "Cellular Respiration (Part 1)", score=0.033),
        _row(2, "OpenStax Biology 2e", "Cellular Respiration (Part 2)", score=0.032),
        _row(3, "OpenStax Biology 2e", "Glycolysis (part 3)", score=0.031),
        _row(4, "OpenStax Biology 2e", "Cellular Respiration", score=0.030),
        _row(5, "OpenStax Biology 2e", "Oxidative Phosphorylation", score=0.029),
    ]
    ctx_patch, executed = _patch_fake_db([rows])
    with ctx_patch:
        hits = db.search_curriculum(
            "cellular respiration",
            [0.1] * 8,
            subject="biology",
            grade="11",
            top_k=3,
            min_cosine_sim=0.70,
        )

    assert [h.id for h in hits] == [1, 3, 5]
    assert [h.section_heading for h in hits] == [
        "Cellular Respiration (Part 1)",
        "Glycolysis (part 3)",
        "Oxidative Phosphorylation",
    ]
    assert all(h.filter_tier == "subject_grade" for h in hits)

    search_calls = [(sql, params) for sql, params in executed if "WITH vec_ranked" in sql]
    assert len(search_calls) == 1
    assert search_calls[0][1][-1] == 12


def test_search_curriculum_tags_filter_tiers_across_relaxation_and_abstains(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="db")

    ctx_patch, _ = _patch_fake_db(
        [
            [],
            [_row(10, "OpenStax Algebra", "Quadratic Equations", subject="math", grade="10")],
        ]
    )
    with ctx_patch:
        subject_only_hits = db.search_curriculum(
            "quadratic vertex",
            [0.1] * 8,
            subject="algebra",
            grade="9",
            top_k=3,
            min_cosine_sim=0.70,
        )
    assert len(subject_only_hits) == 1
    assert subject_only_hits[0].filter_tier == "subject_only"

    caplog.clear()
    ctx_patch, _ = _patch_fake_db(
        [
            [],
            [],
            [_row(20, "OpenStax Physics", "Energy Conservation", subject="physics", grade="11")],
        ]
    )
    with ctx_patch:
        unfiltered_hits = db.search_curriculum(
            "conservation of energy",
            [0.1] * 8,
            subject="chemistry",
            grade="10",
            top_k=3,
            min_cosine_sim=0.70,
        )
    assert len(unfiltered_hits) == 1
    assert unfiltered_hits[0].filter_tier == "unfiltered"
    assert any(
        rec.levelno == logging.WARNING and "tier=unfiltered" in rec.message
        for rec in caplog.records
    )

    ctx_patch, executed = _patch_fake_db(
        [
            [_row(30, "OpenStax Physics", "Ohm's Law", subject="physics", grade="10")],
        ]
    )
    with ctx_patch:
        grade_only_hits = db.search_curriculum(
            "ohm law",
            [0.1] * 8,
            subject=None,
            grade="10",
            top_k=3,
            min_cosine_sim=0.70,
        )
    assert len(grade_only_hits) == 1
    assert grade_only_hits[0].filter_tier == "grade_only"

    caplog.clear()
    ctx_patch, executed = _patch_fake_db([[], []])
    with ctx_patch:
        abstained = db.search_curriculum(
            "sourdough bread",
            [0.1] * 8,
            subject=None,
            grade="10",
            top_k=3,
            min_cosine_sim=0.70,
        )
    assert abstained == []
    search_calls = [sql for sql, _ in executed if "WITH vec_ranked" in sql]
    assert len(search_calls) == 2
    assert any("abstained" in rec.message for rec in caplog.records)

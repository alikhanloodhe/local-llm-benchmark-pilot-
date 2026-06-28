"""Tests for Phase 5 model comparison helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.model_comparison import build_comparison_summary, score_benchmark_outputs


def test_score_benchmark_outputs_writes_quality_scores(tmp_path: Path) -> None:
    benchmark_csv = tmp_path / "benchmark.csv"
    quality_csv = tmp_path / "quality.csv"
    pd.DataFrame(
        [
            {
                "model_name": "llama3.2:3b",
                "prompt_id": "prompt_01",
                "prompt_category": "classification",
                "prompt": "Classify as positive, neutral, or negative: great job.",
                "response_text": "positive",
            }
        ]
    ).to_csv(benchmark_csv, index=False)

    scores = score_benchmark_outputs(benchmark_csv, quality_csv)

    assert quality_csv.exists()
    assert scores.iloc[0]["quality_score"] >= 3
    assert "quality_note" in scores.columns


def test_build_comparison_summary_merges_metrics(tmp_path: Path) -> None:
    benchmark_csv = tmp_path / "benchmark.csv"
    quality_csv = tmp_path / "quality.csv"
    schema_csv = tmp_path / "schema.csv"

    pd.DataFrame(
        [
            {
                "model_name": "llama3.2:3b",
                "total_latency_s": 1.0,
                "tokens_per_second": 100.0,
                "peak_memory_mb": 12000.0,
            },
            {
                "model_name": "llama3.2:3b",
                "total_latency_s": 3.0,
                "tokens_per_second": 80.0,
                "peak_memory_mb": 12500.0,
            },
        ]
    ).to_csv(benchmark_csv, index=False)
    pd.DataFrame(
        [
            {"model_name": "llama3.2:3b", "quality_score": 4},
            {"model_name": "llama3.2:3b", "quality_score": 5},
        ]
    ).to_csv(quality_csv, index=False)
    pd.DataFrame(
        [
            {
                "model_name": "llama3.2:3b",
                "success": True,
                "first_attempt_schema_valid": True,
                "retry_success": False,
            },
            {
                "model_name": "llama3.2:3b",
                "success": True,
                "first_attempt_schema_valid": False,
                "retry_success": True,
            },
        ]
    ).to_csv(schema_csv, index=False)

    summary = build_comparison_summary(
        benchmark_csv=benchmark_csv,
        quality_csv=quality_csv,
        schema_csv=schema_csv,
    )

    row = summary.iloc[0]
    assert row["avg_latency_s"] == 2.0
    assert row["avg_tokens_per_second"] == 90.0
    assert row["peak_memory_mb"] == 12500.0
    assert row["avg_quality_score"] == 4.5
    assert row["json_success_rate"] == 1.0
    assert row["retry_success_rate"] == 1.0


"""Tests for Phase 6 quantization trade-off helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.quantization_study import QuantizationMetadata, build_quantization_summary, parse_ollama_show


def test_parse_ollama_show_extracts_quantization_metadata() -> None:
    output = """
      Model
        architecture        llama
        parameters          3.2B
        context length      131072
        quantization        Q4_K_M
    """

    metadata = parse_ollama_show("llama3.2:3b", output, size_gb=2.0)

    assert metadata.model_name == "llama3.2:3b"
    assert metadata.architecture == "llama"
    assert metadata.parameters == "3.2B"
    assert metadata.quantization == "Q4_K_M"
    assert metadata.size_gb == 2.0


def test_build_quantization_summary_combines_measured_metrics(tmp_path: Path) -> None:
    benchmark_csv = tmp_path / "benchmark.csv"
    quality_csv = tmp_path / "quality.csv"
    schema_csv = tmp_path / "schema.csv"

    pd.DataFrame(
        [
            {
                "model_name": "llama3.2:3b",
                "total_latency_s": 1.0,
                "time_to_first_token_s": 0.2,
                "tokens_per_second": 100.0,
                "peak_memory_mb": 12000.0,
            },
            {
                "model_name": "llama3.2:3b",
                "total_latency_s": 2.0,
                "time_to_first_token_s": 0.3,
                "tokens_per_second": 90.0,
                "peak_memory_mb": 12500.0,
            },
        ]
    ).to_csv(benchmark_csv, index=False)
    pd.DataFrame(
        [
            {"model_name": "llama3.2:3b", "quality_score": 4},
            {"model_name": "llama3.2:3b", "quality_score": 3},
        ]
    ).to_csv(quality_csv, index=False)
    pd.DataFrame(
        [
            {"model_name": "llama3.2:3b", "success": True},
            {"model_name": "llama3.2:3b", "success": True},
        ]
    ).to_csv(schema_csv, index=False)

    summary = build_quantization_summary(
        metadata=[
            QuantizationMetadata(
                model_name="llama3.2:3b",
                architecture="llama",
                parameters="3.2B",
                quantization="Q4_K_M",
                size_gb=2.0,
            )
        ],
        benchmark_csv=benchmark_csv,
        quality_csv=quality_csv,
        schema_csv=schema_csv,
    )

    row = summary.iloc[0]
    assert row["quantization"] == "Q4_K_M"
    assert row["avg_latency_s"] == 1.5
    assert row["avg_ttft_s"] == 0.25
    assert row["avg_tokens_per_second"] == 95.0
    assert row["peak_memory_mb"] == 12500.0
    assert row["avg_quality_score"] == 3.5
    assert row["json_success_rate"] == 1.0


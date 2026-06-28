"""Tests for Phase 2 benchmark metrics and chart output."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.benchmark import create_benchmark_charts, run_latency_benchmark, write_benchmark_csv
from app.ollama_client import StreamedGenerateResult
from app.prompts import PHASE_2_PROMPTS


class FakeStreamingClient:
    """Small fake that behaves like the streaming part of OllamaClient."""

    def generate_stream(self, *, model: str, prompt: str, on_token: object, **_: object) -> StreamedGenerateResult:
        on_token("hello")
        return StreamedGenerateResult(
            model=model,
            response=f"hello from {model}: {prompt}",
            prompt_eval_count=11,
            eval_count=7,
            eval_duration_s=0.5,
        )


def test_phase_2_prompt_set_has_30_prompts() -> None:
    assert len(PHASE_2_PROMPTS) == 30
    assert len({prompt.prompt_id for prompt in PHASE_2_PROMPTS}) == 30
    assert {prompt.category for prompt in PHASE_2_PROMPTS} >= {
        "summarization",
        "reasoning",
        "classification",
        "json_extraction",
        "coding",
        "rewriting",
        "instruction_following",
        "multi_step_planning",
    }


def test_run_latency_benchmark_records_phase_2_metrics() -> None:
    results = run_latency_benchmark(
        client=FakeStreamingClient(),
        models=["llama3.2:3b"],
        limit_prompts=1,
        temperature=0.1,
    )

    assert len(results) == 1
    result = results[0]
    assert result.model_name == "llama3.2:3b"
    assert result.prompt_id == "prompt_01"
    assert result.input_tokens == 11
    assert result.output_tokens == 7
    assert result.time_to_first_token_s is not None
    assert result.total_latency_s >= result.time_to_first_token_s
    assert result.tokens_per_second == 14.0
    assert result.memory_before_mb > 0
    assert result.memory_after_mb > 0
    assert result.peak_memory_mb > 0
    assert result.response_text


def test_write_csv_and_create_charts(tmp_path: Path) -> None:
    results = run_latency_benchmark(
        client=FakeStreamingClient(),
        models=["llama3.2:3b", "mistral:7b"],
        limit_prompts=1,
    )
    csv_path = tmp_path / "benchmark_results.csv"
    charts_dir = tmp_path / "charts"

    write_benchmark_csv(results, csv_path)
    chart_paths = create_benchmark_charts(csv_path, charts_dir)

    data = pd.read_csv(csv_path)
    assert list(data["model_name"]) == ["llama3.2:3b", "mistral:7b"]
    assert {path.name for path in chart_paths} == {
        "latency_by_model.png",
        "tokens_per_second_by_model.png",
        "memory_usage_by_model.png",
    }
    assert all(path.exists() for path in chart_paths)

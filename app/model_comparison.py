"""Phase 5 model comparison helpers."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.evaluator import rubric_quality_score
from app.ollama_client import OllamaClient
from app.temperature_study import TEMPERATURE_STUDY_PROMPTS, run_temperature_generation


@dataclass(frozen=True)
class SchemaReliabilityResult:
    """One structured JSON extraction result for model comparison."""

    model_name: str
    prompt_id: str
    success: bool
    first_attempt_schema_valid: bool
    retry_success: bool
    attempts: int
    total_latency_s: float
    error: str | None


def score_benchmark_outputs(benchmark_csv: Path, output_csv: Path) -> pd.DataFrame:
    """Score each benchmark output from 1 to 5 and save the review table."""

    data = pd.read_csv(benchmark_csv)
    rows: list[dict[str, object]] = []
    for row in data.to_dict(orient="records"):
        score, note = rubric_quality_score(
            prompt_category=str(row["prompt_category"]),
            prompt=str(row["prompt"]),
            response=str(row["response_text"]),
        )
        rows.append(
            {
                "model_name": row["model_name"],
                "prompt_id": row["prompt_id"],
                "prompt_category": row["prompt_category"],
                "quality_score": score,
                "quality_note": note,
                "response_text": row["response_text"],
            }
        )

    scores = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_csv, index=False)
    return scores


def run_schema_reliability_check(
    *,
    client: OllamaClient,
    models: list[str],
    temperature: float = 0.0,
) -> list[SchemaReliabilityResult]:
    """Run structured task extraction prompts for each model."""

    results: list[SchemaReliabilityResult] = []
    for model in models:
        for prompt in TEMPERATURE_STUDY_PROMPTS:
            generation = run_temperature_generation(
                client=client,
                model=model,
                prompt=prompt,
                temperature=temperature,
                run=1,
                max_retries=1,
            )
            results.append(
                SchemaReliabilityResult(
                    model_name=model,
                    prompt_id=prompt.prompt_id,
                    success=generation.success,
                    first_attempt_schema_valid=generation.first_attempt_schema_valid,
                    retry_success=(
                        generation.success and not generation.first_attempt_schema_valid
                    ),
                    attempts=generation.attempts,
                    total_latency_s=generation.total_latency_s,
                    error=generation.error,
                )
            )
    return results


def write_schema_reliability_csv(results: list[SchemaReliabilityResult], output_path: Path) -> None:
    """Persist structured-output reliability results."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [result.__dict__ for result in results]
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_comparison_summary(
    *,
    benchmark_csv: Path,
    quality_csv: Path,
    schema_csv: Path,
) -> pd.DataFrame:
    """Merge benchmark, quality, and schema metrics by model."""

    benchmark = pd.read_csv(benchmark_csv)
    quality = pd.read_csv(quality_csv)
    schema = pd.read_csv(schema_csv)

    benchmark_summary = (
        benchmark.groupby("model_name")
        .agg(
            avg_latency_s=("total_latency_s", "mean"),
            avg_tokens_per_second=("tokens_per_second", "mean"),
            peak_memory_mb=("peak_memory_mb", "max"),
        )
        .reset_index()
    )
    quality_summary = (
        quality.groupby("model_name")
        .agg(avg_quality_score=("quality_score", "mean"))
        .reset_index()
    )
    schema_summary = (
        schema.groupby("model_name")
        .agg(
            json_success_rate=("success", "mean"),
            retry_success_count=("retry_success", "sum"),
            retry_attempt_count=("first_attempt_schema_valid", lambda values: int((~values).sum())),
        )
        .reset_index()
    )
    schema_summary["retry_success_rate"] = schema_summary.apply(
        lambda row: (
            row["retry_success_count"] / row["retry_attempt_count"]
            if row["retry_attempt_count"]
            else None
        ),
        axis=1,
    )

    summary = benchmark_summary.merge(quality_summary, on="model_name").merge(
        schema_summary,
        on="model_name",
    )
    return summary.round(
        {
            "avg_latency_s": 4,
            "avg_tokens_per_second": 4,
            "peak_memory_mb": 2,
            "avg_quality_score": 2,
            "json_success_rate": 4,
            "retry_success_rate": 4,
        }
    )


def write_summary_csv(summary: pd.DataFrame, output_path: Path) -> None:
    """Persist the merged model comparison summary."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)


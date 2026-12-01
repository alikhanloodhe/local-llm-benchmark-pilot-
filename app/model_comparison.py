"""Model comparison: quality scoring, summary with CIs, paired comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from app.evaluator import evaluate_response
from app.prompts import PROMPTS_BY_ID
from app.stats import all_pairwise, bootstrap_ci, summarize_metric


QUALITY_METRICS = ["overall_score", "correctness_rate", "constraint_rate", "coverage_rate"]


def score_benchmark_outputs(benchmark_csv: Path, output_csv: Path) -> pd.DataFrame:
    """Run every response through its prompt's checks and save one row per response."""

    data = pd.read_csv(benchmark_csv)
    rows: list[dict[str, object]] = []
    for row in data.to_dict(orient="records"):
        prompt = PROMPTS_BY_ID.get(str(row["prompt_id"]))
        if prompt is None:  # custom prompts have no checks
            continue
        response = "" if pd.isna(row["response_text"]) else str(row["response_text"])
        result = evaluate_response(prompt, response)
        rows.append(
            {
                "model_name": row["model_name"],
                "prompt_id": row["prompt_id"],
                "prompt_category": row["prompt_category"],
                "run": row.get("run", 1),
                "overall_score": result.overall_score,
                "correctness_rate": result.correctness_rate,
                "constraint_rate": result.constraint_rate,
                "coverage_rate": result.coverage_rate,
                "all_correct": result.all_correct,
                "checks_passed": result.checks_passed,
                "checks_evaluated": result.checks_evaluated,
                "failed_checks": ";".join(result.failed_checks),
                "check_results": json.dumps(result.check_results),
                "truncated": row.get("truncated"),
                "response_text": response,
            }
        )
    scores = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_csv, index=False)
    return scores


def _ci_columns(data: pd.DataFrame, value: str, prefix: str, statistic=np.mean) -> pd.DataFrame:
    summary = summarize_metric(data, value, statistic=statistic)
    if summary.empty:
        return pd.DataFrame(columns=["model_name"])
    return summary.rename(
        columns={
            f"{value}_estimate": prefix,
            f"{value}_ci_low": f"{prefix}_ci_low",
            f"{value}_ci_high": f"{prefix}_ci_high",
        }
    )[["model_name", prefix, f"{prefix}_ci_low", f"{prefix}_ci_high"]]


def build_comparison_summary(
    *,
    benchmark_csv: Path,
    quality_csv: Path,
    extraction_csv: Path | None = None,
) -> pd.DataFrame:
    """One row per model. Every CI is a 95% bootstrap over prompts."""

    benchmark = pd.read_csv(benchmark_csv)
    quality = pd.read_csv(quality_csv)

    perf = benchmark.groupby("model_name").agg(
        n_responses=("prompt_id", "size"),
        n_prompts=("prompt_id", "nunique"),
        repeats=("run", "nunique"),
        median_latency_s=("total_latency_s", "median"),
        mean_output_tokens=("output_tokens", "mean"),
        truncated_responses=("truncated", lambda s: int(s.fillna(False).astype(bool).sum())),
        cold_load_responses=("cold_load", lambda s: int(s.fillna(False).astype(bool).sum())),
    ).reset_index()
    benchmark = benchmark.assign(ms_per_output_token=1000 * benchmark["total_latency_s"] / benchmark["output_tokens"].clip(lower=1))

    parts = [
        perf,
        _ci_columns(benchmark, "tokens_per_second", "decode_tps"),
        _ci_columns(benchmark, "time_to_first_token_s", "ttft_median_s", statistic=np.median),
        _ci_columns(benchmark, "total_latency_s", "mean_latency_s"),
        _ci_columns(benchmark, "ms_per_output_token", "ms_per_token"),
    ]
    if "prefill_tokens_per_second" in benchmark and benchmark["prefill_tokens_per_second"].notna().any():
        parts.append(benchmark.groupby("model_name")["prefill_tokens_per_second"].median().rename("prefill_tps_median").reset_index())
    for column, name in (("model_resident_mb", "model_resident_mb"), ("model_vram_mb", "model_vram_mb"), ("ollama_rss_peak_mb", "ollama_rss_peak_mb")):
        if column in benchmark and benchmark[column].notna().any():
            agg = "max" if column == "ollama_rss_peak_mb" else "median"
            parts.append(benchmark.groupby("model_name")[column].agg(agg).rename(name).reset_index())

    for metric in QUALITY_METRICS:
        parts.append(_ci_columns(quality, metric, metric))
    all_correct = quality.dropna(subset=["all_correct"]).assign(all_correct=lambda d: d["all_correct"].astype(float))
    parts.append(_ci_columns(all_correct, "all_correct", "fully_correct_rate"))

    if extraction_csv is not None and Path(extraction_csv).exists():
        extraction = pd.read_csv(extraction_csv)
        parts.append(_extraction_columns(extraction))

    summary = parts[0]
    for part in parts[1:]:
        if not part.empty:
            summary = summary.merge(part, on="model_name", how="left")
    return summary.round(4)


def _extraction_columns(extraction: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in extraction.groupby("model_name"):
        row: dict[str, object] = {"model_name": model}
        for mode, part in group.groupby("mode"):
            retried = part[~part["first_attempt_valid"].astype(bool)]
            per_prompt = part.groupby("prompt_id")["all_fields_correct"].mean().to_numpy()
            point, lo, hi = bootstrap_ci(per_prompt)
            grounded = part["due_date_grounded"].dropna().astype(bool)
            row.update(
                {
                    f"{mode}_first_attempt_valid": part["first_attempt_valid"].mean(),
                    f"{mode}_final_valid": part["success"].mean(),
                    f"{mode}_retries": int(len(retried)),
                    f"{mode}_retry_recovery": retried["success"].mean() if len(retried) else None,
                    f"{mode}_accuracy": point,
                    f"{mode}_accuracy_ci_low": lo,
                    f"{mode}_accuracy_ci_high": hi,
                    f"{mode}_hallucinated_due_date": (1 - grounded.mean()) if len(grounded) else None,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def quality_by_category(quality: pd.DataFrame, metric: str = "overall_score") -> pd.DataFrame:
    return (
        quality.groupby(["prompt_category", "model_name"])[metric]
        .mean()
        .unstack("model_name")
        .round(3)
        .reset_index()
    )


def pairwise_comparisons(
    *,
    benchmark_csv: Path,
    quality_csv: Path,
    models: Sequence[str],
) -> pd.DataFrame:
    """Paired (same-prompt) differences between every pair of models."""

    benchmark = pd.read_csv(benchmark_csv)
    quality = pd.read_csv(quality_csv)
    speed = all_pairwise(benchmark, ["tokens_per_second", "time_to_first_token_s"], models)
    qual = all_pairwise(quality, ["overall_score", "correctness_rate"], models)
    return pd.concat([speed, qual], ignore_index=True).round(4)


def write_summary_csv(summary: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)

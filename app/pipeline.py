"""One code path that runs a full comparison for any list of models.

Used by the model comparison and by the quantization study, so both are
measured identically. Outputs (all inside `out_dir`):

    benchmark_results.csv    one row per (model, prompt, repetition)
    blocks.csv               one row per model block (load time, idle memory)
    quality_scores.csv       check results for every response
    extraction_results.csv   structured-extraction generations
    summary.csv              one row per model, with 95% CIs
    pairwise.csv             paired model-vs-model differences
    charts/*.png
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.benchmark import create_benchmark_charts, format_progress, run_latency_benchmark, write_benchmark_csv
from app.extraction_eval import MODES, run_extraction_suite, write_extraction_results
from app.model_comparison import build_comparison_summary, pairwise_comparisons, score_benchmark_outputs, write_summary_csv
from app.ollama_client import OllamaClient
from app.runtime import GenerationConfig


@dataclass
class PipelineOutputs:
    out_dir: Path
    benchmark_csv: Path
    blocks_csv: Path
    quality_csv: Path
    extraction_csv: Path
    summary_csv: Path
    pairwise_csv: Path
    charts_dir: Path
    summary: pd.DataFrame
    pairwise: pd.DataFrame

    @classmethod
    def paths(cls, out_dir: Path) -> dict[str, Path]:
        return {
            "benchmark_csv": out_dir / "benchmark_results.csv",
            "blocks_csv": out_dir / "blocks.csv",
            "quality_csv": out_dir / "quality_scores.csv",
            "extraction_csv": out_dir / "extraction_results.csv",
            "summary_csv": out_dir / "summary.csv",
            "pairwise_csv": out_dir / "pairwise.csv",
            "charts_dir": out_dir / "charts",
        }


def run_comparison_pipeline(
    *,
    client: OllamaClient,
    models: Sequence[str],
    out_dir: Path,
    config: GenerationConfig,
    repeats: int = 3,
    temperature: float = 0.2,
    extraction_runs: int = 3,
    extraction_modes: Sequence[str] = MODES,
    shuffle_seed: int = 0,
) -> PipelineOutputs:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = PipelineOutputs.paths(out_dir)

    blocks: list[dict[str, object]] = []
    benchmark = run_latency_benchmark(
        client=client,
        models=models,
        repeat=repeats,
        temperature=temperature,
        config=config,
        shuffle_seed=shuffle_seed,
        on_result=lambda result: print(format_progress(result)),
        block_log=blocks,
    )
    write_benchmark_csv(benchmark, paths["benchmark_csv"])
    pd.DataFrame(blocks).to_csv(paths["blocks_csv"], index=False)
    create_benchmark_charts(paths["benchmark_csv"], paths["charts_dir"], model_order=models)

    # Structured extraction at temperature 0 in both decoding modes.
    extraction = run_extraction_suite(
        client=client,
        models=models,
        temperatures=(0.0,),
        modes=extraction_modes,
        runs=extraction_runs,
        config=config,
        shuffle_seed=shuffle_seed,
    )
    write_extraction_results(extraction, paths["extraction_csv"])
    client.unload_all()

    return summarize_pipeline(out_dir, models)


def summarize_pipeline(out_dir: Path, models: Sequence[str]) -> PipelineOutputs:
    """(Re)compute scores and summaries from saved CSVs - no model calls.

    This lets you re-score an existing run after changing a check, and is
    what makes every number in the report reproducible from the raw CSVs.
    """

    paths = PipelineOutputs.paths(out_dir)
    score_benchmark_outputs(paths["benchmark_csv"], paths["quality_csv"])
    summary = build_comparison_summary(
        benchmark_csv=paths["benchmark_csv"],
        quality_csv=paths["quality_csv"],
        extraction_csv=paths["extraction_csv"],
    )
    if paths["blocks_csv"].exists() and paths["blocks_csv"].stat().st_size > 0:
        blocks = pd.read_csv(paths["blocks_csv"])
        if "load_s" in blocks:
            load = blocks.groupby("model_name")["load_s"].median().rename("load_time_s_median").reset_index()
            summary = summary.merge(load, on="model_name", how="left")
    order = {model: index for index, model in enumerate(models)}
    summary = summary.sort_values("model_name", key=lambda s: s.map(order)).reset_index(drop=True)
    write_summary_csv(summary, paths["summary_csv"])

    pairwise = pairwise_comparisons(
        benchmark_csv=paths["benchmark_csv"], quality_csv=paths["quality_csv"], models=list(models)
    )
    pairwise.to_csv(paths["pairwise_csv"], index=False)
    return PipelineOutputs(out_dir=out_dir, summary=summary, pairwise=pairwise, **paths)

"""Latency, throughput, and memory helpers for local model benchmarking."""

from __future__ import annotations

import csv
from pathlib import Path
import threading
from time import perf_counter
from typing import Iterable

import matplotlib
import pandas as pd
import psutil

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.ollama_client import OllamaClient
from app.prompts import BenchmarkPrompt, PHASE_2_PROMPTS
from app.schemas import BenchmarkResult


BYTES_PER_MEGABYTE = 1024 * 1024
MEMORY_SAMPLE_INTERVAL_S = 0.02


def estimate_tokens(text: str) -> int:
    """Estimate tokens with a simple word count.

    This keeps the benchmark dependency-light for Phase 2. Later phases can swap
    this function for model-specific tokenization without changing CSV columns.
    """

    return len(text.split())


class MemorySampler:
    """Sample system memory in the background while a prompt is running."""

    def __init__(self, interval_s: float = MEMORY_SAMPLE_INTERVAL_S) -> None:
        self.interval_s = interval_s
        self.samples_mb: list[float] = []
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._sample_until_stopped, daemon=True)

    def __enter__(self) -> "MemorySampler":
        self.samples_mb.append(current_memory_used_mb())
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop_event.set()
        self._thread.join()
        self.samples_mb.append(current_memory_used_mb())

    @property
    def peak_mb(self) -> float:
        return max(self.samples_mb) if self.samples_mb else current_memory_used_mb()

    def _sample_until_stopped(self) -> None:
        while not self._stop_event.wait(self.interval_s):
            self.samples_mb.append(current_memory_used_mb())


def current_memory_used_mb() -> float:
    """Return total system memory currently used, in megabytes."""

    return psutil.virtual_memory().used / BYTES_PER_MEGABYTE


def make_custom_prompts(prompts: list[str]) -> list[BenchmarkPrompt]:
    """Wrap ad hoc prompt strings in benchmark metadata."""

    return [
        BenchmarkPrompt(
            prompt_id=f"custom_{index:02d}",
            category="custom",
            text=prompt,
        )
        for index, prompt in enumerate(prompts, start=1)
    ]


def selected_prompts(
    *,
    prompts: list[str] | None = None,
    limit_prompts: int | None = None,
) -> list[BenchmarkPrompt]:
    """Return either custom prompts or the Phase 2 prompt set."""

    prompt_set = make_custom_prompts(prompts) if prompts else list(PHASE_2_PROMPTS)
    if limit_prompts is not None:
        return prompt_set[:limit_prompts]
    return prompt_set


def run_latency_benchmark(
    *,
    client: OllamaClient,
    model: str | None = None,
    models: list[str] | None = None,
    prompts: list[str] | None = None,
    limit_prompts: int | None = None,
    repeat: int = 1,
    temperature: float = 0.2,
) -> list[BenchmarkResult]:
    """Run the Phase 2 sequential benchmark against one or more models."""

    model_names = models or ([model] if model else ["llama3.2:3b"])
    prompt_set = selected_prompts(prompts=prompts, limit_prompts=limit_prompts)
    results: list[BenchmarkResult] = []

    for model_name in model_names:
        for prompt_item in prompt_set:
            for run_number in range(1, repeat + 1):
                memory_before_mb = current_memory_used_mb()
                request_start = perf_counter()
                first_token_time: float | None = None

                def capture_first_token(_: str) -> None:
                    nonlocal first_token_time
                    if first_token_time is None:
                        first_token_time = perf_counter()

                with MemorySampler() as memory_sampler:
                    response = client.generate_stream(
                        model=model_name,
                        prompt=prompt_item.text,
                        temperature=temperature,
                        on_token=capture_first_token,
                    )

                response_end = perf_counter()
                memory_after_mb = current_memory_used_mb()

                total_latency_s = response_end - request_start
                time_to_first_token_s = (
                    first_token_time - request_start if first_token_time is not None else None
                )
                output_tokens = response.eval_count or estimate_tokens(response.response)
                input_tokens = response.prompt_eval_count or estimate_tokens(prompt_item.text)
                generation_time_s = (
                    response.eval_duration_s
                    if response.eval_duration_s and response.eval_duration_s > 0
                    else total_latency_s - (time_to_first_token_s or 0.0)
                )
                tokens_per_second = output_tokens / max(generation_time_s, 0.001)

                results.append(
                    BenchmarkResult(
                        model_name=model_name,
                        prompt_id=prompt_item.prompt_id,
                        prompt_category=prompt_item.category,
                        prompt=prompt_item.text,
                        run=run_number,
                        temperature=temperature,
                        input_tokens=input_tokens,
                        prompt_length_chars=len(prompt_item.text),
                        output_tokens=output_tokens,
                        time_to_first_token_s=(
                            round(time_to_first_token_s, 4)
                            if time_to_first_token_s is not None
                            else None
                        ),
                        total_latency_s=round(total_latency_s, 4),
                        tokens_per_second=round(tokens_per_second, 4),
                        memory_before_mb=round(memory_before_mb, 2),
                        memory_after_mb=round(memory_after_mb, 2),
                        peak_memory_mb=round(memory_sampler.peak_mb, 2),
                        response_text=response.response.strip(),
                    )
                )

    return results


def write_benchmark_csv(results: list[BenchmarkResult], output_path: Path) -> None:
    """Persist benchmark results as CSV for later analysis in pandas."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [result.model_dump() for result in results]
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def append_benchmark_csv(results: list[BenchmarkResult], output_path: Path) -> None:
    """Append benchmark results to a CSV log, creating it when needed."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [result.model_dump() for result in results]
    if not rows:
        return

    file_exists = output_path.exists() and output_path.stat().st_size > 0
    with output_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def read_benchmark_csv(input_path: Path) -> list[BenchmarkResult]:
    """Load benchmark rows from CSV for the API results endpoint."""

    if not input_path.exists() or input_path.stat().st_size == 0:
        return []

    data = pd.read_csv(input_path)
    data = data.where(pd.notna(data), None)
    return [BenchmarkResult(**row) for row in data.to_dict(orient="records")]


def create_benchmark_charts(csv_path: Path, charts_dir: Path) -> list[Path]:
    """Create Phase 2 chart PNGs from a benchmark CSV."""

    charts_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(csv_path)
    if data.empty:
        return []

    chart_specs = [
        (
            "total_latency_s",
            "latency_by_model.png",
            "Average Total Latency by Model",
            "Latency (seconds)",
        ),
        (
            "tokens_per_second",
            "tokens_per_second_by_model.png",
            "Average Tokens Per Second by Model",
            "Tokens per second",
        ),
        (
            "peak_memory_mb",
            "memory_usage_by_model.png",
            "Average Peak Memory Usage by Model",
            "Memory used (MB)",
        ),
    ]

    created: list[Path] = []
    for column, filename, title, ylabel in chart_specs:
        output_path = charts_dir / filename
        _bar_chart_by_model(data, column, title, ylabel, output_path)
        created.append(output_path)

    return created


def _bar_chart_by_model(
    data: pd.DataFrame,
    column: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    grouped = data.groupby("model_name")[column].mean().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    grouped.plot(kind="bar", ax=ax, color="#2f6f73")
    ax.set_title(title)
    ax.set_xlabel("Model")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def print_benchmark_summary(results: Iterable[BenchmarkResult]) -> None:
    """Print compact progress output for command-line benchmark runs."""

    for result in results:
        ttft = (
            f"{result.time_to_first_token_s:.2f}s"
            if result.time_to_first_token_s is not None
            else "n/a"
        )
        print(
            f"{result.model_name} {result.prompt_id} run {result.run}: "
            f"latency={result.total_latency_s:.2f}s, "
            f"ttft={ttft}, "
            f"speed={result.tokens_per_second:.2f} tok/s, "
            f"peak_memory={result.peak_memory_mb:.0f} MB"
        )

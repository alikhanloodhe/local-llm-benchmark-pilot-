"""Latency, throughput, and memory benchmarking for local Ollama models.

Run design (v2):

- Randomized block design. For each repetition r = 1..R the model order is
  shuffled; each model then runs as one block: unload every model, load this
  one with an untimed warm-up request, then run all prompts in a shuffled
  order. This counterbalances order/thermal effects across models and keeps
  memory measurements isolated to one model at a time.
- Warm-up means load time never leaks into TTFT. Load time is reported
  separately (`load_s` per block); any measured request that still reports a
  load is flagged `cold_load=True`.
- Fixed generation settings for all models (`GenerationConfig`): num_ctx,
  num_predict cap, and per-repetition seed.
- Speed is reported as decode tokens/sec from Ollama's own counters
  (eval_count / eval_duration). Total latency depends on how many tokens a
  model chooses to write, so it is reported alongside output length and is
  not, by itself, a speed comparison.

Memory (v1 used whole-machine RAM, which included every other app):

- model_resident_mb: Ollama's accounting from GET /api/ps (weights + KV cache
  + graph). Primary metric.
- ollama_rss_peak_mb: peak summed RSS of Ollama processes during generation.
- system_memory_used_mb: whole-machine used RAM. Context only.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import csv
from pathlib import Path
import random
import threading
from time import perf_counter

import matplotlib
import pandas as pd
import psutil

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.ollama_client import OllamaClient, OllamaError  # noqa: F401  (re-exported for callers)
from app.prompts import BenchmarkPrompt, PHASE_2_PROMPTS
from app.runtime import GenerationConfig
from app.schemas import BenchmarkResult
from app.stats import summarize_metric


BYTES_PER_MB = 1024 * 1024
MEMORY_SAMPLE_INTERVAL_S = 0.05
WARMUP_PROMPT = "Reply with the single word: ready"
COLD_LOAD_THRESHOLD_S = 0.5


def estimate_tokens(text: str) -> int:
    """Whitespace word count. Only a fallback when Ollama returns no counts."""

    return len(text.split())


# ---------------------------------------------------------------------- #
# Memory probes
# ---------------------------------------------------------------------- #
def system_memory_used_mb() -> float:
    """Whole-machine used memory. Context only - never attribute to a model."""

    return psutil.virtual_memory().used / BYTES_PER_MB


def ollama_rss_mb() -> float | None:
    """Summed RSS of every process whose name contains 'ollama'."""

    total = 0
    found = False
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if "ollama" in name and proc.info.get("memory_info") is not None:
                total += proc.info["memory_info"].rss
                found = True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return total / BYTES_PER_MB if found else None


class OllamaMemorySampler:
    """Sample Ollama process RSS in a background thread during a request."""

    def __init__(self, interval_s: float = MEMORY_SAMPLE_INTERVAL_S) -> None:
        self.interval_s = interval_s
        self.samples_mb: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> "OllamaMemorySampler":
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()

    @property
    def peak_mb(self) -> float | None:
        return max(self.samples_mb) if self.samples_mb else None

    def _sample(self) -> None:
        value = ollama_rss_mb()
        if value is not None:
            self.samples_mb.append(value)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()


def resident_memory_mb(client: OllamaClient, model: str) -> tuple[float | None, float | None]:
    """(total, GPU) MB that Ollama reports for `model` in GET /api/ps."""

    try:
        running = client.list_running()
    except (OllamaError, AttributeError):
        return (None, None)
    for item in running:
        if item.name == model or item.name == f"{model}:latest" or item.name.split(":latest")[0] == model:
            return (item.size_bytes / BYTES_PER_MB, item.size_vram_bytes / BYTES_PER_MB)
    return (None, None)


# ---------------------------------------------------------------------- #
# Prompt selection
# ---------------------------------------------------------------------- #
def make_custom_prompts(prompts: list[str]) -> list[BenchmarkPrompt]:
    return [
        BenchmarkPrompt(prompt_id=f"custom_{index:02d}", category="custom", text=prompt)
        for index, prompt in enumerate(prompts, start=1)
    ]


def selected_prompts(*, prompts: list[str] | None = None, limit_prompts: int | None = None) -> list[BenchmarkPrompt]:
    prompt_set = make_custom_prompts(prompts) if prompts else list(PHASE_2_PROMPTS)
    return prompt_set[:limit_prompts] if limit_prompts is not None else prompt_set


# ---------------------------------------------------------------------- #
# Benchmark
# ---------------------------------------------------------------------- #
def warm_up(client: OllamaClient, model: str, config: GenerationConfig) -> float | None:
    """Load the model with an untimed request; return Ollama's load duration (s)."""

    response = client.generate(
        model=model,
        prompt=WARMUP_PROMPT,
        temperature=0.0,
        stream=False,
        options={**config.options(run=1), "num_predict": 8},
        keep_alive=config.keep_alive,
    )
    return response.load_duration_s


def measure_one(
    *,
    client: OllamaClient,
    model: str,
    prompt_item: BenchmarkPrompt,
    run: int,
    temperature: float,
    config: GenerationConfig,
    block_position: int | None = None,
    prompt_position: int | None = None,
) -> BenchmarkResult:
    system_before = system_memory_used_mb()
    request_start = perf_counter()
    first_token_time: float | None = None

    def capture_first_token(_: str) -> None:
        nonlocal first_token_time
        if first_token_time is None:
            first_token_time = perf_counter()

    with OllamaMemorySampler() as sampler:
        response = client.generate_stream(
            model=model,
            prompt=prompt_item.text,
            temperature=temperature,
            options=config.options(run=run),
            keep_alive=config.keep_alive,
            on_token=capture_first_token,
        )
    response_end = perf_counter()
    resident_mb, vram_mb = resident_memory_mb(client, model)

    total_latency_s = response_end - request_start
    ttft_s = first_token_time - request_start if first_token_time is not None else None
    output_tokens = response.eval_count or estimate_tokens(response.response)
    input_tokens = response.prompt_eval_count or estimate_tokens(prompt_item.text)
    decode_time_s = (
        response.eval_duration_s
        if response.eval_duration_s and response.eval_duration_s > 0
        else total_latency_s - (ttft_s or 0.0)
    )
    prefill_tps = (
        response.prompt_eval_count / response.prompt_eval_duration_s
        if response.prompt_eval_count and response.prompt_eval_duration_s
        else None
    )
    load_s = response.load_duration_s

    return BenchmarkResult(
        model_name=model,
        prompt_id=prompt_item.prompt_id,
        prompt_category=prompt_item.category,
        prompt=prompt_item.text,
        run=run,
        temperature=temperature,
        seed=config.seed_for_run(run),
        num_ctx=config.num_ctx,
        num_predict=config.num_predict,
        block_position=block_position,
        prompt_position=prompt_position,
        input_tokens=input_tokens,
        prompt_length_chars=len(prompt_item.text),
        output_tokens=output_tokens,
        time_to_first_token_s=round(ttft_s, 4) if ttft_s is not None else None,
        total_latency_s=round(total_latency_s, 4),
        tokens_per_second=round(output_tokens / max(decode_time_s, 0.001), 4),
        prefill_tokens_per_second=round(prefill_tps, 2) if prefill_tps else None,
        load_duration_s=round(load_s, 4) if load_s is not None else None,
        cold_load=bool(load_s is not None and load_s > COLD_LOAD_THRESHOLD_S),
        done_reason=response.done_reason,
        truncated=response.done_reason == "length" if response.done_reason else None,
        model_resident_mb=round(resident_mb, 1) if resident_mb is not None else None,
        model_vram_mb=round(vram_mb, 1) if vram_mb is not None else None,
        ollama_rss_peak_mb=round(sampler.peak_mb, 1) if sampler.peak_mb is not None else None,
        system_memory_used_mb=round(system_before, 1),
        response_text=response.response.strip(),
    )


def run_latency_benchmark(
    *,
    client: OllamaClient,
    model: str | None = None,
    models: Sequence[str] | None = None,
    prompts: list[str] | None = None,
    prompt_items: Sequence[BenchmarkPrompt] | None = None,
    limit_prompts: int | None = None,
    repeat: int = 1,
    temperature: float = 0.2,
    config: GenerationConfig | None = None,
    warmup: bool = True,
    isolate_models: bool = True,
    shuffle: bool = True,
    shuffle_seed: int = 0,
    on_result: Callable[[BenchmarkResult], None] | None = None,
    block_log: list[dict[str, object]] | None = None,
) -> list[BenchmarkResult]:
    """Run the randomized-block benchmark. See module docstring for the design."""

    config = config or GenerationConfig()
    model_names = list(models or ([model] if model else ["llama3.2:3b"]))
    prompt_set = list(prompt_items) if prompt_items is not None else selected_prompts(prompts=prompts, limit_prompts=limit_prompts)
    rng = random.Random(shuffle_seed)
    results: list[BenchmarkResult] = []

    for run in range(1, repeat + 1):
        order = model_names[:]
        if shuffle:
            rng.shuffle(order)
        for block_position, model_name in enumerate(order, start=1):
            if isolate_models:
                client.unload_all()
            load_s = warm_up(client, model_name, config) if warmup else None
            idle_resident, _ = resident_memory_mb(client, model_name)
            if block_log is not None:
                block_log.append(
                    {"run": run, "block_position": block_position, "model_name": model_name,
                     "load_s": load_s, "resident_mb_after_load": idle_resident}
                )

            prompt_order = prompt_set[:]
            if shuffle:
                rng.shuffle(prompt_order)
            for prompt_position, prompt_item in enumerate(prompt_order, start=1):
                result = measure_one(
                    client=client,
                    model=model_name,
                    prompt_item=prompt_item,
                    run=run,
                    temperature=temperature,
                    config=config,
                    block_position=block_position,
                    prompt_position=prompt_position,
                )
                results.append(result)
                if on_result is not None:
                    on_result(result)

    if isolate_models:
        client.unload_all()
    return results


# ---------------------------------------------------------------------- #
# CSV I/O
# ---------------------------------------------------------------------- #
def write_benchmark_csv(results: list[BenchmarkResult], output_path: Path) -> None:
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
    if not input_path.exists() or input_path.stat().st_size == 0:
        return []
    data = pd.read_csv(input_path)
    data = data.astype(object).where(pd.notna(data), None)
    known = set(BenchmarkResult.model_fields)
    return [BenchmarkResult(**{k: v for k, v in row.items() if k in known}) for row in data.to_dict(orient="records")]


# ---------------------------------------------------------------------- #
# Charts
# ---------------------------------------------------------------------- #
# Categorical slots in fixed order (validated reference palette); a model keeps
# its color across every chart because colors follow the order models were given.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"

CHART_SPECS = [
    ("tokens_per_second", "decode_tokens_per_second.png", "Decode speed (higher is better)", "Tokens per second", "mean"),
    ("time_to_first_token_s", "time_to_first_token.png", "Time to first token (lower is better)", "Seconds (median per prompt)", "median"),
    ("total_latency_s", "total_latency.png", "End-to-end latency (lower is better; depends on output length)", "Seconds", "mean"),
    ("model_resident_mb", "model_resident_memory.png", "Model resident memory, Ollama /api/ps (lower is better)", "MB", "mean"),
]


def create_benchmark_charts(csv_path: Path, charts_dir: Path, model_order: Sequence[str] | None = None) -> list[Path]:
    """Bar charts of per-model estimates with 95% bootstrap CIs (over prompts)."""

    import numpy as np

    charts_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(csv_path)
    if data.empty:
        return []
    models = list(model_order or dict.fromkeys(data["model_name"]))
    colors = {model: SERIES_COLORS[i % len(SERIES_COLORS)] for i, model in enumerate(models)}

    created: list[Path] = []
    for column, filename, title, ylabel, stat in CHART_SPECS:
        if column not in data or data[column].dropna().empty:
            continue
        summary = summarize_metric(data, column, statistic=np.median if stat == "median" else np.mean)
        summary = summary.set_index("model_name").reindex([m for m in models if m in set(summary["model_name"])])
        estimates = summary[f"{column}_estimate"]
        lower = estimates - summary[f"{column}_ci_low"]
        upper = summary[f"{column}_ci_high"] - estimates

        fig, ax = plt.subplots(figsize=(7.5, 4.5), facecolor=SURFACE)
        ax.set_facecolor(SURFACE)
        positions = range(len(estimates))
        ax.bar(
            positions, estimates, width=0.55,
            color=[colors[m] for m in estimates.index], edgecolor=SURFACE, linewidth=2, zorder=2,
        )
        ax.errorbar(positions, estimates, yerr=[lower, upper], fmt="none", ecolor=TEXT_PRIMARY, elinewidth=1.2, capsize=5, zorder=3)
        top = float(estimates.max())
        label_format = "{:,.0f}" if top >= 1000 else "{:,.1f}" if top >= 10 else "{:,.3f}"
        for x, value in zip(positions, estimates):
            ax.annotate(label_format.format(value), (x, value), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9, color=TEXT_SECONDARY)
        ax.set_xticks(list(positions), list(estimates.index), color=TEXT_PRIMARY)
        ax.set_title(title, loc="left", fontsize=11, color=TEXT_PRIMARY)
        ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
        ax.tick_params(colors=TEXT_SECONDARY, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.text(0, -0.16, "Error bars: 95% bootstrap CI over prompts", transform=ax.transAxes, fontsize=8, color=TEXT_SECONDARY)
        fig.tight_layout()
        output_path = charts_dir / filename
        fig.savefig(output_path, dpi=160, facecolor=SURFACE)
        plt.close(fig)
        created.append(output_path)
    return created


def print_benchmark_summary(results: Iterable[BenchmarkResult]) -> None:
    for result in results:
        print(format_progress(result))


def format_progress(result: BenchmarkResult) -> str:
    ttft = f"{result.time_to_first_token_s:.2f}s" if result.time_to_first_token_s is not None else "n/a"
    resident = f"{result.model_resident_mb:,.0f} MB" if result.model_resident_mb is not None else "n/a"
    return (
        f"[bench] run {result.run} {result.model_name} {result.prompt_id}: "
        f"latency={result.total_latency_s:.2f}s ttft={ttft} decode={result.tokens_per_second:.1f} tok/s "
        f"out={result.output_tokens} resident={resident}"
        + (" [TRUNCATED]" if result.truncated else "")
        + (" [COLD LOAD]" if result.cold_load else "")
    )

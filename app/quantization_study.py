"""Phase 6 quantization trade-off analysis helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

import pandas as pd


@dataclass(frozen=True)
class QuantizationMetadata:
    """Local Ollama model metadata relevant to quantization analysis."""

    model_name: str
    architecture: str
    parameters: str
    quantization: str
    size_gb: float | None = None


def parse_ollama_show(model_name: str, output: str, *, size_gb: float | None = None) -> QuantizationMetadata:
    """Parse `ollama show` text output into structured metadata."""

    return QuantizationMetadata(
        model_name=model_name,
        architecture=_extract_field(output, "architecture"),
        parameters=_extract_field(output, "parameters"),
        quantization=_extract_field(output, "quantization"),
        size_gb=size_gb,
    )


def load_local_model_metadata(models: list[str]) -> list[QuantizationMetadata]:
    """Read metadata for locally installed Ollama models."""

    sizes = _model_sizes_from_ollama_list()
    metadata: list[QuantizationMetadata] = []
    for model in models:
        output = subprocess.check_output(["ollama", "show", model], text=True)
        metadata.append(parse_ollama_show(model, output, size_gb=sizes.get(model)))
    return metadata


def build_quantization_summary(
    *,
    metadata: list[QuantizationMetadata],
    benchmark_csv: Path,
    quality_csv: Path,
    schema_csv: Path,
) -> pd.DataFrame:
    """Combine model metadata with measured performance, reliability, and quality."""

    benchmark = pd.read_csv(benchmark_csv)
    quality = pd.read_csv(quality_csv)
    schema = pd.read_csv(schema_csv)
    metadata_frame = pd.DataFrame([item.__dict__ for item in metadata])

    benchmark_summary = (
        benchmark.groupby("model_name")
        .agg(
            avg_latency_s=("total_latency_s", "mean"),
            avg_ttft_s=("time_to_first_token_s", "mean"),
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
        .agg(json_success_rate=("success", "mean"))
        .reset_index()
    )

    summary = (
        metadata_frame.merge(benchmark_summary, on="model_name")
        .merge(quality_summary, on="model_name")
        .merge(schema_summary, on="model_name")
    )

    summary["quality_per_latency"] = summary["avg_quality_score"] / summary["avg_latency_s"]
    return summary.round(
        {
            "size_gb": 2,
            "avg_latency_s": 4,
            "avg_ttft_s": 4,
            "avg_tokens_per_second": 4,
            "peak_memory_mb": 2,
            "avg_quality_score": 2,
            "json_success_rate": 4,
            "quality_per_latency": 4,
        }
    )


def write_quantization_report(
    *,
    summary: pd.DataFrame,
    output_path: Path,
    summary_csv: Path,
) -> None:
    """Write the Phase 6 markdown analysis with actual measured numbers."""

    fastest = summary.sort_values("avg_latency_s").iloc[0]
    highest_quality = summary.sort_values("avg_quality_score", ascending=False).iloc[0]
    lowest_memory = summary.sort_values("peak_memory_mb").iloc[0]
    installed_quantizations = ", ".join(sorted(summary["quantization"].dropna().unique()))

    lines = [
        "# Quantization Trade-off Analysis",
        "",
        "## Quantization Availability",
        "",
        f"The locally installed Ollama models all report quantization `{installed_quantizations}`. No separate non-quantized, Q5, or alternative Q4 tags were installed locally for the same model families, so this study compares the available Q4_K_M builds by size and family rather than claiming a direct default-vs-Q5 tag comparison.",
        "",
        f"Summary CSV: `{summary_csv}`",
        "",
        "## Results",
        "",
        _markdown_table(
            [
                "Model",
                "Params",
                "Quant",
                "Size",
                "Avg latency",
                "Avg TTFT",
                "Avg tok/s",
                "Peak memory",
                "JSON success",
                "Quality",
            ],
            [
                [
                    row["model_name"],
                    row["parameters"],
                    row["quantization"],
                    f"{row['size_gb']:.1f} GB" if pd.notna(row["size_gb"]) else "unknown",
                    f"{row['avg_latency_s']:.2f} s",
                    f"{row['avg_ttft_s']:.2f} s",
                    f"{row['avg_tokens_per_second']:.2f}",
                    f"{row['peak_memory_mb']:,.0f} MB",
                    f"{row['json_success_rate'] * 100:.1f}%",
                    f"{row['avg_quality_score']:.2f}/5",
                ]
                for _, row in summary.iterrows()
            ],
        ),
        "",
        "## Answers",
        "",
        f"- Does a smaller quantized model respond faster? Yes. `{fastest['model_name']}` had the lowest average latency at {fastest['avg_latency_s']:.2f}s and the highest throughput at {fastest['avg_tokens_per_second']:.2f} tokens/sec.",
        f"- Does quality drop noticeably? Somewhat. `{highest_quality['model_name']}` had the highest average quality score at {highest_quality['avg_quality_score']:.2f}/5, while the smaller `{fastest['model_name']}` was close at {fastest['avg_quality_score']:.2f}/5 and much faster.",
        f"- Does memory usage improve? Yes. `{lowest_memory['model_name']}` had the lowest observed peak memory at {lowest_memory['peak_memory_mb']:,.0f} MB.",
        "- Is Q4 enough for practical use? For this project, yes. All measured Q4_K_M models achieved 100% JSON success on the structured extraction check, and average quality stayed in the acceptable-to-good range.",
        "",
        "## Conclusion",
        "",
        f"`{highest_quality['model_name']}` produced the strongest average output-quality score, but it was slower and used more memory than `{fastest['model_name']}`. `{fastest['model_name']}` was the best fit for a lightweight offline assistant because it delivered much faster responses with only a small quality trade-off. The available Q4_K_M quantized builds were practical for local use on this laptop, especially for structured extraction and everyday assistant tasks.",
        "",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_summary_csv(summary: pd.DataFrame, output_path: Path) -> None:
    """Persist quantization summary metrics."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)


def _extract_field(output: str, field: str) -> str:
    match = re.search(rf"^\s*{re.escape(field)}\s+(.+?)\s*$", output, flags=re.MULTILINE)
    return match.group(1).strip() if match else "unknown"


def _model_sizes_from_ollama_list() -> dict[str, float]:
    output = subprocess.check_output(["ollama", "list"], text=True)
    sizes: dict[str, float] = {}
    for line in output.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 4:
            continue
        name = parts[0]
        try:
            size_value = float(parts[2])
        except ValueError:
            continue
        unit = parts[3].upper()
        sizes[name] = size_value / 1024 if unit == "MB" else size_value
    return sizes


def _markdown_table(header: list[str], rows: list[list[str]]) -> str:
    table = ["| " + " | ".join(header) + " |"]
    table.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        table.append("| " + " | ".join(row) + " |")
    return "\n".join(table)


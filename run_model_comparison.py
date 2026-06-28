"""Run the Phase 5 local model comparison study."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from app.benchmark import create_benchmark_charts, run_latency_benchmark, write_benchmark_csv
from app.model_comparison import (
    build_comparison_summary,
    run_schema_reliability_check,
    score_benchmark_outputs,
    write_schema_reliability_csv,
    write_summary_csv,
)
from app.ollama_client import OllamaClient


DEFAULT_MODELS = ["llama3.2:3b", "mistral:7b", "qwen2.5:7b"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare local Ollama models on the same prompts.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Ollama model names to compare.",
    )
    parser.add_argument("--temperature", type=float, default=0.2, help="Benchmark temperature.")
    parser.add_argument(
        "--benchmark-output",
        default="reports/model_comparison_benchmark_results.csv",
        help="Detailed benchmark CSV output.",
    )
    parser.add_argument(
        "--schema-output",
        default="reports/model_comparison_schema_results.csv",
        help="Structured JSON reliability CSV output.",
    )
    parser.add_argument(
        "--quality-output",
        default="reports/model_quality_scores.csv",
        help="Per-output quality score CSV.",
    )
    parser.add_argument(
        "--summary-output",
        default="reports/model_comparison_summary.csv",
        help="Merged model summary CSV.",
    )
    parser.add_argument(
        "--report-output",
        default="reports/model_comparison.md",
        help="Markdown report output.",
    )
    parser.add_argument(
        "--charts-dir",
        default="reports/model_comparison_charts",
        help="Directory for comparison chart PNGs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = OllamaClient(timeout_s=180)

    benchmark_path = Path(args.benchmark_output)
    schema_path = Path(args.schema_output)
    quality_path = Path(args.quality_output)
    summary_path = Path(args.summary_output)
    report_path = Path(args.report_output)
    charts_dir = Path(args.charts_dir)

    benchmark_results = run_latency_benchmark(
        client=client,
        models=args.models,
        repeat=1,
        temperature=args.temperature,
    )
    write_benchmark_csv(benchmark_results, benchmark_path)
    create_benchmark_charts(benchmark_path, charts_dir)

    schema_results = run_schema_reliability_check(client=client, models=args.models)
    write_schema_reliability_csv(schema_results, schema_path)

    score_benchmark_outputs(benchmark_path, quality_path)
    summary = build_comparison_summary(
        benchmark_csv=benchmark_path,
        quality_csv=quality_path,
        schema_csv=schema_path,
    )
    write_summary_csv(summary, summary_path)
    write_model_comparison_report(
        summary=summary,
        quality_csv=quality_path,
        benchmark_csv=benchmark_path,
        schema_csv=schema_path,
        report_path=report_path,
        charts_dir=charts_dir,
    )

    print(summary.to_string(index=False))
    print(f"\nSaved report to {report_path}")


def write_model_comparison_report(
    *,
    summary: pd.DataFrame,
    quality_csv: Path,
    benchmark_csv: Path,
    schema_csv: Path,
    report_path: Path,
    charts_dir: Path,
) -> None:
    """Write the Phase 5 markdown report."""

    model_names = summary["model_name"].tolist()
    use_cases = best_use_cases(summary)
    quality = pd.read_csv(quality_csv)

    lines = [
        "# Model Comparison Study",
        "",
        "This study compares three local Ollama models on the same MacBook Pro hardware and the same 30-prompt benchmark set.",
        "",
        "Models compared:",
        "",
    ]
    lines.extend([f"- `{model}`" for model in model_names])
    lines.extend(
        [
            "",
            "Note: `qwen2.5:7b` was used as the third model because it was already installed locally. It is a different model family, although it is 7B rather than the suggested 3B-4B range.",
            "",
            "## Methodology",
            "",
            "- Performance benchmark: 30 prompts covering summarization, reasoning, classification, JSON extraction, coding, rewriting, instruction following, and multi-step planning.",
            "- Structured JSON reliability: 10 task-extraction prompts using the Phase 3 Pydantic schema and one retry on validation failure.",
            "- Output quality: each benchmark response scored from 1 to 5 using the project rubric: correctness, instruction following, clarity, format reliability, and hallucination risk.",
            "- Temperature: benchmark outputs used `temperature=0.2`; structured JSON reliability used `temperature=0.0`.",
            "",
            "Artifacts:",
            "",
            f"- Benchmark rows: `{benchmark_csv}`",
            f"- Schema reliability rows: `{schema_csv}`",
            f"- Quality scores: `{quality_csv}`",
            f"- Summary CSV: `reports/model_comparison_summary.csv`",
            f"- Charts: `{charts_dir}`",
            "",
            "## Standard Evaluation Table",
            "",
            _standard_table(summary, use_cases),
            "",
            "## Output Quality Scoring",
            "",
            "Scoring scale:",
            "",
            "- 5 = excellent",
            "- 4 = good",
            "- 3 = acceptable",
            "- 2 = weak",
            "- 1 = failed",
            "",
            "Average quality by model:",
            "",
            dataframe_to_markdown(
                quality.groupby("model_name")["quality_score"]
                .mean()
                .round(2)
                .reset_index(name="avg_quality_score")
            ),
            "",
            "Average quality by category:",
            "",
            dataframe_to_markdown(
                quality.groupby(["model_name", "prompt_category"])["quality_score"]
                .mean()
                .round(2)
                .unstack("model_name")
                .reset_index()
            ),
            "",
            "## Findings",
            "",
        ]
    )
    lines.extend(findings(summary, use_cases))

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def _standard_table(summary: pd.DataFrame, use_cases: dict[str, str]) -> str:
    metrics = {
        "Avg latency": "avg_latency_s",
        "Avg tokens/sec": "avg_tokens_per_second",
        "Peak memory": "peak_memory_mb",
        "JSON success rate": "json_success_rate",
        "Retry success rate": "retry_success_rate",
        "Avg quality score": "avg_quality_score",
    }

    header = ["Metric", *summary["model_name"].tolist()]
    rows: list[list[str]] = []
    for label, column in metrics.items():
        row = [label]
        for _, model_row in summary.iterrows():
            row.append(_format_metric(label, model_row[column], model_row))
        rows.append(row)
    rows.append(["Best use case", *[use_cases[model] for model in summary["model_name"]]])
    return _markdown_table(header, rows)


def _format_metric(label: str, value: object, model_row: pd.Series) -> str:
    if label == "Avg latency":
        return f"{float(value):.2f} s"
    if label == "Avg tokens/sec":
        return f"{float(value):.2f}"
    if label == "Peak memory":
        return f"{float(value):,.0f} MB"
    if label == "JSON success rate":
        return f"{float(value) * 100:.1f}%"
    if label == "Retry success rate":
        if pd.isna(value):
            return f"N/A ({int(model_row['retry_attempt_count'])} retries)"
        return f"{float(value) * 100:.1f}%"
    if label == "Avg quality score":
        return f"{float(value):.2f}/5"
    return str(value)


def _markdown_table(header: list[str], rows: list[list[str]]) -> str:
    table = ["| " + " | ".join(header) + " |"]
    table.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        table.append("| " + " | ".join(row) + " |")
    return "\n".join(table)


def dataframe_to_markdown(data: pd.DataFrame) -> str:
    """Render a DataFrame as a simple GitHub-flavored markdown table."""

    header = [str(column) for column in data.columns]
    rows = [
        ["" if pd.isna(value) else str(value) for value in row]
        for row in data.to_numpy().tolist()
    ]
    return _markdown_table(header, rows)


def best_use_cases(summary: pd.DataFrame) -> dict[str, str]:
    """Assign concise use-case recommendations from measured metrics."""

    fastest = str(summary.sort_values("avg_latency_s").iloc[0]["model_name"])
    strongest_quality = str(summary.sort_values("avg_quality_score", ascending=False).iloc[0]["model_name"])
    best_json = str(summary.sort_values("json_success_rate", ascending=False).iloc[0]["model_name"])

    use_cases: dict[str, str] = {}
    for model in summary["model_name"]:
        if model == strongest_quality:
            use_cases[model] = "Quality-focused reasoning and writing"
        elif model == fastest:
            use_cases[model] = "Fast local assistant responses"
        elif model == best_json:
            use_cases[model] = "Structured JSON extraction"
        else:
            use_cases[model] = "Balanced general local tasks"
    return use_cases


def findings(summary: pd.DataFrame, use_cases: dict[str, str]) -> list[str]:
    fastest = summary.sort_values("avg_latency_s").iloc[0]
    highest_tps = summary.sort_values("avg_tokens_per_second", ascending=False).iloc[0]
    highest_quality = summary.sort_values("avg_quality_score", ascending=False).iloc[0]
    highest_memory = summary.sort_values("peak_memory_mb", ascending=False).iloc[0]

    return [
        f"- Fastest average latency: `{fastest['model_name']}` at {fastest['avg_latency_s']:.2f} seconds.",
        f"- Highest throughput: `{highest_tps['model_name']}` at {highest_tps['avg_tokens_per_second']:.2f} tokens/sec.",
        f"- Highest average quality score: `{highest_quality['model_name']}` at {highest_quality['avg_quality_score']:.2f}/5.",
        f"- Highest observed peak memory: `{highest_memory['model_name']}` at {highest_memory['peak_memory_mb']:,.0f} MB.",
        "- JSON success rate measures final success after the one allowed retry. Retry success rate is marked N/A when a model had no first-attempt schema failures to recover from.",
        "",
        "Recommended use cases:",
        "",
        *[f"- `{model}`: {use_case}." for model, use_case in use_cases.items()],
    ]


if __name__ == "__main__":
    main()

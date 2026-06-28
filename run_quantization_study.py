"""Run the Phase 6 quantization trade-off analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.quantization_study import (
    build_quantization_summary,
    load_local_model_metadata,
    write_quantization_report,
    write_summary_csv,
)


DEFAULT_MODELS = ["llama3.2:3b", "mistral:7b", "qwen2.5:7b"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze quantization trade-offs.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Locally installed Ollama models to include.",
    )
    parser.add_argument(
        "--benchmark-csv",
        default="reports/model_comparison_benchmark_results.csv",
        help="Benchmark CSV from Phase 5.",
    )
    parser.add_argument(
        "--quality-csv",
        default="reports/model_quality_scores.csv",
        help="Quality score CSV from Phase 5.",
    )
    parser.add_argument(
        "--schema-csv",
        default="reports/model_comparison_schema_results.csv",
        help="Schema reliability CSV from Phase 5.",
    )
    parser.add_argument(
        "--summary-output",
        default="reports/quantization_summary.csv",
        help="Quantization summary CSV output.",
    )
    parser.add_argument(
        "--report-output",
        default="reports/quantization_tradeoff_analysis.md",
        help="Quantization markdown report output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = load_local_model_metadata(args.models)
    summary_path = Path(args.summary_output)
    report_path = Path(args.report_output)

    summary = build_quantization_summary(
        metadata=metadata,
        benchmark_csv=Path(args.benchmark_csv),
        quality_csv=Path(args.quality_csv),
        schema_csv=Path(args.schema_csv),
    )
    write_summary_csv(summary, summary_path)
    write_quantization_report(
        summary=summary,
        output_path=report_path,
        summary_csv=summary_path,
    )

    print(summary.to_string(index=False))
    print(f"\nSaved summary to {summary_path}")
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()


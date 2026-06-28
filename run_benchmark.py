"""Run the Phase 2 benchmark helper from the command line."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.benchmark import create_benchmark_charts, print_benchmark_summary, run_latency_benchmark, write_benchmark_csv
from app.ollama_client import OllamaClient, OllamaError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark local Ollama responses.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["llama3.2:3b"],
        help="One or more Ollama model names to benchmark.",
    )
    parser.add_argument("--repeat", type=int, default=1, help="Runs per prompt.")
    parser.add_argument(
        "--limit-prompts",
        type=int,
        default=None,
        help="Only run the first N prompts. Omit this for the full 30-prompt set.",
    )
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature.")
    parser.add_argument(
        "--output",
        default="reports/benchmark_results.csv",
        help="CSV file for benchmark results.",
    )
    parser.add_argument(
        "--charts-dir",
        default="reports/charts",
        help="Directory for benchmark chart PNGs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = OllamaClient()

    try:
        results = run_latency_benchmark(
            client=client,
            models=args.models,
            limit_prompts=args.limit_prompts,
            repeat=args.repeat,
            temperature=args.temperature,
        )
    except OllamaError as exc:
        raise SystemExit(f"Ollama error: {exc}") from exc

    output_path = Path(args.output)
    write_benchmark_csv(results, output_path)
    chart_paths = create_benchmark_charts(output_path, Path(args.charts_dir))

    print_benchmark_summary(results)

    print(f"\nSaved results to {output_path}")
    for chart_path in chart_paths:
        print(f"Saved chart to {chart_path}")


if __name__ == "__main__":
    main()

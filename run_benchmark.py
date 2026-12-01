"""Quick raw benchmark (speed/memory only, no quality scoring or reports).

    python run_benchmark.py --models llama3.2:3b --repeat 3

For the full, defensible study use run_all.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.benchmark import create_benchmark_charts, format_progress, run_latency_benchmark, write_benchmark_csv
from app.ollama_client import OllamaClient, OllamaError
from app.runtime import add_generation_args, config_from_args, preflight


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark local Ollama responses.")
    parser.add_argument("--models", nargs="+", default=["llama3.2:3b"])
    parser.add_argument("--repeat", type=int, default=3, help="Repetitions of the prompt set per model.")
    parser.add_argument("--limit-prompts", type=int, default=None, help="Only run the first N prompts.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--output", default="reports/benchmark_results.csv")
    parser.add_argument("--charts-dir", default="reports/charts")
    add_generation_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = OllamaClient()
    preflight(client, args.models)
    try:
        results = run_latency_benchmark(
            client=client,
            models=args.models,
            limit_prompts=args.limit_prompts,
            repeat=args.repeat,
            temperature=args.temperature,
            config=config_from_args(args),
            on_result=lambda result: print(format_progress(result)),
        )
    except OllamaError as exc:
        raise SystemExit(f"Ollama error: {exc}") from exc

    output_path = Path(args.output)
    write_benchmark_csv(results, output_path)
    for chart in create_benchmark_charts(output_path, Path(args.charts_dir), model_order=args.models):
        print(f"Saved chart to {chart}")
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()

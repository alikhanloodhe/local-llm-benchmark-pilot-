"""Run the complete study into one timestamped folder, or re-score an existing one.

    python run_all.py                       # full run (all three studies)
    python run_all.py --skip-quantization   # comparison + temperature only
    python run_all.py --rescore reports/runs/20261122-101500
                                            # recompute every metric/report from saved CSVs

Output layout:

    reports/runs/<timestamp>/
        environment.json         hardware, Ollama version, model digests, settings
        RESULTS.md               index + limitations
        comparison/              model comparison (report.md + CSVs + charts)
        temperature/             temperature study
        quantization/            quantization study
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app import checks
from app.ollama_client import OllamaClient
from app.quantization_study import DEFAULT_VARIANTS
from app.reporting import write_results_index
from app.runtime import (
    DEFAULT_MODELS,
    add_generation_args,
    capture_environment,
    config_from_args,
    new_run_dir,
    preflight,
    write_environment,
)
from app.studies import (
    report_model_comparison,
    report_quantization,
    report_temperature,
    run_model_comparison,
    run_quantization,
    run_temperature,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--repeats", type=int, default=3, help="Repetitions of the 30-prompt benchmark per model.")
    parser.add_argument("--temperature", type=float, default=0.2, help="Benchmark sampling temperature.")
    parser.add_argument("--extraction-runs", type=int, default=3, help="Runs per extraction input at temperature 0.")
    parser.add_argument("--temperature-runs", type=int, default=5, help="Runs per input in the temperature study.")
    parser.add_argument("--quant-variants", nargs="+", default=DEFAULT_VARIANTS)
    parser.add_argument("--skip-comparison", action="store_true")
    parser.add_argument("--skip-temperature", action="store_true")
    parser.add_argument("--skip-quantization", action="store_true")
    parser.add_argument("--no-code-exec", action="store_true",
                        help="Do not execute model-written code; code checks are reported as not evaluated.")
    parser.add_argument("--rescore", type=Path, default=None, metavar="RUN_DIR",
                        help="Recompute all metrics and reports from an existing run folder (no model calls).")
    add_generation_args(parser)
    return parser.parse_args()


def write_index(run_dir: Path, env: dict) -> None:
    sections = []
    if (run_dir / "comparison" / "report.md").exists():
        sections.append(("Model comparison", "comparison/report.md",
                         "speed, memory, check-based quality and structured extraction with 95% CIs and paired comparisons."))
    if (run_dir / "temperature" / "report.md").exists():
        sections.append(("Temperature study", "temperature/report.md",
                         "validity, accuracy, invented due dates and run-to-run consistency at temperature 0 vs 0.7."))
    if (run_dir / "quantization" / "report.md").exists():
        sections.append(("Quantization study", "quantization/report.md",
                         "the same base model at different quantization levels."))
    write_results_index(path=run_dir / "RESULTS.md", env=env, sections=sections)
    print(f"\nResults index: {run_dir / 'RESULTS.md'}")


def rescore(run_dir: Path) -> None:
    env = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    if (run_dir / "comparison" / "study_settings.json").exists():
        print(report_model_comparison(out_dir=run_dir / "comparison", env=env))
    if (run_dir / "temperature" / "study_settings.json").exists():
        print(report_temperature(out_dir=run_dir / "temperature", env=env))
    if (run_dir / "quantization" / "study_settings.json").exists():
        print(report_quantization(out_dir=run_dir / "quantization", env=env))
    write_index(run_dir, env)


def main() -> None:
    args = parse_args()
    checks.CODE_EXECUTION_ENABLED = not args.no_code_exec
    if args.rescore:
        rescore(args.rescore)
        return

    client = OllamaClient()
    config = config_from_args(args)
    needed = ([] if args.skip_comparison and args.skip_temperature else list(args.models))
    if not args.skip_quantization:
        needed += [v for v in args.quant_variants if v not in needed]
    preflight(client, needed)

    run_dir = new_run_dir()
    env = capture_environment(client, needed, config, extra={"code_execution_enabled": not args.no_code_exec})
    write_environment(run_dir / "environment.json", env)
    print(f"Writing results to {run_dir}")

    if not args.skip_comparison:
        run_model_comparison(client=client, models=args.models, out_dir=run_dir / "comparison", config=config, env=env,
                             repeats=args.repeats, temperature=args.temperature, extraction_runs=args.extraction_runs)
        write_index(run_dir, env)
    if not args.skip_temperature:
        run_temperature(client=client, models=args.models, out_dir=run_dir / "temperature", config=config, env=env,
                        runs_per_prompt=args.temperature_runs)
        write_index(run_dir, env)
    if not args.skip_quantization:
        run_quantization(client=client, variants=args.quant_variants, out_dir=run_dir / "quantization", config=config,
                         env=env, repeats=args.repeats, temperature=args.temperature,
                         extraction_runs=args.extraction_runs)
        write_index(run_dir, env)


if __name__ == "__main__":
    main()

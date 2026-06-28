"""Run the Phase 4 temperature reliability study."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.ollama_client import OllamaClient
from app.temperature_study import (
    find_variation_examples,
    run_temperature_study,
    summarize_temperature_results,
    write_temperature_results,
    write_temperature_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run temperature reliability experiments.")
    parser.add_argument("--model", default="llama3.2:3b", help="Ollama model name to test.")
    parser.add_argument(
        "--runs-per-prompt",
        type=int,
        default=3,
        help="Runs per prompt for each temperature.",
    )
    parser.add_argument(
        "--output",
        default="reports/temperature_reliability_results.csv",
        help="Detailed CSV output path.",
    )
    parser.add_argument(
        "--summary-output",
        default="reports/temperature_reliability_summary.csv",
        help="Aggregate summary CSV output path.",
    )
    parser.add_argument(
        "--examples-output",
        default="reports/temperature_variation_examples.md",
        help="Markdown file with varied-output examples.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = OllamaClient()

    results = run_temperature_study(
        client=client,
        model=args.model,
        runs_per_prompt=args.runs_per_prompt,
    )
    summary = summarize_temperature_results(results)
    examples = find_variation_examples(results, temperature=0.7)

    output_path = Path(args.output)
    summary_path = Path(args.summary_output)
    examples_path = Path(args.examples_output)

    write_temperature_results(results, output_path)
    write_temperature_summary(summary, summary_path)
    write_examples_markdown(examples, examples_path)

    print(summary.to_string(index=False))
    print(f"\nSaved detailed results to {output_path}")
    print(f"Saved summary to {summary_path}")
    print(f"Saved variation examples to {examples_path}")


def write_examples_markdown(examples: list[dict[str, object]], output_path: Path) -> None:
    """Write concise examples where temperature 0.7 varied across runs."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Temperature Variation Examples",
        "",
        "These examples come from the actual Phase 4 experiment results saved in `reports/temperature_reliability_results.csv`.",
        "Increasing temperature makes the model sample more freely, so the response can stay valid while changing wording, field boundaries, or even a borderline semantic choice.",
        "",
    ]
    if not examples:
        lines.append("No varied successful outputs were observed for temperature 0.7.")
    for example in examples:
        temperature = example.get("temperature", 0.7)
        model_name = example.get("model_name", "unknown")
        prompt_id = example["prompt_id"]
        lines.extend(
            [
                f"## Temperature {temperature} - Model `{model_name}` - {prompt_id}",
                "",
                f"Prompt: {example['prompt']}",
                "",
            ]
        )
        for index, output in enumerate(example["outputs"], start=1):
            lines.extend([f"Output {index}:", "", "```json", str(output), "```", ""])

    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

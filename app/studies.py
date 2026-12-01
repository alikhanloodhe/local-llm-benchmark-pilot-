"""Study entry points shared by run_all.py and the individual run_* scripts.

Each study has two halves:
- `run_*`    : calls the models and writes raw CSVs (slow)
- `report_*` : recomputes every metric from those CSVs and writes markdown
               (fast, no model calls; used by `run_all.py --rescore`)
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import pandas as pd

from app.extraction_eval import MODES, write_extraction_results
from app.ollama_client import OllamaClient
from app.pipeline import run_comparison_pipeline, summarize_pipeline
from app.quantization_study import (
    build_quantization_summary,
    load_model_metadata,
    metadata_from_description,
    validate_variants,
    write_summary_csv,
)
from app.reporting import quantization_section, write_comparison_report, write_temperature_report
from app.runtime import GenerationConfig
from app.temperature_study import find_variation_examples, run_temperature_study, summarize_temperature_results


def _settings_path(out_dir: Path) -> Path:
    return out_dir / "study_settings.json"


def _save_settings(out_dir: Path, settings: dict[str, Any]) -> None:
    _settings_path(out_dir).write_text(json.dumps(settings, indent=2), encoding="utf-8")


def _load_settings(out_dir: Path) -> dict[str, Any]:
    return json.loads(_settings_path(out_dir).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------- #
# Model comparison
# ---------------------------------------------------------------------- #
def run_model_comparison(
    *,
    client: OllamaClient,
    models: Sequence[str],
    out_dir: Path,
    config: GenerationConfig,
    env: dict[str, Any],
    repeats: int,
    temperature: float,
    extraction_runs: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_settings(out_dir, {"models": list(models), "repeats": repeats, "temperature": temperature,
                             "extraction_runs": extraction_runs})
    run_comparison_pipeline(
        client=client, models=models, out_dir=out_dir, config=config, repeats=repeats,
        temperature=temperature, extraction_runs=extraction_runs, extraction_modes=MODES, shuffle_seed=config.seed,
    )
    return report_model_comparison(out_dir=out_dir, env=env)


def report_model_comparison(*, out_dir: Path, env: dict[str, Any]) -> Path:
    settings = _load_settings(out_dir)
    outputs = summarize_pipeline(out_dir, settings["models"])
    report = out_dir / "report.md"
    write_comparison_report(
        path=report,
        title="Model Comparison",
        intro=(
            f"Models: {', '.join(f'`{m}`' for m in settings['models'])}. "
            f"30 benchmark prompts × {settings['repeats']} repetitions at temperature {settings['temperature']} "
            f"(randomized block order, models isolated, warm-up before each block), plus 10 gold-labelled "
            f"task-extraction inputs × {settings['extraction_runs']} runs at temperature 0 in both decoding modes."
        ),
        summary=outputs.summary,
        pairwise=outputs.pairwise,
        quality=pd.read_csv(outputs.quality_csv),
        extraction=pd.read_csv(outputs.extraction_csv),
        env=env,
        charts_dir=outputs.charts_dir,
    )
    return report


# ---------------------------------------------------------------------- #
# Temperature
# ---------------------------------------------------------------------- #
def run_temperature(
    *,
    client: OllamaClient,
    models: Sequence[str],
    out_dir: Path,
    config: GenerationConfig,
    env: dict[str, Any],
    runs_per_prompt: int,
    temperatures: Sequence[float] = (0.0, 0.7),
    modes: Sequence[str] = MODES,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_settings(out_dir, {"models": list(models), "runs_per_prompt": runs_per_prompt,
                             "temperatures": list(temperatures), "modes": list(modes)})
    results = run_temperature_study(
        client=client, models=models, temperatures=temperatures, runs_per_prompt=runs_per_prompt,
        modes=modes, config=config,
    )
    write_extraction_results(results, out_dir / "extraction_results.csv")
    client.unload_all()
    return report_temperature(out_dir=out_dir, env=env)


def report_temperature(*, out_dir: Path, env: dict[str, Any]) -> Path:
    settings = _load_settings(out_dir)
    data = pd.read_csv(out_dir / "extraction_results.csv")
    summary = summarize_temperature_results(data)
    summary.to_csv(out_dir / "summary.csv", index=False)
    temps = sorted(data["temperature"].unique())
    examples = find_variation_examples(data, temperature=temps[-1], mode="constrained") if temps else []
    report = out_dir / "report.md"
    write_temperature_report(path=report, summary=summary, examples=examples, env=env,
                             runs_per_prompt=settings["runs_per_prompt"])
    return report


# ---------------------------------------------------------------------- #
# Quantization
# ---------------------------------------------------------------------- #
def run_quantization(
    *,
    client: OllamaClient,
    variants: Sequence[str],
    out_dir: Path,
    config: GenerationConfig,
    env: dict[str, Any],
    repeats: int,
    temperature: float,
    extraction_runs: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = load_model_metadata(client, variants)
    is_quant, explanation = validate_variants(metadata)
    print(f"[quantization] {explanation}")
    _save_settings(out_dir, {"models": list(variants), "repeats": repeats, "temperature": temperature,
                             "extraction_runs": extraction_runs, "is_quantization_study": is_quant,
                             "explanation": explanation})
    run_comparison_pipeline(
        client=client, models=variants, out_dir=out_dir, config=config, repeats=repeats,
        temperature=temperature, extraction_runs=extraction_runs, extraction_modes=("constrained",),
        shuffle_seed=config.seed,
    )
    return report_quantization(out_dir=out_dir, env=env)


def report_quantization(*, out_dir: Path, env: dict[str, Any]) -> Path:
    settings = _load_settings(out_dir)
    variants = settings["models"]
    described = {m["model_name"]: m for m in env.get("models", [])}
    metadata = [metadata_from_description(described.get(v, {"model_name": v})) for v in variants]
    outputs = summarize_pipeline(out_dir, variants)
    quant_summary = build_quantization_summary(metadata=metadata, comparison_summary=outputs.summary)
    write_summary_csv(quant_summary, out_dir / "quantization_summary.csv")

    title = "Quantization Study" if settings["is_quantization_study"] else "Model Size Comparison (not a quantization study)"
    report = out_dir / "report.md"
    write_comparison_report(
        path=report,
        title=title,
        intro=(
            f"Variants: {', '.join(f'`{v}`' for v in variants)}. Same benchmark, checks and run design as the model "
            f"comparison ({settings['repeats']} repetitions, temperature {settings['temperature']}); structured extraction "
            f"in constrained mode, {settings['extraction_runs']} runs at temperature 0."
        ),
        summary=outputs.summary,
        pairwise=outputs.pairwise,
        quality=pd.read_csv(outputs.quality_csv),
        extraction=pd.read_csv(outputs.extraction_csv),
        env=env,
        charts_dir=outputs.charts_dir,
        extra_sections=[quantization_section(quant_summary, settings["is_quantization_study"], settings["explanation"])],
    )
    return report

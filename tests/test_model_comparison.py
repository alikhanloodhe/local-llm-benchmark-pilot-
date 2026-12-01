"""Fix 7: end-to-end pipeline on a fake client, reports generated from CSVs only."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import run_all
from app.runtime import GenerationConfig, capture_environment, write_environment
from app.studies import run_model_comparison, run_quantization, run_temperature
from tests.fakes import FakeOllama


def _env(client, models):
    return capture_environment(client, models, GenerationConfig())


def test_full_pipeline_and_rescore(tmp_path: Path) -> None:
    client = FakeOllama()
    models = ["good:3b", "weak:7b"]
    env = _env(client, models)
    write_environment(tmp_path / "environment.json", env)

    report = run_model_comparison(client=client, models=models, out_dir=tmp_path / "comparison", config=GenerationConfig(),
                                  env=env, repeats=2, temperature=0.2, extraction_runs=1)
    summary = pd.read_csv(tmp_path / "comparison" / "summary.csv").set_index("model_name")

    # The weak model's wrong train answer / bad formatting must show up as lower correctness.
    assert summary.loc["good:3b", "correctness_rate"] > summary.loc["weak:7b", "correctness_rate"]
    assert summary.loc["good:3b", "decode_tps"] > summary.loc["weak:7b", "decode_tps"]
    assert summary.loc["good:3b", "constrained_final_valid"] == 1.0
    assert summary.loc["weak:7b", "constrained_hallucinated_due_date"] > 0
    assert summary.loc["weak:7b", "prompt_only_retries"] > 0
    assert "decode_tps_ci_low" in summary.columns

    text = report.read_text()
    assert "95% bootstrap confidence intervals" in text
    assert "Limitations" in text and "Appendix: every evaluation check" in text
    assert "## What the data supports" in text

    run_temperature(client=client, models=["good:3b"], out_dir=tmp_path / "temperature", config=GenerationConfig(),
                    env=env, runs_per_prompt=2)
    assert "Fully consistent prompts" in (tmp_path / "temperature" / "report.md").read_text()

    # Rescore regenerates identical numbers from CSVs without touching a model.
    before = (tmp_path / "comparison" / "summary.csv").read_text()
    (tmp_path / "comparison" / "report.md").unlink()
    run_all.rescore(tmp_path)
    assert (tmp_path / "comparison" / "report.md").exists()
    assert (tmp_path / "comparison" / "summary.csv").read_text() == before
    assert (tmp_path / "RESULTS.md").exists()


def test_quantization_report_labels_invalid_comparison(tmp_path: Path) -> None:
    client = FakeOllama()   # fake metadata: identical family/size/quant for every tag
    variants = ["good:3b", "weak:7b"]
    env = _env(client, variants)
    report = run_quantization(client=client, variants=variants, out_dir=tmp_path / "q", config=GenerationConfig(), env=env,
                              repeats=1, temperature=0.2, extraction_runs=1)
    text = report.read_text()
    assert "Not a quantization comparison" in text
    settings = json.loads((tmp_path / "q" / "study_settings.json").read_text())
    assert settings["is_quantization_study"] is False

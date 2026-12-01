"""Temperature study on the fake client: variation examples and summary."""

from __future__ import annotations

from app.temperature_study import find_variation_examples, run_temperature_study, summarize_temperature_results
from tests.fakes import FakeOllama


def test_temperature_study_produces_rows_per_model_mode_and_temperature() -> None:
    results = run_temperature_study(client=FakeOllama(), models=["good:3b"], runs_per_prompt=2, progress=False)
    assert len(results) == 10 * 2 * 2 * 2          # prompts x temps x modes x runs
    summary = summarize_temperature_results(results)
    assert set(summary["temperature"]) == {0.0, 0.7}
    assert set(summary["mode"]) == {"constrained", "prompt_only"}


def test_variation_examples_prefer_label_changes() -> None:
    import pandas as pd

    rows = []
    for run, (out, prio) in enumerate([("A", "high"), ("B", "low")], start=1):
        rows.append({"model_name": "m", "prompt_id": "task_01", "prompt": "x", "temperature": 0.7, "mode": "constrained",
                     "success": True, "normalized_output": out, "priority": prio, "category": "work", "run": run})
    for run, out in enumerate(["C", "c"], start=1):
        rows.append({"model_name": "m", "prompt_id": "task_02", "prompt": "y", "temperature": 0.7, "mode": "constrained",
                     "success": True, "normalized_output": out, "priority": "low", "category": "work", "run": run})
    examples = find_variation_examples(pd.DataFrame(rows))
    assert [e["prompt_id"] for e in examples] == ["task_01", "task_02"]
    assert examples[0]["label_changed"] is True and examples[1]["label_changed"] is False

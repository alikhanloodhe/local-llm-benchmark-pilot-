"""Fixes 2 and 4: extraction accuracy, grounding, real reliability testing."""

from __future__ import annotations

import pandas as pd

from app.extraction_eval import (
    TASK_PROMPTS,
    TASK_PROMPTS_BY_ID,
    due_date_is_grounded,
    results_frame,
    run_extraction,
    run_extraction_suite,
    score_task,
    summarize_extraction,
)
from app.schemas import TaskExtraction
from app.task_extractor import build_task_extraction_prompt
from tests.fakes import FakeOllama


def test_extraction_prompt_no_longer_contains_leaking_example() -> None:
    prompt = build_task_extraction_prompt("Call mom on Sunday.")
    assert "tomorrow 8 PM" not in prompt
    assert "Never invent a date" in prompt


def test_gold_labels_cover_all_prompts() -> None:
    assert len(TASK_PROMPTS) == 10
    assert {p.gold_priority for p in TASK_PROMPTS} == {"low", "medium", "high"}


def test_invented_due_date_is_flagged() -> None:
    # Observed in v1: "tomorrow afternoon" input -> due_date "tomorrow 8 PM".
    source = "Tomorrow afternoon I should call my advisor about the research proposal, high priority."
    assert due_date_is_grounded("tomorrow afternoon", source) is True
    assert due_date_is_grounded("tomorrow 8 PM", source) is False


def test_schema_valid_but_wrong_output_is_scored_wrong() -> None:
    gold = TASK_PROMPTS_BY_ID["task_03"]  # dentist, not urgent -> low / personal
    v1_output = TaskExtraction(task="Book a dentist appointment", due_date="next week", priority="medium", category="other")
    scores = score_task(gold, v1_output)
    assert scores["priority_correct"] is False
    assert scores["category_correct"] is False
    assert scores["all_fields_correct"] is False
    assert scores["due_date_grounded"] is True


def test_constrained_mode_sends_schema_and_prompt_only_does_not() -> None:
    client = FakeOllama()
    run_extraction(client=client, model="good:3b", prompt=TASK_PROMPTS[0], temperature=0.0, run=1, mode="constrained")
    run_extraction(client=client, model="good:3b", prompt=TASK_PROMPTS[0], temperature=0.0, run=1, mode="prompt_only")
    assert client.calls[0]["format"] is not None
    assert client.calls[1]["format"] is None


def test_prompt_only_mode_exercises_retry_path() -> None:
    client = FakeOllama()
    result = run_extraction(client=client, model="weak:7b", prompt=TASK_PROMPTS[0], temperature=0.0, run=1, mode="prompt_only")
    assert result.first_attempt_valid is False          # fenced JSON is not valid raw JSON
    assert result.first_attempt_lenient_valid is True   # ...but only a formatting problem
    assert result.retry_recovered is True and result.attempts == 2


def test_suite_summary_reports_accuracy_hallucination_and_consistency() -> None:
    client = FakeOllama()
    results = run_extraction_suite(client=client, models=["good:3b", "weak:7b"], temperatures=(0.0,), runs=2, progress=False)
    summary = summarize_extraction(results_frame(results)).set_index(["model_name", "mode"])
    weak = summary.loc[("weak:7b", "constrained")]
    good = summary.loc[("good:3b", "constrained")]
    assert weak["hallucinated_due_date_rate"] > 0
    assert good["hallucinated_due_date_rate"] == 0
    assert summary.loc[("weak:7b", "prompt_only")]["first_attempt_valid_rate"] == 0
    assert summary.loc[("weak:7b", "prompt_only")]["retry_recovery_rate"] == 1
    assert good["fully_consistent_prompt_rate"] == 1.0
    assert good["all_fields_ci_low"] <= good["all_fields_accuracy"] <= good["all_fields_ci_high"]


def test_consistency_metrics_are_defined_correctly() -> None:
    rows = []
    for run, out in enumerate(["A", "A", "B"], start=1):     # prompt p1: majority 2/3, not fully consistent
        rows.append({"prompt_id": "p1", "run": run, "normalized_output": out, "priority": "high", "category": "work"})
    for run in (1, 2, 3):                                    # prompt p2: identical
        rows.append({"prompt_id": "p2", "run": run, "normalized_output": "C", "priority": "low", "category": "work"})
    data = pd.DataFrame(rows).assign(
        model_name="m", mode="constrained", temperature=0.7, success=True, first_attempt_valid=True,
        first_attempt_lenient_valid=True, total_latency_s=1.0, all_fields_correct=True, priority_correct=True,
        category_correct=True, due_date_correct=True, task_correct=True, due_date_grounded=True,
    )
    row = summarize_extraction(data).iloc[0]
    assert row["fully_consistent_prompt_rate"] == 0.5          # 1 of 2 prompts
    assert row["label_consistent_prompt_rate"] == 1.0          # labels agreed everywhere
    assert row["mean_modal_agreement"] == round((2 / 3 + 1) / 2, 4)

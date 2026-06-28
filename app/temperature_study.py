"""Phase 4 temperature reliability experiment for structured task extraction."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
from pydantic import ValidationError

from app.ollama_client import OllamaClient, OllamaError
from app.schemas import TaskExtraction, json_schema_for, validate_model_json
from app.task_extractor import SYSTEM_PROMPT, build_task_extraction_prompt


TEMPERATURES = [0.0, 0.7]
RUNS_PER_PROMPT = 3


@dataclass(frozen=True)
class TemperaturePrompt:
    """One messy task prompt used in the temperature reliability study."""

    prompt_id: str
    text: str


@dataclass(frozen=True)
class TemperatureStudyResult:
    """One generation row from the Phase 4 experiment."""

    model_name: str
    prompt_id: str
    prompt: str
    temperature: float
    run: int
    success: bool
    first_attempt_schema_valid: bool
    attempts: int
    total_latency_s: float
    task: str | None
    due_date: str | None
    priority: str | None
    category: str | None
    normalized_output: str | None
    raw_output: str | None
    error: str | None


TEMPERATURE_STUDY_PROMPTS = [
    TemperaturePrompt(
        "temp_01",
        "Remind me to submit my AI assignment tomorrow at 8 PM and mark it high priority.",
    ),
    TemperaturePrompt(
        "temp_02",
        "Add a task to send the Q2 sales deck to Maria next Friday morning. It is work and medium priority.",
    ),
    TemperaturePrompt(
        "temp_03",
        "I need to book a dentist appointment sometime next week, not urgent.",
    ),
    TemperaturePrompt(
        "temp_04",
        "Please remind me tonight at 9 to pay the electricity bill. This is important.",
    ),
    TemperaturePrompt(
        "temp_05",
        "Create a reminder for Monday 10 AM to review the pull request for the benchmark code.",
    ),
    TemperaturePrompt(
        "temp_06",
        "Tomorrow afternoon I should call my advisor about the research proposal, high priority.",
    ),
    TemperaturePrompt(
        "temp_07",
        "Put grocery shopping for Saturday on my list. It is personal and low priority.",
    ),
    TemperaturePrompt(
        "temp_08",
        "Remind me on June 20 at 3 PM to renew the software license for the office.",
    ),
    TemperaturePrompt(
        "temp_09",
        "Need to prepare slides for the machine learning seminar by Wednesday evening.",
    ),
    TemperaturePrompt(
        "temp_10",
        "Set a task for this weekend: clean up old benchmark CSV files and archive charts.",
    ),
]


def run_temperature_study(
    *,
    client: OllamaClient,
    model: str = "llama3.2:3b",
    temperatures: list[float] | None = None,
    runs_per_prompt: int = RUNS_PER_PROMPT,
    max_retries: int = 1,
) -> list[TemperatureStudyResult]:
    """Run the 10 prompt x 2 temperature x 3 run reliability experiment."""

    active_temperatures = temperatures or TEMPERATURES
    results: list[TemperatureStudyResult] = []

    for prompt in TEMPERATURE_STUDY_PROMPTS:
        for temperature in active_temperatures:
            for run in range(1, runs_per_prompt + 1):
                results.append(
                    run_temperature_generation(
                        client=client,
                        model=model,
                        prompt=prompt,
                        temperature=temperature,
                        run=run,
                        max_retries=max_retries,
                    )
                )

    return results


def run_temperature_generation(
    *,
    client: OllamaClient,
    model: str,
    prompt: TemperaturePrompt,
    temperature: float,
    run: int,
    max_retries: int = 1,
) -> TemperatureStudyResult:
    """Run one structured extraction and include retry cost in latency."""

    started = perf_counter()
    raw_output: str | None = None
    first_attempt_schema_valid = False
    validation_error: ValidationError | None = None

    for attempt in range(1, max_retries + 2):
        extraction_prompt = build_task_extraction_prompt(
            prompt.text,
            validation_error=validation_error,
            raw_output=raw_output,
        )

        try:
            response = client.generate(
                model=model,
                prompt=extraction_prompt,
                system_prompt=SYSTEM_PROMPT,
                temperature=temperature,
                stream=False,
                output_format=json_schema_for(TaskExtraction),
            )
        except OllamaError as exc:
            return _failure_result(
                model,
                prompt,
                temperature,
                run,
                attempt,
                started,
                raw_output,
                str(exc),
                first_attempt_schema_valid,
            )

        raw_output = response.response

        try:
            task = validate_model_json(TaskExtraction, raw_output)
        except ValidationError as exc:
            validation_error = exc
            if attempt == 1:
                first_attempt_schema_valid = False
            continue

        if attempt == 1:
            first_attempt_schema_valid = True

        return TemperatureStudyResult(
            model_name=model,
            prompt_id=prompt.prompt_id,
            prompt=prompt.text,
            temperature=temperature,
            run=run,
            success=True,
            first_attempt_schema_valid=first_attempt_schema_valid,
            attempts=attempt,
            total_latency_s=round(perf_counter() - started, 4),
            task=task.task,
            due_date=task.due_date,
            priority=task.priority,
            category=task.category,
            normalized_output=canonical_task_json(task),
            raw_output=raw_output,
            error=None,
        )

    return _failure_result(
        model,
        prompt,
        temperature,
        run,
        max_retries + 1,
        started,
        raw_output,
        "Model failed to return valid JSON after retry.",
        first_attempt_schema_valid,
    )


def canonical_task_json(task: TaskExtraction) -> str:
    """Normalize a task object so exact consistency can be counted."""

    return json.dumps(task.model_dump(mode="json"), sort_keys=True)


def summarize_temperature_results(results: list[TemperatureStudyResult]) -> pd.DataFrame:
    """Compute variation, schema failure, latency, and consistency metrics."""

    data = pd.DataFrame([result.__dict__ for result in results])
    if data.empty:
        return data

    grouped_rows: list[dict[str, object]] = []
    for (model_name, temperature), group in data.groupby(["model_name", "temperature"]):
        successful_outputs = group.loc[group["success"], "normalized_output"].dropna()
        unique_outputs = successful_outputs.nunique()
        consistency_scores: list[float] = []
        unique_outputs_by_prompt: list[int] = []
        for _, prompt_group in group.groupby("prompt_id"):
            prompt_outputs = prompt_group.loc[prompt_group["success"], "normalized_output"].dropna()
            unique_outputs_by_prompt.append(int(prompt_outputs.nunique()))
            if prompt_outputs.empty:
                consistency_scores.append(0.0)
                continue
            consistency_scores.append(
                float(prompt_outputs.value_counts().iloc[0]) / len(prompt_group)
            )

        grouped_rows.append(
            {
                "model_name": model_name,
                "temperature": temperature,
                "generations": len(group),
                "final_schema_failure_rate": round(1 - float(group["success"].mean()), 4),
                "first_attempt_schema_failure_rate": round(
                    1 - float(group["first_attempt_schema_valid"].mean()),
                    4,
                ),
                "avg_total_latency_s": round(float(group["total_latency_s"].mean()), 4),
                "unique_successful_outputs": int(unique_outputs),
                "avg_unique_outputs_per_prompt": round(
                    sum(unique_outputs_by_prompt) / max(len(unique_outputs_by_prompt), 1),
                    4,
                ),
                "answer_consistency": round(
                    sum(consistency_scores) / max(len(consistency_scores), 1),
                    4,
                ),
                "avg_attempts": round(float(group["attempts"].mean()), 4),
            }
        )

    return pd.DataFrame(grouped_rows)


def find_variation_examples(
    results: list[TemperatureStudyResult],
    *,
    temperature: float = 0.7,
    limit: int = 3,
) -> list[dict[str, object]]:
    """Return prompts where repeated runs produced different valid outputs."""

    data = pd.DataFrame([result.__dict__ for result in results])
    if data.empty:
        return []

    examples: list[dict[str, object]] = []
    filtered = data[(data["temperature"] == temperature) & (data["success"])]
    for prompt_id, group in filtered.groupby("prompt_id"):
        unique_outputs = group["normalized_output"].dropna().unique().tolist()
        if len(unique_outputs) <= 1:
            continue
        examples.append(
            {
                "prompt_id": prompt_id,
                "model_name": str(group.iloc[0]["model_name"]),
                "temperature": temperature,
                "prompt": str(group.iloc[0]["prompt"]),
                "outputs": unique_outputs[:3],
            }
        )
        if len(examples) >= limit:
            break

    return examples


def write_temperature_results(results: list[TemperatureStudyResult], output_path: Path) -> None:
    """Write detailed 60-generation temperature study rows."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [result.__dict__ for result in results]
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_temperature_summary(summary: pd.DataFrame, output_path: Path) -> None:
    """Write aggregate temperature reliability metrics."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)


def _failure_result(
    model: str,
    prompt: TemperaturePrompt,
    temperature: float,
    run: int,
    attempts: int,
    started: float,
    raw_output: str | None,
    error: str,
    first_attempt_schema_valid: bool,
) -> TemperatureStudyResult:
    return TemperatureStudyResult(
        model_name=model,
        prompt_id=prompt.prompt_id,
        prompt=prompt.text,
        temperature=temperature,
        run=run,
        success=False,
        first_attempt_schema_valid=first_attempt_schema_valid,
        attempts=attempts,
        total_latency_s=round(perf_counter() - started, 4),
        task=None,
        due_date=None,
        priority=None,
        category=None,
        normalized_output=None,
        raw_output=raw_output,
        error=error,
    )

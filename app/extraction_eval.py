"""Structured task-extraction evaluation: validity, accuracy, grounding, consistency.

Two decoding modes are compared:

- "constrained": the JSON schema is passed in Ollama's `format` field. Ollama
  then uses grammar-constrained decoding, so the model can only emit tokens
  that keep the output schema-valid (including the enum values). Schema
  validity in this mode is therefore guaranteed by construction - it is NOT
  evidence about the model. What this mode measures is *accuracy*.
- "prompt_only": no `format`; the schema is only described in the prompt.
  This measures whether the model itself produces valid JSON, and is the only
  mode in which the retry path is actually exercised.

Accuracy is scored against gold labels. Gold priority/category follow from
the explicit rules in the extraction prompt (`app/task_extractor.py`).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from time import perf_counter

import pandas as pd
from pydantic import ValidationError

from app.checks import parse_json_lenient
from app.ollama_client import OllamaClient, OllamaError
from app.runtime import GenerationConfig
from app.schemas import TaskExtraction, json_schema_for, validate_model_json
from app.stats import bootstrap_ci
from app.task_extractor import SYSTEM_PROMPT, build_task_extraction_prompt


MODES = ("constrained", "prompt_only")


@dataclass(frozen=True)
class TaskPrompt:
    """One extraction input with its gold answer.

    - gold_priority / gold_category: the single correct label per the prompt rules.
    - due_tokens: every token must appear in the extracted due_date.
    - task_tokens: every token (substring) must appear in the extracted task.
    """

    prompt_id: str
    text: str
    gold_priority: str
    gold_category: str
    due_tokens: tuple[str, ...]
    task_tokens: tuple[str, ...]


TASK_PROMPTS: list[TaskPrompt] = [
    TaskPrompt("task_01", "Remind me to submit my AI assignment tomorrow at 8 PM and mark it high priority.",
               "high", "academic", ("tomorrow", "8"), ("submit", "assignment")),
    TaskPrompt("task_02", "Add a task to send the Q2 sales deck to Maria next Friday morning. It is work and medium priority.",
               "medium", "work", ("friday", "morning"), ("send", "deck")),
    TaskPrompt("task_03", "I need to book a dentist appointment sometime next week, not urgent.",
               "low", "personal", ("next week",), ("dentist",)),
    TaskPrompt("task_04", "Please remind me tonight at 9 to pay the electricity bill. This is important.",
               "high", "personal", ("tonight", "9"), ("electricity",)),
    TaskPrompt("task_05", "Create a reminder for Monday 10 AM to review my colleague's pull request for the benchmark code.",
               "medium", "work", ("monday", "10"), ("review", "pull request")),
    TaskPrompt("task_06", "Tomorrow afternoon I should call my advisor about the research proposal, high priority.",
               "high", "academic", ("tomorrow", "afternoon"), ("advisor",)),
    TaskPrompt("task_07", "Put grocery shopping for Saturday on my list. It is personal and low priority.",
               "low", "personal", ("saturday",), ("grocer",)),
    TaskPrompt("task_08", "Remind me on June 20 at 3 PM to renew the software license for the office.",
               "medium", "work", ("june", "20", "3"), ("renew", "license")),
    TaskPrompt("task_09", "Need to prepare slides for the machine learning seminar by Wednesday evening.",
               "medium", "academic", ("wednesday", "evening"), ("slides",)),
    TaskPrompt("task_10", "Set a task for this weekend: clean out the garage and donate old clothes.",
               "medium", "personal", ("weekend",), ("garage",)),
]

TASK_PROMPTS_BY_ID = {prompt.prompt_id: prompt for prompt in TASK_PROMPTS}

# Tokens that may appear in a due date without being "content" that must be
# grounded in the input text.
_DATE_STOPWORDS = {"at", "on", "by", "the", "a", "an", "in", "of", "before", "until", "pm", "am", "p", "m", "this", "next", "unspecified", "o", "clock"}


@dataclass(frozen=True)
class ExtractionResult:
    model_name: str
    mode: str
    prompt_id: str
    prompt: str
    temperature: float
    run: int
    seed: int | None
    success: bool
    first_attempt_valid: bool
    first_attempt_lenient_valid: bool
    retry_recovered: bool
    attempts: int
    total_latency_s: float
    task: str | None
    due_date: str | None
    priority: str | None
    category: str | None
    normalized_output: str | None
    raw_first_output: str | None
    raw_output: str | None
    error: str | None
    priority_correct: bool
    category_correct: bool
    due_date_correct: bool
    task_correct: bool
    due_date_grounded: bool | None
    all_fields_correct: bool


# ---------------------------------------------------------------------- #
# Scoring
# ---------------------------------------------------------------------- #
def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def due_date_is_grounded(due_date: str, source_text: str) -> bool:
    """True iff every content token of due_date appears in the source text.

    Catches invented dates/times, e.g. due_date "tomorrow 8 PM" for an input
    that only says "tomorrow afternoon" (observed in the v1 run).
    """

    source = set(_tokens(source_text))
    content = [token for token in _tokens(due_date) if token not in _DATE_STOPWORDS]
    return all(token in source for token in content)


def score_task(prompt: TaskPrompt, task: TaskExtraction | None) -> dict[str, bool | None]:
    if task is None:
        return {
            "priority_correct": False,
            "category_correct": False,
            "due_date_correct": False,
            "task_correct": False,
            "due_date_grounded": None,
            "all_fields_correct": False,
        }
    due = task.due_date.lower()
    text = task.task.lower()
    fields = {
        "priority_correct": task.priority == prompt.gold_priority,
        "category_correct": task.category == prompt.gold_category,
        "due_date_correct": all(token in due for token in prompt.due_tokens),
        "task_correct": all(token in text for token in prompt.task_tokens),
    }
    return {
        **fields,
        "due_date_grounded": due_date_is_grounded(task.due_date, prompt.text),
        "all_fields_correct": all(fields.values()),
    }


def canonical_task_json(task: TaskExtraction) -> str:
    return json.dumps(task.model_dump(mode="json"), sort_keys=True)


def _lenient_valid(raw: str) -> bool:
    try:
        TaskExtraction.model_validate(parse_json_lenient(raw))
        return True
    except (ValueError, ValidationError):
        return False


# ---------------------------------------------------------------------- #
# Generation
# ---------------------------------------------------------------------- #
def run_extraction(
    *,
    client: OllamaClient,
    model: str,
    prompt: TaskPrompt,
    temperature: float,
    run: int,
    mode: str = "constrained",
    max_retries: int = 1,
    config: GenerationConfig | None = None,
) -> ExtractionResult:
    """One extraction (with up to `max_retries` retries); latency includes retries.

    Validation is strict: the raw response must be a JSON object matching the
    schema. `first_attempt_lenient_valid` additionally records whether the
    first response would have been valid after stripping markdown fences, to
    separate formatting noise from genuine schema errors.
    """

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    config = config or GenerationConfig()
    output_format = json_schema_for(TaskExtraction) if mode == "constrained" else None

    started = perf_counter()
    raw_output: str | None = None
    raw_first: str | None = None
    first_valid = False
    validation_error: ValidationError | None = None
    task: TaskExtraction | None = None
    attempts = 0
    error: str | None = None

    for attempt in range(1, max_retries + 2):
        attempts = attempt
        extraction_prompt = build_task_extraction_prompt(
            prompt.text, validation_error=validation_error, raw_output=raw_output
        )
        try:
            response = client.generate(
                model=model,
                prompt=extraction_prompt,
                system_prompt=SYSTEM_PROMPT,
                temperature=temperature,
                stream=False,
                output_format=output_format,
                options=config.options(run=run),
                keep_alive=config.keep_alive,
            )
        except OllamaError as exc:
            error = str(exc)
            break

        raw_output = response.response
        if attempt == 1:
            raw_first = raw_output
        try:
            task = validate_model_json(TaskExtraction, raw_output)
        except ValidationError as exc:
            validation_error = exc
            continue
        if attempt == 1:
            first_valid = True
        break

    if task is None and error is None:
        error = "Model failed to return valid JSON after retry."

    return ExtractionResult(
        model_name=model,
        mode=mode,
        prompt_id=prompt.prompt_id,
        prompt=prompt.text,
        temperature=temperature,
        run=run,
        seed=config.seed_for_run(run),
        success=task is not None,
        first_attempt_valid=first_valid,
        first_attempt_lenient_valid=_lenient_valid(raw_first) if raw_first is not None else False,
        retry_recovered=task is not None and not first_valid,
        attempts=attempts,
        total_latency_s=round(perf_counter() - started, 4),
        task=task.task if task else None,
        due_date=task.due_date if task else None,
        priority=task.priority if task else None,
        category=task.category if task else None,
        normalized_output=canonical_task_json(task) if task else None,
        raw_first_output=raw_first,
        raw_output=raw_output,
        error=error,
        **score_task(prompt, task),
    )


def run_extraction_suite(
    *,
    client: OllamaClient,
    models: Sequence[str],
    temperatures: Sequence[float] = (0.0,),
    modes: Sequence[str] = MODES,
    runs: int = 3,
    prompts: Sequence[TaskPrompt] = TASK_PROMPTS,
    max_retries: int = 1,
    config: GenerationConfig | None = None,
    isolate_models: bool = True,
    shuffle_seed: int = 0,
    progress: bool = True,
) -> list[ExtractionResult]:
    """Models are run one at a time (others unloaded); within a model the
    (prompt, mode, temperature, run) order is shuffled with a fixed seed."""

    import random

    config = config or GenerationConfig()
    rng = random.Random(shuffle_seed)
    results: list[ExtractionResult] = []
    for model in models:
        if isolate_models:
            client.unload_all()
        jobs = [(p, mode, t, r) for p in prompts for mode in modes for t in temperatures for r in range(1, runs + 1)]
        rng.shuffle(jobs)
        for index, (prompt, mode, temperature, run) in enumerate(jobs, start=1):
            result = run_extraction(
                client=client, model=model, prompt=prompt, temperature=temperature,
                run=run, mode=mode, max_retries=max_retries, config=config,
            )
            results.append(result)
            if progress:
                status = "ok" if result.success else "FAIL"
                print(f"[extract {model}] {index}/{len(jobs)} {prompt.prompt_id} {mode} t={temperature} run={run}: {status}"
                      f" all_correct={result.all_fields_correct}")
    return results


# ---------------------------------------------------------------------- #
# Summaries
# ---------------------------------------------------------------------- #
def results_frame(results: Iterable[ExtractionResult]) -> pd.DataFrame:
    return pd.DataFrame([asdict(result) for result in results])


def write_extraction_results(results: Iterable[ExtractionResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    results_frame(results).to_csv(path, index=False)


def _consistency(group: pd.DataFrame) -> dict[str, float]:
    """Consistency across repeated runs of the same prompt.

    - fully_consistent_prompt_rate: share of prompts where ALL runs succeeded
      and produced the identical normalized JSON.
    - label_consistent_prompt_rate: share of prompts where all runs agree on
      (priority, category) - ignores wording differences in task/due_date.
    - mean_modal_agreement: per prompt, share of runs equal to the most common
      output (failures count as disagreement), averaged over prompts. With 3
      runs this is 1/3, 2/3 or 1 per prompt. It is NOT the share of prompts
      that were consistent.
    - avg_unique_outputs_per_prompt: distinct successful outputs per prompt.
    """

    full, label, modal, unique = [], [], [], []
    for _, prompt_group in group.groupby("prompt_id"):
        outputs = prompt_group["normalized_output"]
        ok = prompt_group["success"].astype(bool)
        full.append(bool(ok.all() and outputs.nunique() == 1))
        labels = prompt_group.loc[ok, ["priority", "category"]].drop_duplicates()
        label.append(bool(ok.all() and len(labels) == 1))
        successful = outputs[ok].dropna()
        modal.append(float(successful.value_counts().iloc[0]) / len(prompt_group) if not successful.empty else 0.0)
        unique.append(int(successful.nunique()))
    count = max(len(full), 1)
    return {
        "fully_consistent_prompt_rate": sum(full) / count,
        "label_consistent_prompt_rate": sum(label) / count,
        "mean_modal_agreement": sum(modal) / count,
        "avg_unique_outputs_per_prompt": sum(unique) / count,
    }


def summarize_extraction(
    data: pd.DataFrame,
    by: Sequence[str] = ("model_name", "mode", "temperature"),
    n_boot: int = 2000,
) -> pd.DataFrame:
    """Validity, accuracy, grounding and consistency per group.

    Failed generations count as incorrect for every accuracy field (the
    denominator is all generations, not just successful ones).
    `all_fields_correct` gets a 95% bootstrap CI that resamples prompts.
    """

    if data.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for keys, group in data.groupby(list(by)):
        keys = keys if isinstance(keys, tuple) else (keys,)
        retried = group[~group["first_attempt_valid"].astype(bool)]
        per_prompt_acc = group.groupby("prompt_id")["all_fields_correct"].mean().to_numpy()
        point, lo, hi = bootstrap_ci(per_prompt_acc, n_boot=n_boot)
        grounded = group["due_date_grounded"].dropna().astype(bool)
        rows.append(
            {
                **dict(zip(by, keys)),
                "generations": len(group),
                "prompts": group["prompt_id"].nunique(),
                "first_attempt_valid_rate": group["first_attempt_valid"].mean(),
                "first_attempt_lenient_valid_rate": group["first_attempt_lenient_valid"].mean(),
                "final_valid_rate": group["success"].mean(),
                "retries_needed": len(retried),
                "retry_recovery_rate": (retried["success"].mean() if len(retried) else None),
                "priority_accuracy": group["priority_correct"].mean(),
                "category_accuracy": group["category_correct"].mean(),
                "due_date_accuracy": group["due_date_correct"].mean(),
                "task_accuracy": group["task_correct"].mean(),
                "all_fields_accuracy": point,
                "all_fields_ci_low": lo,
                "all_fields_ci_high": hi,
                "hallucinated_due_date_rate": (1 - grounded.mean()) if len(grounded) else None,
                "avg_latency_s": group["total_latency_s"].mean(),
                **_consistency(group),
            }
        )
    return pd.DataFrame(rows).round(4)


def error_examples(data: pd.DataFrame, limit: int = 12) -> pd.DataFrame:
    """Incorrect or ungrounded extractions, with the gold answer alongside."""

    if data.empty:
        return data
    wrong = data[(~data["all_fields_correct"].astype(bool)) | (data["due_date_grounded"] == False)]  # noqa: E712
    wrong = wrong.drop_duplicates(subset=["model_name", "mode", "prompt_id", "normalized_output"])
    rows = []
    for _, row in wrong.head(limit).iterrows():
        gold = TASK_PROMPTS_BY_ID.get(row["prompt_id"])
        rows.append(
            {
                "model_name": row["model_name"],
                "mode": row["mode"],
                "temperature": row["temperature"],
                "prompt": row["prompt"],
                "output": row["normalized_output"] or f"(invalid) {str(row['raw_output'])[:120]}",
                "gold": f"priority={gold.gold_priority}, category={gold.gold_category}" if gold else "",
                "problems": ", ".join(
                    name.replace("_correct", "")
                    for name in ("priority_correct", "category_correct", "due_date_correct", "task_correct")
                    if not row[name]
                ) + ("; due date not in input" if row["due_date_grounded"] == False else ""),  # noqa: E712
            }
        )
    return pd.DataFrame(rows)

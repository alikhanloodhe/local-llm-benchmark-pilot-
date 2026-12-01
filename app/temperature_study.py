"""Temperature study: how sampling temperature affects structured extraction.

Questions answered (per model, per decoding mode):
1. Validity   - does higher temperature break JSON when it is NOT constrained
                (prompt_only mode)? In constrained mode validity is guaranteed
                by the grammar, so only accuracy/consistency are meaningful.
2. Accuracy   - does temperature change how often fields are correct?
3. Grounding  - does it increase invented due dates?
4. Consistency- how often do repeated runs agree? (see
                `extraction_eval._consistency` for exact definitions)

Each repeated run uses a different but fixed seed (seed + run - 1), so the
variation at temperature > 0 is real sampling variation and the whole study
can be replayed exactly.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from app.extraction_eval import (
    MODES,
    ExtractionResult,
    TASK_PROMPTS_BY_ID,
    results_frame,
    run_extraction_suite,
    summarize_extraction,
)
from app.ollama_client import OllamaClient
from app.runtime import GenerationConfig


TEMPERATURES = (0.0, 0.7)
RUNS_PER_PROMPT = 5


def run_temperature_study(
    *,
    client: OllamaClient,
    models: Sequence[str],
    temperatures: Sequence[float] = TEMPERATURES,
    runs_per_prompt: int = RUNS_PER_PROMPT,
    modes: Sequence[str] = MODES,
    config: GenerationConfig | None = None,
    progress: bool = True,
) -> list[ExtractionResult]:
    return run_extraction_suite(
        client=client,
        models=models,
        temperatures=temperatures,
        modes=modes,
        runs=runs_per_prompt,
        config=config,
        progress=progress,
    )


def summarize_temperature_results(results: Sequence[ExtractionResult] | pd.DataFrame) -> pd.DataFrame:
    data = results if isinstance(results, pd.DataFrame) else results_frame(results)
    return summarize_extraction(data, by=("model_name", "mode", "temperature"))


def find_variation_examples(
    results: Sequence[ExtractionResult] | pd.DataFrame,
    *,
    temperature: float = 0.7,
    mode: str = "constrained",
    limit: int = 4,
) -> list[dict[str, object]]:
    """Prompts whose repeated runs disagreed on priority or category first
    (semantic changes), then on wording only."""

    data = results if isinstance(results, pd.DataFrame) else results_frame(results)
    if data.empty:
        return []
    subset = data[(data["temperature"] == temperature) & (data["mode"] == mode) & (data["success"].astype(bool))]

    semantic, wording = [], []
    for (model, prompt_id), group in subset.groupby(["model_name", "prompt_id"]):
        outputs = group["normalized_output"].dropna().unique().tolist()
        if len(outputs) <= 1:
            continue
        gold = TASK_PROMPTS_BY_ID.get(prompt_id)
        example = {
            "model_name": model,
            "prompt_id": prompt_id,
            "temperature": temperature,
            "mode": mode,
            "prompt": str(group.iloc[0]["prompt"]),
            "gold": f"priority={gold.gold_priority}, category={gold.gold_category}" if gold else "",
            "outputs": outputs[:4],
            "label_changed": len(group[["priority", "category"]].drop_duplicates()) > 1,
        }
        (semantic if example["label_changed"] else wording).append(example)
    return (semantic + wording)[:limit]

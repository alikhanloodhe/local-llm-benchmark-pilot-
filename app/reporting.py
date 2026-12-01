"""Markdown report generation. Every number comes from the run's CSVs.

Rules the generated text follows:
- Every headline estimate is shown with its 95% CI.
- A difference between models is described as a difference only if the 95% CI
  of the paired difference excludes zero; otherwise the report says the
  models are "not distinguishable on this benchmark".
- Nothing here is hand-written per run, so reports can always be regenerated
  with `python run_all.py --rescore <run_dir>`.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from app.evaluator import describe_checks
from app.extraction_eval import error_examples
from app.prompts import PHASE_2_PROMPTS


# ---------------------------------------------------------------------- #
# Formatting helpers
# ---------------------------------------------------------------------- #
def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or (not isinstance(value, str) and pd.isna(value))


def fmt(value: Any, digits: int = 2, pct: bool = False, unit: str = "") -> str:
    if _missing(value):
        return "n/a"
    value = float(value)
    if pct:
        return f"{value * 100:.{max(digits - 2, 0)}f}%"
    if abs(value) >= 1000:
        return f"{value:,.0f}{unit}"
    return f"{value:.{digits}f}{unit}"


def fmt_ci(value: Any, low: Any, high: Any, digits: int = 2, pct: bool = False, unit: str = "") -> str:
    if _missing(value):
        return "n/a"
    if _missing(low) or _missing(high):
        return fmt(value, digits, pct, unit)
    return f"{fmt(value, digits, pct, unit)} [{fmt(low, digits, pct)}–{fmt(high, digits, pct)}]"


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(map(str, header)) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join("" if _missing(v) else str(v).replace("|", "\\|").replace("\n", " ") for v in row) + " |")
    return "\n".join(lines)


def frame_to_markdown(data: pd.DataFrame, digits: int = 3) -> str:
    rows = [[fmt(v, digits) if isinstance(v, float) else v for v in row] for row in data.itertuples(index=False)]
    return markdown_table(list(data.columns), rows)


def _get(row: pd.Series, column: str) -> Any:
    return row[column] if column in row.index else None


# ---------------------------------------------------------------------- #
# Shared sections
# ---------------------------------------------------------------------- #
def environment_section(env: dict[str, Any]) -> str:
    config = env.get("generation_config", {})
    rows = [
        ["Captured", env.get("captured_at")],
        ["Hardware", f"{env.get('hardware_model') or ''} {env.get('cpu_brand') or ''}".strip()],
        ["CPU cores (physical/logical)", f"{env.get('cpu_physical_cores')}/{env.get('cpu_logical_cores')}"],
        ["Memory", f"{env.get('total_memory_gib')} GiB"],
        ["On AC power", env.get("on_ac_power")],
        ["OS", env.get("platform")],
        ["Python", env.get("python")],
        ["Ollama", env.get("ollama_version")],
        ["num_ctx / num_predict / seed", f"{config.get('num_ctx')} / {config.get('num_predict')} / {config.get('seed')}"],
        ["Command", f"`{env.get('command')}`"],
    ]
    model_rows = [
        [f"`{m.get('model_name')}`", m.get("family"), m.get("gguf_architecture"), m.get("parameter_size"),
         m.get("quantization_level"), fmt(m.get("size_gb"), 2, unit=" GB"), (m.get("digest") or "")[:12]]
        for m in env.get("models", [])
    ]
    return "\n".join(
        [
            "## Environment",
            "",
            markdown_table(["Item", "Value"], rows),
            "",
            markdown_table(["Model", "Family", "GGUF arch", "Params", "Quant", "Disk", "Digest"], model_rows),
            "",
            "_`GGUF arch` is the tensor layout Ollama reports, not the model family (Mistral 7B reports `llama`)._",
        ]
    )


def _pair_sentence(pairwise: pd.DataFrame, metric: str, a: str, b: str, higher_is_better: bool, label: str, pct: bool = False) -> str | None:
    rows = pairwise[(pairwise["metric"] == metric) & (
        ((pairwise["model_a"] == a) & (pairwise["model_b"] == b)) | ((pairwise["model_a"] == b) & (pairwise["model_b"] == a))
    )]
    if rows.empty:
        return None
    row = rows.iloc[0]
    sign = 1 if row["model_a"] == a else -1
    diff, lo, hi = sign * row["mean_diff_a_minus_b"], sign * row["ci_low"], sign * row["ci_high"]
    lo, hi = min(lo, hi), max(lo, hi)
    span = f"{fmt(diff, 3, pct)} (95% CI {fmt(lo, 3, pct)} to {fmt(hi, 3, pct)}, n={int(row['n_units'])} prompts)"
    if not row["distinguishable"]:
        return f"- {label}: `{a}` vs `{b}` differ by {span} — **not distinguishable** on this benchmark."
    better = a if (diff > 0) == higher_is_better else b
    return f"- {label}: `{better}` is better; `{a}` − `{b}` = {span}."


def interpretation(summary: pd.DataFrame, pairwise: pd.DataFrame) -> list[str]:
    lines: list[str] = []
    models = summary["model_name"].tolist()
    specs = [
        ("tokens_per_second", "decode_tps", True, "Decode speed (tok/s)", False),
        ("time_to_first_token_s", "ttft_median_s", False, "Time to first token (s)", False),
        ("correctness_rate", "correctness_rate", True, "Correctness check pass rate", True),
        ("overall_score", "overall_score", True, "All-checks pass rate", True),
    ]
    for metric, column, higher, label, pct in specs:
        if column not in summary or summary[column].isna().all():
            continue
        ranked = summary.sort_values(column, ascending=not higher)
        best = ranked.iloc[0]["model_name"]
        for other in models:
            if other == best:
                continue
            sentence = _pair_sentence(pairwise, metric, best, other, higher, label, pct)
            if sentence:
                lines.append(sentence)
    return lines


LIMITATIONS = """## Limitations (read before quoting any number)

- **Small benchmark.** 30 prompts (and 10 extraction inputs). The CIs show how much
  uncertainty that implies; differences whose CI includes zero are not findings.
- **Checks are narrow.** Correctness checks verify specific answers (arithmetic,
  labels, field values, unit tests). Coverage checks only confirm key content is
  mentioned; they do not judge fluency or helpfulness. Open-ended quality is not
  scored by a human or a judge model here.
- **Constrained decoding.** In `constrained` mode Ollama forces schema-valid JSON,
  so 100% validity there is a property of the decoder, not the model.
- **Latency depends on output length.** Models that write more take longer. Compare
  speed with decode tokens/sec; total latency is reported for user-experience context.
- **Memory.** `model_resident_mb` is Ollama's own accounting (`/api/ps`) at a fixed
  `num_ctx`; it includes the KV cache, so it changes with context length.
- **One machine, one Ollama version.** Results are specific to the environment above.
- **Prompt formatting differs by model** (each model's chat template), so input token
  counts are not identical across models even for the same prompt.
"""


# ---------------------------------------------------------------------- #
# Model comparison report
# ---------------------------------------------------------------------- #
def standard_table(summary: pd.DataFrame) -> str:
    models = summary["model_name"].tolist()
    by_model = {row["model_name"]: row for _, row in summary.iterrows()}

    def row(label: str, render) -> list[str]:
        return [label] + [render(by_model[m]) for m in models]

    def ci(col: str, digits: int = 2, pct: bool = False):
        return lambda r: fmt_ci(_get(r, col), _get(r, f"{col}_ci_low"), _get(r, f"{col}_ci_high"), digits, pct)

    rows = [
        ["**Speed**"] + [""] * len(models),
        row("Decode speed (tok/s)", ci("decode_tps", 1)),
        row("Time to first token, median (s)", ci("ttft_median_s", 3)),
        row("Prefill speed, median (tok/s)", lambda r: fmt(_get(r, "prefill_tps_median"), 0)),
        row("End-to-end latency, mean (s)", ci("mean_latency_s", 2)),
        row("End-to-end latency, median (s)", lambda r: fmt(_get(r, "median_latency_s"), 2)),
        row("Output tokens, mean", lambda r: fmt(_get(r, "mean_output_tokens"), 0)),
        row("Latency per output token (ms)", ci("ms_per_token", 1)),
        row("Model load time, median (s)", lambda r: fmt(_get(r, "load_time_s_median"), 2)),
        ["**Memory**"] + [""] * len(models),
        row("Model resident memory (MB, /api/ps)", lambda r: fmt(_get(r, "model_resident_mb"), 0)),
        row("…of which GPU/Metal (MB)", lambda r: fmt(_get(r, "model_vram_mb"), 0)),
        row("Ollama process RSS, peak (MB)", lambda r: fmt(_get(r, "ollama_rss_peak_mb"), 0)),
        ["**Quality (check pass rates)**"] + [""] * len(models),
        row("Correctness checks passed", ci("correctness_rate", 3, True)),
        row("Fully correct responses", ci("fully_correct_rate", 3, True)),
        row("Instruction/format checks passed", ci("constraint_rate", 3, True)),
        row("Coverage checks passed", ci("coverage_rate", 3, True)),
        row("All checks passed", ci("overall_score", 3, True)),
        ["**Structured extraction (temperature 0)**"] + [""] * len(models),
        row("Constrained: field accuracy (all 4 fields)", ci("constrained_accuracy", 3, True)),
        row("Constrained: invented due dates", lambda r: fmt(_get(r, "constrained_hallucinated_due_date"), 3, True)),
        row("Prompt-only: valid JSON on 1st attempt", lambda r: fmt(_get(r, "prompt_only_first_attempt_valid"), 3, True)),
        row("Prompt-only: valid after 1 retry", lambda r: fmt(_get(r, "prompt_only_final_valid"), 3, True)),
        row("Prompt-only: retries needed / recovered", lambda r: f"{fmt(_get(r, 'prompt_only_retries'), 0)} / {fmt(_get(r, 'prompt_only_retry_recovery'), 3, True)}"),
        row("Prompt-only: field accuracy", ci("prompt_only_accuracy", 3, True)),
        ["**Run hygiene**"] + [""] * len(models),
        row("Responses (prompts × repeats)", lambda r: f"{int(_get(r, 'n_responses'))} ({int(_get(r, 'n_prompts'))} × {int(_get(r, 'repeats'))})"),
        row("Hit num_predict cap (truncated)", lambda r: fmt(_get(r, "truncated_responses"), 0)),
        row("Cold loads during measurement", lambda r: fmt(_get(r, "cold_load_responses"), 0)),
    ]
    return markdown_table(["Metric", *[f"`{m}`" for m in models]], rows)


def failed_checks_table(quality: pd.DataFrame) -> str:
    rows = []
    for _, row in quality.iterrows():
        for name, outcome in json.loads(row["check_results"]).items():
            if outcome is False:
                rows.append({"model_name": row["model_name"], "check": f"{row['prompt_id']}:{name}"})
    if not rows:
        return "_No failed checks._"
    counts = pd.DataFrame(rows).groupby(["check", "model_name"]).size().unstack("model_name", fill_value=0)
    runs = quality.groupby("model_name")["run"].nunique().max()
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
    table = counts.reset_index()
    return f"Counts are failures out of {runs} repetition(s) per model.\n\n" + frame_to_markdown(table, 0)


def checks_appendix() -> str:
    rows = [[r["prompt_id"], r["category"], r["check"], r["kind"], r["description"]] for r in describe_checks(PHASE_2_PROMPTS)]
    return markdown_table(["Prompt", "Category", "Check", "Kind", "Passes when"], rows)


def write_comparison_report(
    *,
    path: Path,
    title: str,
    intro: str,
    summary: pd.DataFrame,
    pairwise: pd.DataFrame,
    quality: pd.DataFrame,
    extraction: pd.DataFrame,
    env: dict[str, Any],
    charts_dir: Path,
    extra_sections: Sequence[str] = (),
) -> None:
    from app.model_comparison import quality_by_category

    rel_charts = charts_dir.relative_to(path.parent) if charts_dir.is_relative_to(path.parent) else charts_dir
    charts = sorted(charts_dir.glob("*.png")) if charts_dir.exists() else []
    pair_rows = [
        [r["metric"], f"`{r['model_a']}` − `{r['model_b']}`", fmt(r["mean_diff_a_minus_b"], 3),
         f"{fmt(r['ci_low'], 3)} to {fmt(r['ci_high'], 3)}", f"{r['a_better']}/{r['ties']}/{r['b_better']}",
         "yes" if r["distinguishable"] else "no"]
        for _, r in pairwise.iterrows()
    ]
    errors = error_examples(extraction[extraction["mode"] == "constrained"]) if not extraction.empty else pd.DataFrame()

    lines = [
        f"# {title}",
        "",
        intro,
        "",
        "_Generated automatically from the CSV files in this folder. Do not edit by hand; "
        "re-run `python run_all.py --rescore <this folder>` to regenerate._",
        "",
        "## Results",
        "",
        "Values are estimates with **95% bootstrap confidence intervals** in brackets "
        "(resampling prompts; repeated runs are averaged within each prompt first).",
        "",
        standard_table(summary),
        "",
        "## What the data supports",
        "",
        "Paired comparisons on the same prompts. A difference is reported only when its 95% CI excludes zero.",
        "",
        *(interpretation(summary, pairwise) or ["- No pairwise comparisons available."]),
        "",
        "### All paired comparisons",
        "",
        markdown_table(["Metric", "Difference", "Mean", "95% CI", "A better / tie / B better", "Distinguishable"], pair_rows)
        if pair_rows else "_Need at least two models._",
        "",
        "## Charts",
        "",
        *[f"![{chart.stem}]({rel_charts}/{chart.name})" for chart in charts],
        "",
        "## Quality by category (all-checks pass rate)",
        "",
        frame_to_markdown(quality_by_category(quality)) if not quality.empty else "_No quality data._",
        "",
        "## Which checks failed",
        "",
        failed_checks_table(quality) if not quality.empty else "",
        "",
        "## Structured extraction errors (constrained mode)",
        "",
        "Schema-valid outputs can still be wrong. These are incorrect or ungrounded extractions:",
        "",
        frame_to_markdown(errors) if not errors.empty else "_No extraction errors._",
        "",
        *extra_sections,
        environment_section(env),
        "",
        LIMITATIONS,
        "## Appendix: every evaluation check",
        "",
        checks_appendix(),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------- #
# Temperature report
# ---------------------------------------------------------------------- #
def write_temperature_report(
    *,
    path: Path,
    summary: pd.DataFrame,
    examples: list[dict[str, Any]],
    env: dict[str, Any],
    runs_per_prompt: int,
) -> None:
    rows = [
        [f"`{r['model_name']}`", r["mode"], fmt(r["temperature"], 1),
         fmt(r["first_attempt_valid_rate"], 3, True), fmt(r["final_valid_rate"], 3, True),
         fmt_ci(r["all_fields_accuracy"], r["all_fields_ci_low"], r["all_fields_ci_high"], 3, True),
         fmt(r["priority_accuracy"], 3, True), fmt(r["category_accuracy"], 3, True),
         fmt(r["hallucinated_due_date_rate"], 3, True),
         fmt(r["fully_consistent_prompt_rate"], 3, True), fmt(r["label_consistent_prompt_rate"], 3, True),
         fmt(r["avg_unique_outputs_per_prompt"], 2)]
        for _, r in summary.sort_values(["model_name", "mode", "temperature"]).iterrows()
    ]
    example_lines: list[str] = []
    for ex in examples:
        example_lines += [
            f"### `{ex['model_name']}` — {ex['prompt_id']} (temperature {ex['temperature']}, {ex['mode']})",
            "",
            f"Input: {ex['prompt']}  ",
            f"Gold: {ex['gold']}  ",
            f"Label changed between runs: **{'yes' if ex['label_changed'] else 'no (wording only)'}**",
            "",
            *[f"- `{output}`" for output in ex["outputs"]],
            "",
        ]
    lines = [
        "# Temperature Study: Structured Extraction",
        "",
        f"Each of 10 gold-labelled task inputs was extracted {runs_per_prompt} times per model, temperature, and "
        "decoding mode. Runs use different fixed seeds, so variation at temperature > 0 is genuine sampling variation "
        "and the study can be replayed exactly.",
        "",
        "_Generated automatically from `extraction_results.csv`._",
        "",
        "## Metric definitions",
        "",
        "- **1st-attempt valid / final valid**: raw output parses as JSON matching the schema, before / after one retry. "
        "In `constrained` mode this is guaranteed by Ollama's grammar-constrained decoding; it is only informative in `prompt_only` mode.",
        "- **Field accuracy**: all four fields correct versus the gold answer (failed generations count as wrong). 95% CI over prompts.",
        "- **Invented due date**: the extracted due date contains a word or number that is not in the input text.",
        "- **Fully consistent prompts**: share of prompts for which *every* run returned the identical JSON.",
        "- **Label-consistent prompts**: share of prompts for which every run agreed on priority and category (wording ignored).",
        "",
        "## Results",
        "",
        markdown_table(
            ["Model", "Mode", "Temp", "1st-attempt valid", "Final valid", "Field accuracy [95% CI]", "Priority acc.",
             "Category acc.", "Invented due date", "Fully consistent", "Label-consistent", "Unique outputs / prompt"],
            rows,
        ),
        "",
        "## Examples of run-to-run variation",
        "",
        *(example_lines or ["_No variation observed._", ""]),
        environment_section(env),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------- #
# Quantization report section
# ---------------------------------------------------------------------- #
def quantization_section(summary: pd.DataFrame, is_quant_study: bool, explanation: str) -> str:
    verdict = "**Valid quantization comparison.**" if is_quant_study else "**Not a quantization comparison.**"
    rows = [
        [f"`{r['model_name']}`", r.get("quantization"), fmt(r.get("approx_bits"), 0), fmt(r.get("size_gb"), 2, unit=" GB"),
         fmt(r.get("model_resident_mb"), 0),
         fmt_ci(r.get("decode_tps"), r.get("decode_tps_ci_low"), r.get("decode_tps_ci_high"), 1),
         fmt_ci(r.get("correctness_rate"), r.get("correctness_rate_ci_low"), r.get("correctness_rate_ci_high"), 3, True),
         fmt_ci(r.get("constrained_accuracy"), r.get("constrained_accuracy_ci_low"), r.get("constrained_accuracy_ci_high"), 3, True)]
        for _, r in summary.iterrows()
    ]
    return "\n".join(
        [
            "## Quantization variants",
            "",
            f"{verdict} {explanation}",
            "",
            markdown_table(["Variant", "Quant", "≈bits", "Disk", "Resident MB", "Decode tok/s", "Correctness", "Extraction accuracy"], rows),
            "",
        ]
    )


# ---------------------------------------------------------------------- #
# Index
# ---------------------------------------------------------------------- #
def write_results_index(
    *,
    path: Path,
    env: dict[str, Any],
    sections: Sequence[tuple[str, str, str]],
) -> None:
    """sections: (title, relative link, one-paragraph description)."""

    lines = [
        "# Results Index",
        "",
        f"Run captured {env.get('captured_at')} on {env.get('hardware_model') or ''} {env.get('cpu_brand') or ''}, "
        f"Ollama {env.get('ollama_version')}. Raw data for every number is in the CSV files next to each report, "
        "and `environment.json` records model digests and generation settings.",
        "",
        *[f"- [{title}]({link}): {description}" for title, link, description in sections],
        "",
        LIMITATIONS,
    ]
    path.write_text("\n".join(lines), encoding="utf-8")

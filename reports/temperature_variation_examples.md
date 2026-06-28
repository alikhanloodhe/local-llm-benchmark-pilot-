# Temperature Study: Reliability and Output Variation

## Overview

This report examines the effect of sampling temperature on structured output reliability and response consistency in a local task-extraction scenario. All generations were produced by `llama3.2:3b` served through [Ollama](https://ollama.com) using the `format` JSON mode with Pydantic validation.

The study asks two questions:

1. Does increasing temperature cause schema failures in structured JSON generation?
2. How much does output wording and semantic content vary between runs at different temperatures?

---

## Methodology

- **Model:** `llama3.2:3b` (Q4_K_M)
- **Task:** Extract a structured task object from natural language input
- **Schema:** `{ "task": str, "due_date": str, "priority": "low"|"medium"|"high", "category": "academic"|"work"|"personal"|"other" }`
- **Temperatures tested:** `0.0` (deterministic) and `0.7` (moderate sampling)
- **Runs per prompt:** 3 repetitions per temperature
- **Prompts:** 10 distinct task-extraction inputs
- **Total generations:** 60 (10 prompts × 2 temperatures × 3 runs)
- **Retry policy:** One retry permitted on schema validation failure

Artefacts:
- `reports/temperature_reliability_results.csv` — per-generation results
- `reports/temperature_reliability_summary.csv` — aggregated summary

---

## Summary Results

| Temperature | Total Generations | Schema Failure Rate | Unique Outputs | Avg Unique / Prompt | Answer Consistency |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 30 | 0.0% | 10 | 1.0 | 1.0000 |
| 0.7 | 30 | 0.0% | 26 | 2.6 | 0.4667 |

**Answer consistency** is defined as the proportion of prompts for which all three runs produced semantically identical outputs. A score of 1.0 means every prompt had perfectly consistent outputs across all three runs; a score of 0.47 means only 47% of prompts were fully consistent.

---

## Observations

### Schema reliability is not affected by temperature

Both temperatures produced zero schema failures across all 30 generations. The Ollama `format` parameter constrained the model's output to valid JSON regardless of sampling temperature, and Pydantic validation confirmed schema compliance in every case. This result suggests that for structured generation use cases, temperature can be tuned for output diversity without sacrificing schema reliability.

### Temperature 0.0 produces fully deterministic outputs

At `temperature=0.0`, the model produced exactly 10 unique outputs across 30 generations — one per distinct prompt — with an answer consistency score of 1.0. Every repetition of the same prompt returned character-identical JSON. This behaviour is expected and desirable for production pipelines where reproducibility is required, such as regression testing, audit trails, or batch processing where idempotency matters.

### Temperature 0.7 introduces meaningful semantic variation

At `temperature=0.7`, 26 unique outputs were produced across 30 generations. On average, each prompt yielded 2.6 distinct responses across its three runs, and only 47% of prompts were fully consistent. The variation was not random noise — it was semantically meaningful and occasionally changed the interpretation of the extracted task.

---

## Variation Examples

The examples below are drawn directly from the experiment results. They illustrate the types of variation observed at `temperature=0.7` compared to the deterministic baseline.

### Example 1 — Capitalisation and Category Shift

**Prompt:** *"Remind me to submit my AI assignment tomorrow at 8 PM and mark it high priority."*

| Run | Output |
|---|---|
| 1 | `{"category": "academic", "due_date": "tomorrow 8 PM", "priority": "high", "task": "Submit my AI assignment"}` |
| 2 | `{"category": "academic", "due_date": "tomorrow 8 PM", "priority": "high", "task": "submit my AI assignment"}` |
| 3 | `{"category": "work", "due_date": "tomorrow 8 PM", "priority": "high", "task": "Submit my AI assignment"}` |

**Observed variation:** Run 2 produced a lowercase task name (minor surface variation). Run 3 re-classified the category from `"academic"` to `"work"` — a semantic shift that would produce a different result in a downstream filter or routing system.

---

### Example 2 — Task Scope Expansion

**Prompt:** *"Add a task to send the Q2 sales deck to Maria next Friday morning. It is work and medium priority."*

| Run | Output |
|---|---|
| 1 | `{"category": "work", "due_date": "next Friday morning", "priority": "medium", "task": "send the Q2 sales deck to Maria"}` |
| 2 | `{"category": "work", "due_date": "next Friday morning", "priority": "medium", "task": "Send the Q2 sales deck to Maria next Friday morning"}` |

**Observed variation:** Run 2 embedded the due date into the task name field, producing redundancy. While the output remains schema-valid, task deduplication or display logic could treat these as different tasks.

---

### Example 3 — Category Ambiguity

**Prompt:** *"I need to book a dentist appointment sometime next week, not urgent."*

| Run | Output |
|---|---|
| 1 | `{"category": "work", "due_date": "next week", "priority": "medium", "task": "book a dentist appointment"}` |
| 2 | `{"category": "other", "due_date": "next week", "priority": "medium", "task": "Book a dentist appointment"}` |

**Observed variation:** The model categorised a personal health task as `"work"` in one run and `"other"` in another. Both outputs are schema-valid, but neither is entirely correct — the most natural classification would be `"personal"`. This illustrates how temperature-driven sampling can expose latent ambiguity in the prompt that a deterministic model would resolve to a single (potentially also incorrect) answer.

---

## Key Findings

1. **Use `temperature=0.0` for structured extraction pipelines** where reproducibility, auditability, or downstream idempotency is required.
2. **Temperature `0.7` does not break schema compliance** when the `format` parameter and a validation layer are in place, but it introduces semantic variability that may be undesirable in task management, data extraction, or classification systems.
3. **The variation at `temperature=0.7` is qualitatively meaningful**, not just cosmetic. Category misclassification and scope changes were observed, which would affect the correctness of any system consuming the extracted output.
4. **Higher temperature can be useful** in contexts where output diversity is desirable, such as generating multiple candidate interpretations for a human to review or for ensemble/voting approaches to structured extraction.

# Model Comparison Study

## Overview

This report presents a controlled comparison of three locally hosted language models — `llama3.2:3b`, `mistral:7b`, and `qwen2.5:7b` — evaluated on identical hardware using the same 30-prompt benchmark suite. The study measures inference speed, memory footprint, structured output reliability, and output quality across eight task categories.

All models were served through [Ollama](https://ollama.com) and evaluated without any cloud dependency.

---

## Hardware

| Component | Specification |
|---|---|
| Machine | MacBook Pro |
| Chip | Apple M4 Pro |
| CPU | 14 cores (10 performance, 4 efficiency) |
| GPU | 20-core Metal 4 |
| Unified Memory | 24 GB |
| OS | macOS 26.5.1 Tahoe |
| Python | 3.11.15 |

---

## Models

| Model | Family | Parameters | Quantization | Disk Size |
|---|---|---|---|---|
| `llama3.2:3b` | Llama | 3.2B | Q4_K_M | 2.0 GB |
| `mistral:7b` | Llama | 7.2B | Q4_K_M | 4.4 GB |
| `qwen2.5:7b` | Qwen2 | 7.6B | Q4_K_M | 4.7 GB |

`qwen2.5:7b` was selected as the third model because it was already installed locally and represents a different model family, enabling a cross-architecture comparison at the 7B scale.

---

## Methodology

**Performance benchmark**
- 30 prompts spanning eight categories: summarization, reasoning, classification, JSON extraction, coding, rewriting, instruction following, and multi-step planning.
- Each prompt was run once at `temperature=0.2`.
- Metrics recorded: time to first token (TTFT), total latency, tokens per second, and peak RAM.

**Structured output reliability**
- 10 task-extraction prompts evaluated against a fixed Pydantic schema.
- One retry permitted on validation failure.
- Run at `temperature=0.0` to isolate schema compliance from sampling variability.

**Output quality scoring**
- Each benchmark response scored 1–5 using a rubric covering: correctness, instruction adherence, response clarity, format reliability, and hallucination risk.
- Scores were assigned consistently across all three models.

**Artefacts**

| File | Contents |
|---|---|
| `reports/model_comparison_benchmark_results.csv` | Per-prompt latency, token, and memory measurements |
| `reports/model_comparison_schema_results.csv` | Per-prompt structured output pass/fail results |
| `reports/model_quality_scores.csv` | Per-prompt quality scores by model |
| `reports/model_comparison_summary.csv` | Aggregated summary across all models |

---

## Results

### Performance Summary

| Metric | llama3.2:3b | mistral:7b | qwen2.5:7b |
|---|---:|---:|---:|
| Avg latency (s) | 2.03 | 3.96 | 5.24 |
| Avg tokens/sec | 100.54 | 51.82 | 47.96 |
| Avg TTFT (s) | 0.24 | 0.22 | 0.35 |
| Peak memory (MB) | 13,689 | 13,634 | 13,456 |
| JSON success rate | 100.0% | 100.0% | 100.0% |
| Retries triggered | 0 | 0 | 0 |
| Avg quality score | 3.77 / 5 | 3.80 / 5 | 3.63 / 5 |

### Quality by Task Category

| Category | llama3.2:3b | mistral:7b | qwen2.5:7b |
|---|---:|---:|---:|
| Classification | 3.75 | 3.75 | 3.75 |
| Coding | 4.00 | 4.00 | 3.75 |
| Instruction following | 3.50 | 3.50 | 3.50 |
| JSON extraction | 3.50 | 3.50 | 3.00 |
| Multi-step planning | 3.33 | 3.67 | 3.00 |
| Reasoning | 4.00 | 4.00 | 4.00 |
| Rewriting | 4.00 | 4.00 | 4.00 |
| Summarization | 4.00 | 4.00 | 4.00 |

---

## Observations

**Speed**
`llama3.2:3b` was by far the fastest model, completing prompts in an average of 2.03 seconds — 1.95× faster than `mistral:7b` and 2.58× faster than `qwen2.5:7b`. Its throughput of 100.54 tokens/sec was roughly double that of either 7B model, reflecting the significant advantage of a smaller parameter count on Apple Silicon.

**Output quality**
Quality scores were closely grouped across all three models (3.63–3.80 out of 5), indicating that model size alone did not produce a dramatic quality gap on this task set. `mistral:7b` achieved the highest overall average (3.80/5), primarily due to stronger performance on multi-step planning tasks. `llama3.2:3b` followed closely at 3.77/5. `qwen2.5:7b` trailed slightly at 3.63/5, with its largest shortfall on JSON extraction and multi-step planning.

**Structured output reliability**
All three models achieved a 100% JSON success rate with zero retries required. This confirms that Ollama's `format` parameter combined with Pydantic validation is a robust approach to structured generation at `temperature=0.0`, even for the smallest model tested.

**Memory**
Peak memory usage was similar across all three models (13,456–13,689 MB), which is expected given that the Apple Silicon unified memory architecture does not draw a hard boundary between CPU and GPU allocations. The differences were not operationally significant on a 24 GB system.

**Efficiency (quality per latency)**
When quality score is divided by average latency — a proxy for output value per unit of time — `llama3.2:3b` scores 1.86, compared to 0.96 for `mistral:7b` and 0.69 for `qwen2.5:7b`. For interactive assistant workloads where response time is perceptible to the user, `llama3.2:3b` delivers the best overall value.

---

## Recommendations

| Use Case | Recommended Model |
|---|---|
| Interactive local assistant (speed-critical) | `llama3.2:3b` |
| Quality-focused reasoning and writing tasks | `mistral:7b` |
| General-purpose balanced workloads | `llama3.2:3b` |
| Cross-architecture exploration | `qwen2.5:7b` |

For most offline assistant scenarios on this hardware, `llama3.2:3b` is the practical default. Its speed advantage is substantial, its quality scores are nearly identical to the 7B models across most categories, and its 2.0 GB footprint leaves considerably more memory headroom for concurrent applications.

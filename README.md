# Local AI Assistant Benchmark Lab

A fully offline AI assistant and benchmark framework built with Python, FastAPI, Pydantic, and Ollama. This project evaluates the real-world trade-offs of running large language models locally — measuring inference speed, memory usage, structured output reliability, and output quality across three model families on Apple Silicon.

---

## Contents

- [Problem Statement](#problem-statement)
- [System Architecture](#system-architecture)
- [Hardware](#hardware)
- [Models Tested](#models-tested)
- [Benchmark Methodology](#benchmark-methodology)
- [Results Summary](#results-summary)
- [Structured Output Reliability](#structured-output-reliability)
- [Temperature Study](#temperature-study)
- [Quantization Study](#quantization-study)
- [Key Findings](#key-findings)
- [API Reference](#api-reference)
- [How to Run](#how-to-run)
- [Running Studies](#running-studies)
- [Test Suite](#test-suite)
- [Reports](#reports)
- [Future Work](#future-work)

---

## Problem Statement

Local inference is attractive when data privacy, offline availability, or predictable latency are priorities. However, the trade-offs are hardware-dependent and non-obvious: a model that performs well in a cloud environment may behave very differently under 4-bit quantization on a laptop CPU/GPU. This project builds a usable offline assistant and measures those trade-offs empirically rather than relying on published benchmarks from different hardware configurations.

---

## System Architecture

```
FastAPI application
  └── OllamaClient          HTTP wrapper for local Ollama inference
        └── Local Ollama    Model serving (llama3.2:3b / mistral:7b / qwen2.5:7b)
              └── Pydantic  Schema validation + structured output enforcement
                    └── Retry logic + benchmark logging → CSV export
```

**Core capabilities:**

- Offline inference via Ollama with no external API calls
- Per-request model selection and temperature control
- Structured JSON generation with Pydantic schema enforcement
- Automatic retry on schema validation failure
- Benchmark logging to CSV with per-prompt latency, throughput, and memory metrics
- REST API with endpoints for chat, summarization, classification, task extraction, and benchmarking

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

## Models Tested

| Model | Family | Parameters | Quantization | Disk Size |
|---|---|---|---|---|
| `llama3.2:3b` | Llama | 3.2B | Q4_K_M | 2.0 GB |
| `mistral:7b` | Llama | 7.2B | Q4_K_M | 4.4 GB |
| `qwen2.5:7b` | Qwen2 | 7.6B | Q4_K_M | 4.7 GB |

All models were pulled from the Ollama registry and run locally without modification. `qwen2.5:7b` was included as a cross-architecture reference point, representing the Qwen2 family alongside the two Llama-family models.

---

## Benchmark Methodology

**Prompt set:** 30 prompts across eight task categories — summarization, reasoning, classification, JSON extraction, coding, rewriting, instruction following, and multi-step planning.

**Metrics recorded per prompt:**

| Metric | Description |
|---|---|
| `time_to_first_token_s` | Time from request submission to first token received |
| `total_latency_s` | End-to-end time to complete generation |
| `tokens_per_second` | Output throughput |
| `memory_before_mb` / `memory_after_mb` | Process RSS before and after generation |
| `peak_memory_mb` | Maximum observed RSS during generation |
| `input_tokens` | Estimated prompt token count |
| `output_tokens` | Generated token count |
| `response_text` | Full model output |

**Output quality scoring:** Each response was scored 1–5 using a rubric covering correctness, instruction adherence, response clarity, format reliability, and hallucination risk.

**Structured reliability:** 10 task-extraction prompts evaluated at `temperature=0.0` with a Pydantic schema enforcing `task`, `due_date`, `priority` (`low`/`medium`/`high`), and `category` (`academic`/`work`/`personal`/`other`). One retry was permitted on validation failure.

---

## Results Summary

| Metric | llama3.2:3b | mistral:7b | qwen2.5:7b |
|---|---:|---:|---:|
| Avg latency (s) | **2.03** | 3.96 | 5.24 |
| Avg tokens/sec | **100.54** | 51.82 | 47.96 |
| Avg TTFT (s) | 0.24 | **0.22** | 0.35 |
| Peak memory (MB) | 13,689 | 13,634 | **13,456** |
| JSON success rate | 100.0% | 100.0% | 100.0% |
| Avg quality score | 3.77 / 5 | **3.80 / 5** | 3.63 / 5 |

`llama3.2:3b` was the fastest model by a wide margin — 1.95× faster than `mistral:7b` and 2.58× faster than `qwen2.5:7b` — while achieving a quality score within 0.03 points of the best-performing model. `mistral:7b` produced the highest quality outputs, particularly on multi-step planning and reasoning tasks. `qwen2.5:7b` had the lowest quality scores and the highest latency, making it the weakest option across both dimensions on this hardware.

Full report: [`reports/model_comparison.md`](reports/model_comparison.md)

---

## Structured Output Reliability

The task extraction endpoint parses unstructured natural language into a validated JSON object using the schema below.

```json
{
  "task": "Submit AI assignment",
  "due_date": "tomorrow 8 PM",
  "priority": "high",
  "category": "academic"
}
```

**Results across all three models:**

| Model | JSON Success Rate | Retries Triggered |
|---|---:|---:|
| `llama3.2:3b` | 100.0% | 0 |
| `mistral:7b` | 100.0% | 0 |
| `qwen2.5:7b` | 100.0% | 0 |

All models produced schema-valid JSON on the first attempt across all 10 test prompts at `temperature=0.0`. The combination of Ollama's `format` parameter and Pydantic validation proved reliable at this scale.

---

## Temperature Study

The temperature study examined how sampling temperature affects output consistency and schema reliability in structured generation tasks. `llama3.2:3b` was run on 10 task-extraction prompts at each of two temperature settings, with 3 repetitions per prompt (60 total generations).

| Temperature | Generations | Schema Failure Rate | Unique Outputs | Answer Consistency |
|---:|---:|---:|---:|---:|
| 0.0 | 30 | 0.0% | 10 | 1.000 |
| 0.7 | 30 | 0.0% | 26 | 0.467 |

**Key observations:**

- `temperature=0.0` produced perfectly deterministic outputs — every repetition of a prompt returned an identical response.
- `temperature=0.7` produced no schema failures, but 26 unique outputs emerged from the 30 generations, with only 47% of prompts returning consistent answers across all three runs.
- The variation at `temperature=0.7` was semantically meaningful in several cases: category labels shifted (e.g. `"academic"` to `"work"`), task names changed in scope, and due date strings were occasionally embedded inside the task field.

**Recommendation:** Use `temperature=0.0` for structured extraction pipelines where reproducibility is required. Temperature above 0 is appropriate for conversational or creative tasks where variation is acceptable or desirable.

Full report: [`reports/temperature_variation_examples.md`](reports/temperature_variation_examples.md)

---

## Quantization Study

All locally installed models use the Q4_K_M quantization format. Because no alternative quantization variants (Q5_K_M, Q8_0, F16) were available for the same model families, this study analyses the practical sufficiency of Q4_K_M rather than making a direct quantization-level comparison.

| Model | Params | Quant | Size | Avg Latency | Avg tok/s | Quality | Quality/Latency |
|---|---|---|---:|---:|---:|---:|---:|
| `llama3.2:3b` | 3.2B | Q4_K_M | 2.0 GB | 2.03 s | 100.54 | 3.77 / 5 | 1.86 |
| `mistral:7b` | 7.2B | Q4_K_M | 4.4 GB | 3.96 s | 51.82 | 3.80 / 5 | 0.96 |
| `qwen2.5:7b` | 7.6B | Q4_K_M | 4.7 GB | 5.24 s | 47.96 | 3.63 / 5 | 0.69 |

Q4_K_M quantization was sufficient for all evaluated tasks. 100% structured output reliability was maintained across all models, and quality scores remained in the acceptable-to-good range (3.63–3.80/5). The primary effect of model size at this quantization level is on inference speed, not quality.

Full report: [`reports/quantization_tradeoff_analysis.md`](reports/quantization_tradeoff_analysis.md)

---

## Key Findings

| Finding | Detail |
|---|---|
| Best latency | `llama3.2:3b` at 2.03 s avg — 2.58× faster than `qwen2.5:7b` |
| Best quality | `mistral:7b` at 3.80/5 avg — strongest on planning and reasoning |
| Best efficiency | `llama3.2:3b` at 1.86 quality/latency — nearly 2× `mistral:7b` |
| Structured output | 100% schema compliance across all models and temperatures tested |
| Temperature effect | `temperature=0.0` is deterministic; `temperature=0.7` yields 53% inconsistency without schema failures |
| Q4_K_M sufficiency | Practical for local assistant workloads; no structured output degradation observed |
| Recommended default | `llama3.2:3b` — best speed-quality trade-off for interactive use on this hardware |

---

## API Reference

Start the server:

```bash
uvicorn app.main:app --reload
```

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Server health check |
| `GET` | `/models` | List locally installed Ollama models |
| `POST` | `/chat` | General-purpose chat completion |
| `POST` | `/summarize` | Summarize a block of text |
| `POST` | `/classify` | Classify text against caller-provided labels |
| `POST` | `/extract-task` | Extract a structured task object from natural language |
| `POST` | `/benchmark` | Run a benchmark against one or more models |
| `GET` | `/benchmark/results` | Retrieve saved benchmark results |

**Example requests:**

```bash
# Chat
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"model":"llama3.2:3b","prompt":"Explain local inference in two sentences.","temperature":0.2}'

# Structured task extraction
curl -X POST http://127.0.0.1:8000/extract-task \
  -H "Content-Type: application/json" \
  -d '{"model":"llama3.2:3b","text":"Remind me to submit my AI assignment tomorrow at 8 PM and mark it high priority."}'

# Text classification
curl -X POST http://127.0.0.1:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"model":"llama3.2:3b","text":"I was charged twice this month.","labels":["billing","technical","account","other"]}'

# Summarization
curl -X POST http://127.0.0.1:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"model":"llama3.2:3b","text":"Local inference runs AI models on your own hardware instead of a cloud service.","max_sentences":2}'
```

---

## How to Run

**Prerequisites:** [Ollama](https://ollama.com) must be installed and running locally.

```bash
# 1. Clone the repository and create a virtual environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Pull the models
ollama pull llama3.2:3b
ollama pull mistral:7b
ollama pull qwen2.5:7b

# 3. Start the API server
uvicorn app.main:app --reload

# 4. (Optional) Interactive CLI chat
python run_chat.py --model llama3.2:3b
```

---

## Running Studies

```bash
# Full model comparison (benchmark + quality scoring + schema reliability)
python run_model_comparison.py --models llama3.2:3b mistral:7b qwen2.5:7b

# Temperature reliability and consistency study
python run_temperature_study.py --model llama3.2:3b

# Quantization metadata analysis
python run_quantization_study.py --models llama3.2:3b mistral:7b qwen2.5:7b

# Raw benchmark (single or multiple models)
python run_benchmark.py --models llama3.2:3b --repeat 1
```

---

## Test Suite

```bash
pytest
```

23 tests covering schema validation, retry logic, task extraction, benchmark metrics, temperature and quantization studies, model comparison, and the full FastAPI endpoint surface.

---

## Reports

All study outputs are written to the `reports/` directory.

| File | Contents |
|---|---|
| [`reports/model_comparison.md`](reports/model_comparison.md) | Full model comparison report with per-category quality scores and observations |
| [`reports/quantization_tradeoff_analysis.md`](reports/quantization_tradeoff_analysis.md) | Quantization analysis with efficiency metrics and recommendations |
| [`reports/temperature_variation_examples.md`](reports/temperature_variation_examples.md) | Temperature study report with annotated variation examples |
| `reports/model_comparison_benchmark_results.csv` | Per-prompt latency, throughput, and memory measurements |
| `reports/model_comparison_schema_results.csv` | Per-prompt structured output pass/fail results |
| `reports/model_quality_scores.csv` | Per-prompt quality scores by model |
| `reports/model_comparison_summary.csv` | Aggregated model comparison summary |
| `reports/temperature_reliability_results.csv` | Per-generation temperature study results |
| `reports/temperature_reliability_summary.csv` | Aggregated temperature study summary |
| `reports/quantization_summary.csv` | Quantization metadata and performance summary |

---

## Future Work

- Add retrieval-augmented generation (RAG) with local embeddings
- Add document upload and offline document question-answering
- Add tool-calling experiments
- Add a Streamlit or React frontend
- Add within-model quantization comparisons (Q4_K_M vs Q5_K_M vs Q8_0) once alternative tags are available
- Add longer multi-run benchmarks with statistical significance testing
- Add model-specific tokenizer support for accurate token counting

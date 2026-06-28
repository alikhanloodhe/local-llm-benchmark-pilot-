# Local LLMs: Performance and Trade-off Analysis

## 1. Introduction

This report documents an empirical study of running large language models (LLMs) locally on Apple Silicon using [Ollama](https://ollama.com). It covers inference benchmarking, structured JSON output reliability, temperature sensitivity, model comparison, and quantization trade-offs, concluding with a working FastAPI assistant application.

## 2. Environment

### 2.1 Locally Installed Models

The models were installed and served locally through Ollama. The output of `ollama list` is shown below:

```text
NAME           ID              SIZE      MODIFIED
mistral:7b     6577803aa9a0    4.4 GB    27 hours ago
llama3.2:3b    a80c4f17acd5    2.0 GB    2 days ago
qwen2.5:7b     845dbda0ea48    4.7 GB    1 week ago
```

### 2.2 Runtime

| Component | Version |
|---|---|
| Python | 3.11.15 |
| Inference runtime | Ollama |

### 2.3 System Information

| Component | Specification |
|---|---|
| Model Name | MacBook Pro |
| Chip | Apple M4 Pro |
| CPU Cores | 14 total (10 performance, 4 efficiency) |
| GPU Cores | 20 |
| Graphics API | Metal 4 |
| Memory | 24 GB Unified Memory |
| Operating System | macOS 26.5.1 (Tahoe) |

## Phase 2: Inference Benchmarking

I benchmarked `llama3.2:3b` locally with a 30-prompt set covering:

- summarization
- reasoning
- classification
- JSON extraction
- coding
- rewriting
- instruction following
- multi-step planning

The benchmark uses Ollama streaming so it can measure time to first token.

Metrics recorded for each prompt:

- model name
- prompt ID
- prompt category
- temperature
- estimated input tokens
- prompt length in characters
- output tokens
- time to first token
- total latency
- tokens per second
- memory before generation
- memory after generation
- peak memory during generation
- response text

Benchmark output:

- CSV: `reports/benchmark_results.csv`
- Latency chart: `reports/charts/latency_by_model.png`
- Throughput chart: `reports/charts/tokens_per_second_by_model.png`
- Memory chart: `reports/charts/memory_usage_by_model.png`

Summary for the first full run:

| Model | Prompts | Avg total latency | Avg time to first token | Avg tokens/sec | Avg peak memory |
|---|---:|---:|---:|---:|---:|
| `llama3.2:3b` | 30 | 2.19 s | 0.20 s | 95.64 | 13,813.50 MB |

![Latency by model](reports/charts/latency_by_model.png)

![Tokens per second by model](reports/charts/tokens_per_second_by_model.png)

![Memory usage by model](reports/charts/memory_usage_by_model.png)

## Phase 3: Structured JSON Output

I added a production-style structured extraction endpoint:

`POST /extract-task`

The endpoint converts messy user text into a validated task object.

Example input:

```json
{
  "model": "llama3.2:3b",
  "text": "Remind me to submit my AI assignment tomorrow at 8 PM and mark it high priority."
}
```

Expected success response:

```json
{
  "success": true,
  "data": {
    "task": "Submit AI assignment",
    "due_date": "tomorrow 8 PM",
    "priority": "high",
    "category": "academic"
  },
  "error": null,
  "raw_output": null
}
```

Validation schema:

- `task`: non-empty string
- `due_date`: non-empty string
- `priority`: one of `low`, `medium`, `high`
- `category`: one of `academic`, `work`, `personal`, `other`

Pipeline:

1. Prompt the model with the task text and JSON schema.
2. Pass the same schema through Ollama's `format` field.
3. Parse the model output as JSON.
4. Validate it with Pydantic.
5. If validation fails, retry once with error feedback.
6. If the retry fails, return a graceful failure response.

Graceful failure response:

```json
{
  "success": false,
  "data": null,
  "error": "Model failed to return valid JSON after retry.",
  "raw_output": "..."
}
```

## Temperature Reliability Study

I tested model randomness using the structured task extraction pipeline from Phase 3.

Experiment setup:

- Model: `llama3.2:3b`
- Prompts: 10 messy task-extraction prompts
- Temperatures: `0.0` and `0.7`
- Runs per prompt per temperature: 3
- Total generations: 60
- Schema: Pydantic `TaskExtraction`
- Retry policy: retry once if JSON parsing or schema validation fails

Files generated:

- Detailed results: `reports/temperature_reliability_results.csv`
- Summary: `reports/temperature_reliability_summary.csv`
- Variation examples: `reports/temperature_variation_examples.md`

Results:

| Temperature | Generations | Final schema failure rate | First-attempt schema failure rate | Avg latency | Unique successful outputs | Avg unique outputs per prompt | Answer consistency |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 30 | 0.00 | 0.00 | 0.6235 s | 10 | 1.0 | 1.0000 |
| 0.7 | 30 | 0.00 | 0.00 | 0.5612 s | 23 | 2.3 | 0.5667 |

Finding:

Temperature `0.0` was fully deterministic in this run. Each of the 10 prompts produced one consistent validated JSON object across all three runs.

Temperature `0.7` still passed schema validation in this structured-output setup, but it produced much more variation. Across the same 10 prompts, it produced 23 unique successful JSON outputs, and every prompt had more than one unique output across the three runs.

Example variation at temperature `0.7`:

Prompt:

```text
Remind me to submit my AI assignment tomorrow at 8 PM and mark it high priority.
```

Output 1:

```json
{"category": "academic", "due_date": "tomorrow 8 PM", "priority": "high", "task": "Submit my AI assignment tomorrow at 8 PM"}
```

Output 2:

```json
{"category": "academic", "due_date": "tomorrow 8 PM", "priority": "high", "task": "Submit my AI assignment"}
```

Another example:

Prompt:

```text
I need to book a dentist appointment sometime next week, not urgent.
```

Output 1:

```json
{"category": "other", "due_date": "next week", "priority": "low", "task": "Book dentist appointment"}
```

Output 2:

```json
{"category": "other", "due_date": "next week", "priority": "medium", "task": "Book a dentist appointment"}
```

Output 3:

```json
{"category": "other", "due_date": "next week", "priority": "low", "task": "book a dentist appointment"}
```

Conclusion:

For structured extraction, temperature `0.0` is safer when repeatability matters. Temperature `0.7` can still follow the schema when Ollama's `format` field and Pydantic validation are used, but it is less consistent in field wording and sometimes semantic choices, such as priority.

## Phase 5: Model Comparison Study

I compared three locally installed Ollama models on the same MacBook Pro hardware:

- `llama3.2:3b`
- `mistral:7b`
- `qwen2.5:7b`

`qwen2.5:7b` was used as the third model because it was already installed locally. It gives a different model family comparison, although it is 7B rather than the suggested 3B-4B range.

Full report:

`reports/model_comparison.md`

Generated files:

- `reports/model_comparison_benchmark_results.csv`
- `reports/model_comparison_schema_results.csv`
- `reports/model_quality_scores.csv`
- `reports/model_comparison_summary.csv`
- `reports/model_comparison_charts/latency_by_model.png`
- `reports/model_comparison_charts/tokens_per_second_by_model.png`
- `reports/model_comparison_charts/memory_usage_by_model.png`

Standard evaluation table:

| Metric | `llama3.2:3b` | `mistral:7b` | `qwen2.5:7b` |
|---|---:|---:|---:|
| Avg latency | 2.06 s | 3.81 s | 4.83 s |
| Avg tokens/sec | 100.58 | 52.81 | 51.07 |
| Peak memory | 13,948 MB | 14,751 MB | 15,177 MB |
| JSON success rate | 100.0% | 100.0% | 100.0% |
| Retry success rate | N/A, no retries needed | N/A, no retries needed | N/A, no retries needed |
| Avg quality score | 3.77/5 | 3.80/5 | 3.60/5 |

Best use case:

- `llama3.2:3b`: fastest local assistant responses
- `mistral:7b`: quality-focused reasoning and writing
- `qwen2.5:7b`: balanced general local tasks, but slower and heavier in this run

Main finding:

`llama3.2:3b` was clearly the fastest model on this laptop and produced roughly double the throughput of the two 7B models. `mistral:7b` had the highest average output quality score, but only slightly above `llama3.2:3b`. All three models succeeded on structured JSON extraction after validation, and none needed a retry in this run.

## Quantization Trade-off Analysis

I checked the local Ollama metadata for the installed models:

| Model | Parameters | Quantization | Local size |
|---|---:|---|---:|
| `llama3.2:3b` | 3.2B | Q4_K_M | 2.0 GB |
| `mistral:7b` | 7.2B | Q4_K_M | 4.4 GB |
| `qwen2.5:7b` | 7.6B | Q4_K_M | 4.7 GB |

Important limitation:

All installed Ollama models are already `Q4_K_M`. I did not have separate non-quantized, Q5, or alternate Q4 tags installed for the same model families, so this phase compares the available Q4_K_M builds by model size and family. I did not claim a direct default-vs-Q5 comparison that was not actually run.

Generated files:

- `reports/quantization_tradeoff_analysis.md`
- `reports/quantization_summary.csv`

Measured trade-off table:

| Model | Avg latency | Avg first-token latency | Avg tokens/sec | Peak memory | JSON success | Avg quality |
|---|---:|---:|---:|---:|---:|---:|
| `llama3.2:3b` | 2.06 s | 0.20 s | 100.58 | 13,948 MB | 100.0% | 3.77/5 |
| `mistral:7b` | 3.81 s | 0.23 s | 52.81 | 14,751 MB | 100.0% | 3.80/5 |
| `qwen2.5:7b` | 4.83 s | 0.33 s | 51.07 | 15,177 MB | 100.0% | 3.60/5 |

Answers:

- Does a smaller quantized model respond faster? Yes. `llama3.2:3b` had the lowest average latency and highest throughput.
- Does quality drop noticeably? Only slightly in this run. `mistral:7b` scored highest at 3.80/5, while `llama3.2:3b` was close at 3.77/5.
- Does memory usage improve? Yes. `llama3.2:3b` had the lowest local model size and lowest observed peak memory.
- Is Q4 enough for practical use? Yes for this project. All measured Q4_K_M models reached 100% JSON success, and the quality scores stayed in the acceptable-to-good range.

Conclusion:

`mistral:7b` produced slightly better average quality, but used more memory and was much slower than `llama3.2:3b`. `llama3.2:3b` was faster and more suitable for a lightweight offline assistant. The available Q4_K_M quantized variants improved practicality for local use by keeping model sizes manageable, with only a small quality trade-off in this measured setup.

## Phase 7: Final Assistant Application

I turned the benchmark project into a usable FastAPI mini-product.

Final backend endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API health check |
| GET | `/models` | List locally available Ollama models |
| POST | `/chat` | General offline assistant chat |
| POST | `/summarize` | Summarize user-provided text |
| POST | `/classify` | Classify text into allowed labels using structured JSON |
| POST | `/extract-task` | Extract a validated task object from messy text |
| POST | `/benchmark` | Run benchmark prompts and log rows to CSV |
| GET | `/benchmark/results` | Export logged benchmark rows |

Final features:

- offline inference through Ollama
- model selection per request
- temperature control
- structured JSON mode through Ollama's `format` field
- Pydantic validation
- retry on invalid structured output
- benchmark logging to `reports/benchmark_results.csv`
- CSV export through `GET /benchmark/results`
- model comparison reports
- temperature reliability study
- quantization trade-off study

Example task extraction request:

```json
{
  "model": "llama3.2:3b",
  "text": "Remind me to submit my AI assignment tomorrow at 8 PM and mark it high priority."
}
```

Example successful response:

```json
{
  "success": true,
  "data": {
    "task": "Submit AI assignment",
    "due_date": "tomorrow 8 PM",
    "priority": "high",
    "category": "academic"
  },
  "error": null,
  "raw_output": null
}
```

Final README:

The README has been rewritten as an engineering report with:

1. problem statement
2. system architecture
3. models tested
4. hardware
5. benchmark methodology
6. results
7. structured output reliability
8. temperature study
9. quantization study
10. key findings
11. how to run
12. future work

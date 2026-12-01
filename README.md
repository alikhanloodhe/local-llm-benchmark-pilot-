# Local LLM Benchmark Lab

An offline assistant (FastAPI + Ollama) and a reproducible benchmark that compares
local models on **speed, memory, verifiable answer quality, and structured-output
reliability**, with confidence intervals on every headline number.

> **Status:** methodology v2. The v1 results were withdrawn because several metrics
> did not measure what they claimed. See
> [`reports/archive_v1_invalid/README.md`](reports/archive_v1_invalid/README.md).
> Re-run the pipeline (below) to produce results; every number then lives in
> `reports/runs/<timestamp>/`.

Full study design, metric definitions and anticipated questions: **[Report.md](Report.md)**.

---

## What is measured

| Question                             | Metric                                                         | Source                                                                |
| ------------------------------------ | -------------------------------------------------------------- | --------------------------------------------------------------------- |
| How fast does it generate?           | Decode tokens/sec                                              | Ollama `eval_count / eval_duration`                                 |
| How fast does it start answering?    | Time to first token (median)                                   | Client wall clock, after warm-up                                      |
| How long does a user wait?           | End-to-end latency, reported with output length                | Client wall clock                                                     |
| How much memory does the model hold? | Model resident memory                                          | Ollama `GET /api/ps` (weights + KV cache at fixed `num_ctx`)      |
| Are the answers right?               | Correctness-check pass rate                                    | Gold answers, arithmetic, labels, JSON field values, unit-tested code |
| Does it follow instructions?         | Constraint-check pass rate                                     | Word/sentence/bullet counts, label-only, JSON-only                    |
| Does it extract tasks correctly?     | Field accuracy vs gold labels; invented due dates              | 10 gold-labelled inputs                                               |
| Can it produce valid JSON unaided?   | First-attempt validity in `prompt_only` mode; retry recovery | No `format` constraint                                              |
| Does temperature hurt?               | Accuracy, validity and run-to-run consistency at T=0 vs 0.7    | 5 seeded runs per input                                               |
| Does quantization hurt?              | All of the above, across Q4_K_M / Q8_0 / F16 of one model      | Same pipeline                                                         |

Every estimate carries a **95% bootstrap CI over prompts**. Model-vs-model differences
are tested **pairwise on the same prompts**, and the generated reports only call a
difference real when its CI excludes zero.

## Run design

- **Randomized block design:** for each of 3 repetitions the model order is shuffled. Each
  model runs as an isolated block: all other models are unloaded, there is an untimed
  warm-up, then the 30 prompts run in shuffled order.
- **Fixed generation settings** for every model: `num_ctx=4096`, `num_predict=1024`
  (capped responses are flagged), and seed `1234 + repetition`.
- **Load time is reported separately** and never counted in TTFT. Any measured request
  that still triggers a load is flagged `cold_load`.
- **Environment snapshot:** every run writes `environment.json` with hardware, Ollama
  version, model digests and settings.

---

## How to run

**Prerequisites:** [Ollama](https://ollama.com) installed and running (`ollama serve` or the app), Python 3.11+.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Models for the comparison
ollama pull llama3.2:3b
ollama pull mistral:7b
ollama pull qwen2.5:7b

# Variants for the quantization study (same base model; ~12 GB total)
ollama pull llama3.2:3b-instruct-q4_K_M
ollama pull llama3.2:3b-instruct-q8_0
ollama pull llama3.2:3b-instruct-fp16

pytest                 # 49 offline tests; no models needed
python run_all.py      # full study, roughly 1–1.5 h on an M4 Pro
```

Before a measured run, plug into power, close heavy apps, and don't use the machine
while it runs (timings are sensitive to background load).

Useful options:

```bash
python run_all.py --skip-quantization            # comparison + temperature only (~35 min)
python run_all.py --repeats 5                    # tighter CIs
python run_all.py --models llama3.2:3b qwen2.5:7b
python run_all.py --no-code-exec                 # don't execute model-written code
python run_all.py --rescore reports/runs/<ts>    # recompute every metric/report from saved CSVs
```

The individual studies can also be run alone: `run_model_comparison.py`,
`run_temperature_study.py`, `run_quantization_study.py` (same options).
If a tag in `--quant-variants` isn't available, check the model's tag list on
ollama.com and pass the right tags. The study verifies from metadata that the variants
share a base model, and relabels itself a size comparison if they don't.

### Outputs

```
reports/runs/<timestamp>/
  environment.json              hardware, Ollama version, model digests, settings
  RESULTS.md                    index + limitations
  comparison/report.md          main results (tables with CIs, paired tests, charts, failures)
  comparison/*.csv              benchmark_results, quality_scores, extraction_results, summary, pairwise, blocks
  temperature/report.md         temperature study
  quantization/report.md        quantization study
```

The reports are generated entirely from the CSVs. Don't edit them by hand; use `--rescore` to regenerate.

---

## Code map

| File                       | Role                                                                                             |
| -------------------------- | ------------------------------------------------------------------------------------------------ |
| `app/prompts.py`         | 30 benchmark prompts, each with its evaluation checks                                            |
| `app/checks.py`          | Check library: final-answer matching, labels, JSON fields, counts, sandboxed code execution      |
| `app/evaluator.py`       | Runs checks → correctness / constraint / coverage pass rates                                    |
| `app/extraction_eval.py` | Gold-labelled extraction set, constrained vs prompt-only modes, accuracy, grounding, consistency |
| `app/benchmark.py`       | Randomized-block benchmark, warm-up, memory probes, charts                                       |
| `app/stats.py`           | Bootstrap CIs and paired differences (prompt = unit of analysis)                                 |
| `app/pipeline.py`        | One code path: benchmark → scoring → extraction → summary                                     |
| `app/studies.py`         | Comparison, temperature and quantization studies (run + report halves)                           |
| `app/reporting.py`       | Markdown generation; differences only claimed when the CI excludes 0                             |
| `app/runtime.py`         | Generation config, environment capture, preflight checks                                         |
| `app/main.py`            | FastAPI assistant (chat, summarize, classify, extract-task, benchmark)                           |

## Assistant API

```bash
uvicorn app.main:app --reload
```

| Method   | Endpoint               | Description                                                               |
| -------- | ---------------------- | ------------------------------------------------------------------------- |
| `GET`  | `/health`            | Health check                                                              |
| `GET`  | `/models`            | Installed Ollama models                                                   |
| `POST` | `/chat`              | Chat completion                                                           |
| `POST` | `/summarize`         | Summarize text                                                            |
| `POST` | `/classify`          | Classify into caller-provided labels (validated JSON)                     |
| `POST` | `/extract-task`      | Structured task extraction with Pydantic validation and one retry         |
| `POST` | `/benchmark`         | Run benchmark prompts; rows appended to `reports/benchmark_results.csv` |
| `GET`  | `/benchmark/results` | Read logged benchmark rows                                                |

```bash
curl -X POST http://127.0.0.1:8000/extract-task -H "Content-Type: application/json" \
  -d '{"model":"llama3.2:3b","text":"Remind me to submit my AI assignment tomorrow at 8 PM, high priority."}'
```

## Limitations

30 prompts and 10 extraction inputs make for a small benchmark, so expect wide CIs.
Checks verify specific answers and instructions; they don't grade fluency or
helpfulness. Results hold for one machine and one Ollama version. See
[Report.md](Report.md#threats-to-validity) for the full list.

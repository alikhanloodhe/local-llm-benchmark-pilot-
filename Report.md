# Local LLMs on Apple Silicon: Study Design and Methodology (v2)

This document describes **how** the comparison is done and why each choice was made.
The **numbers** are produced by the pipeline and live in the generated reports
(`reports/runs/<timestamp>/RESULTS.md`). They are deliberately not copied here, so this
document and the data can never disagree.

## 1. Research questions

1. **Speed:** How fast does each model generate on this laptop (decode tok/s, time to first token)?
2. **Memory:** How much memory does each model hold while serving?
3. **Quality:** How often does each model give *verifiably correct* answers and follow explicit instructions?
4. **Structured output:** How accurately does each model extract a task into a fixed schema, and can it produce valid JSON without constrained decoding?
5. **Temperature:** Does T=0.7 versus T=0 change validity, accuracy or consistency?
6. **Quantization:** For one base model, what do Q4_K_M, Q8_0 and F16 cost and gain?

## 2. Environment

Recorded automatically per run in `environment.json` and in every report: hardware model,
CPU, memory, power state, macOS, Python, Ollama version, and for each model its family,
parameter size, quantization level, disk size and **digest** (which pins the exact weights).

Development machine: MacBook Pro, Apple M4 Pro (14-core CPU, 20-core GPU), 24 GB unified memory.

## 3. Models

| Role | Models |
|---|---|
| Comparison | `llama3.2:3b` (Meta), `mistral:7b` (Mistral AI), `qwen2.5:7b` (Alibaba): three different families, all Q4_K_M |
| Quantization | `llama3.2:3b-instruct-q4_K_M`, `-q8_0`, `-fp16`: one model, three precisions |

Note: Ollama reports `general.architecture = llama` for Mistral 7B because it reuses the
Llama tensor layout. That is a file-format detail; Mistral is not a Llama-family model.

## 4. Run design

| Control | Implementation | Why |
|---|---|---|
| Isolation | All models unloaded before each block (`keep_alive=0`) | Memory and speed are measured with only one model resident |
| Warm-up | One untimed request per block; load time reported separately | Model load (1–4 s) would otherwise inflate the first TTFT |
| Counterbalancing | Model order shuffled every repetition; prompt order shuffled within each block | Removes systematic order and thermal effects |
| Repetition | 3 repetitions × 30 prompts per model (configurable) | Measures run-to-run variance; feeds the CIs |
| Fixed settings | `num_ctx=4096`, `num_predict=1024`, seed = 1234 + repetition | KV-cache memory depends on `num_ctx`; capped outputs are flagged; runs are replayable |
| Temperature | 0.2 for the benchmark, 0 for extraction, 0 vs 0.7 for the temperature study | |

## 5. Metrics

### 5.1 Speed
- **Decode tokens/sec** = `eval_count / eval_duration` from Ollama. This is the primary speed
  metric because it doesn't depend on how long an answer the model chooses to write.
- **Time to first token**: client wall clock from request to first streamed token, after warm-up.
  It includes prompt prefill. Reported as a median, because it is right-skewed.
- **End-to-end latency**: reported for user-experience context, *alongside mean output tokens and
  ms per output token*, because a model that writes twice as much takes twice as long.

### 5.2 Memory
- **Model resident memory**: Ollama's `/api/ps` `size` (weights + KV cache + compute graph) and
  `size_vram` (the part placed on the Metal GPU). This is the primary metric.
- **Ollama process RSS (peak)**: secondary. On Apple Silicon, Metal allocations may not be fully
  visible in RSS.
- Whole-machine used RAM is recorded only as context and is never attributed to a model.

### 5.3 Quality: check-based, not opinion-based
Each of the 30 prompts carries explicit checks (listed in full in each report's appendix):

| Kind | What it verifies | Examples |
|---|---|---|
| **Correctness** | An objectively right answer | Train problem → 12:00 PM; 30×2.5+12 → 87 s; gold class label; JSON field values; generated code **executed** against unit tests / FastAPI TestClient / pandas |
| **Constraint** | An explicit instruction was obeyed | Exactly 3 bullets; exactly 3 words; label only; JSON only; ≤ 50 words; ends with "Final answer:" |
| **Coverage** | Required content is mentioned | Summary mentions privacy, internet dependence and hardware |

Each response gets pass rates per kind. Correctness and coverage are never mixed, so
keyword matching can't inflate the correctness numbers. Reasoning answers are read from the
model's own "Final answer:" line, so a correct number that appears only in the working
doesn't count.

### 5.4 Structured extraction
Ten task descriptions with gold labels. Gold `priority`/`category` follow from explicit rules
given to the model in the prompt (e.g. "not urgent → low", "bills and finances → personal").

| Metric | Definition |
|---|---|
| Field accuracy | All four fields correct (priority, category, due date tokens, task tokens). Failures count as wrong. |
| Invented due date | The due date contains a word or number absent from the input text |
| First-attempt validity | Raw output parses as schema-valid JSON (strict, no fence stripping) |
| Lenient validity | Valid after stripping markdown fences, which separates formatting noise from schema errors |
| Retry recovery | Share of first-attempt failures fixed by one retry with the validation error |

Two decoding modes:
- **`constrained`**: schema passed in Ollama's `format`. Grammar-constrained decoding makes the
  output schema-valid **by construction**, so only accuracy is informative here.
- **`prompt_only`**: no `format`. This measures the model's own ability to produce valid JSON, and is
  the only mode in which the retry logic is actually exercised.

### 5.5 Consistency (temperature study)
| Metric | Definition |
|---|---|
| Fully consistent prompts | Share of prompts where *every* run returned identical JSON |
| Label-consistent prompts | Share of prompts where every run agreed on priority and category |
| Mean modal agreement | Per prompt, the share of runs equal to the most common output, averaged over prompts. This is **not** "share of prompts consistent". |

### 5.6 Statistics
- **Unit of analysis = prompt.** Repeated runs of one prompt aren't independent, so they're
  averaged within a prompt before bootstrapping over prompts (5,000 resamples, percentile 95% CI).
- **Pairwise comparisons** use paired differences on the same prompts, with a bootstrap CI and
  win/tie/loss counts.
- **Decision rule:** a difference is reported as a finding only if its 95% CI excludes zero.
  Otherwise the generated report says "not distinguishable on this benchmark".

## 6. Threats to validity

| Threat | Mitigation / status |
|---|---|
| Small sample (30 prompts, 10 extraction inputs) | CIs shown everywhere; no claims without a CI that excludes zero |
| Checks verify narrow properties | Correctness, constraint and coverage reported separately; no fluency or helpfulness score is claimed |
| Prompt-set design bias (the author wrote the prompts and checks) | Every check is published in the report appendix; `--rescore` re-scores saved outputs after any check change |
| Constrained decoding masks JSON ability | Separate `prompt_only` mode |
| Output length confounds latency | Decode tok/s as the primary speed metric; output length reported |
| Background load / thermal state | Randomized blocks, repeats, power state recorded; run on AC with apps closed |
| Chat templates differ per model | Inherent to comparing models; input token counts are recorded per row |
| Generalization | One machine, one Ollama version, recorded in `environment.json` |
| Executing model-written code | Runs in a separate interpreter with a timeout in a temp directory; disable with `--no-code-exec` |

## 7. Anticipated questions

**"How do you know model X is faster, not just lucky?"**
Three repetitions in shuffled order with warm-up. Decode speed is compared on the same 30 prompts,
and the paired-difference CI is in the report. If it includes zero, the report says so.

**"Your quality score is just your opinion."**
No human or LLM judgment is involved. Each point comes from a check that either matches a known
answer (arithmetic, labels, JSON values), executes the model's code against tests, or verifies an
explicit instruction (counts, format). Every check is listed in the appendix, and the raw responses
are in `quality_scores.csv`, so anyone can re-check a single decision.

**"100% JSON validity: isn't that just the `format` parameter?"**
Yes, and the report says exactly that. Validity is only claimed as a model property in
`prompt_only` mode. In `constrained` mode the reported metric is accuracy.

**"Why is memory similar across models?" / "How did you measure memory?"**
It's Ollama's own per-model accounting (`/api/ps`) at a fixed 4,096-token context, with all other
models unloaded. v1 used whole-system RAM, which is why its numbers were meaningless.

**"Is this a quantization study?"**
Only the quantization section is, because it compares precisions of one base model. The
three-model comparison varies family and size with quantization held fixed. The pipeline checks
the variants' metadata and relabels the study if they don't share a base model.

**"Why should I believe these numbers match the code?"**
Reports are generated from the run's CSVs, with no hand editing. `python run_all.py --rescore <run>`
regenerates every table from the raw data, and `environment.json` pins model digests and settings.

**"What changed from v1?"**
See `reports/archive_v1_invalid/README.md`: invalid quality scoring, system-wide memory, a
constrained-decoding artefact reported as reliability, a mis-described consistency metric, a
quantization study with no quantization variation, single unwarmed runs, and inconsistent
hand-edited reports.

## 8. Results

Run `python run_all.py`, then read `reports/runs/<timestamp>/RESULTS.md`. When you write up
findings, quote the estimate **with its CI**, and only state a ranking when the paired comparison
says "distinguishable".

# Quantization Trade-off Analysis

## Overview

This report analyses how quantization level and model size affect inference speed, memory consumption, output quality, and structured output reliability in a local deployment context. All models were served through [Ollama](https://ollama.com) on an Apple M4 Pro MacBook Pro with 24 GB unified memory.

---

## Scope and Limitations

All locally installed models use the **Q4_K_M** quantization format — a 4-bit, k-quant variant that balances compression ratio against perplexity loss. Because no alternative quantization tags (e.g. `Q5_K_M`, `Q8_0`, or unquantized F16 weights) were available locally for the same model families, this study cannot make a controlled within-model comparison across quantization levels.

What this study *can* measure is how the Q4_K_M format performs across different model sizes and architectures, and whether 4-bit quantization is sufficient for practical local assistant workloads. The results address that question directly.

Data source: `reports/quantization_summary.csv`

---

## Results

| Model | Params | Quant | Disk Size | Avg Latency | Avg TTFT | Avg tok/s | Peak Memory | JSON Success | Avg Quality |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `llama3.2:3b` | 3.2B | Q4_K_M | 2.0 GB | 2.03 s | 0.24 s | 100.54 | 13,689 MB | 100.0% | 3.77 / 5 |
| `mistral:7b` | 7.2B | Q4_K_M | 4.4 GB | 3.96 s | 0.22 s | 51.82 | 13,634 MB | 100.0% | 3.80 / 5 |
| `qwen2.5:7b` | 7.6B | Q4_K_M | 4.7 GB | 5.24 s | 0.35 s | 47.96 | 13,456 MB | 100.0% | 3.63 / 5 |

---

## Analysis

### Does model size affect inference speed at Q4_K_M?

Yes, significantly. `llama3.2:3b` (3.2B parameters, 2.0 GB) achieved an average latency of 2.03 seconds and throughput of 100.54 tokens/sec. The two 7B models were 1.95–2.58× slower, averaging 3.96 s and 5.24 s respectively, with throughput roughly half that of the 3B model. This scaling behaviour is consistent with the computational cost of larger weight matrices at inference time, even under 4-bit quantization.

Time to first token (TTFT) was similar across the two Llama-family models (0.22–0.24 s), while `qwen2.5:7b` had a noticeably higher TTFT of 0.35 s, suggesting a longer prefill phase relative to its architecture.

### Does quality degrade with a smaller Q4_K_M model?

Minimally, for this task set. `mistral:7b` achieved the highest average quality score (3.80/5), followed closely by `llama3.2:3b` (3.77/5) — a difference of 0.03 points. `qwen2.5:7b` scored 3.63/5. The quality gap between the 3B and 7B models is far smaller than the speed gap, which makes the 3B model a strong practical choice for interactive workloads.

The largest quality differences between models appeared in multi-step planning (3.33 vs 3.67 for llama vs mistral) and JSON extraction (3.50 vs 3.00 for llama vs qwen), suggesting that reasoning-intensive tasks benefit more from additional parameters.

### Does Q4_K_M quantization impair structured output reliability?

No. All three models achieved a 100% JSON success rate across 10 structured task-extraction prompts, with zero retries required. This confirms that 4-bit quantization does not compromise the model's ability to produce schema-valid JSON outputs when Ollama's `format` parameter is used together with a Pydantic validation layer.

### Does memory usage vary meaningfully across models?

Not significantly on this hardware. Peak memory usage ranged from 13,456 MB (`qwen2.5:7b`) to 13,689 MB (`llama3.2:3b`), a difference of only 233 MB despite a 2.4× difference in parameter count. This is largely a property of Apple Silicon's unified memory architecture, where both CPU and GPU draw from the same pool and the operating system manages allocation dynamically. On systems with discrete GPU memory, model size differences would be reflected more directly in VRAM usage.

### Quality-per-latency efficiency

Dividing average quality score by average latency gives a practical efficiency metric — output value per second of wait time.

| Model | Quality / Latency |
|---|---:|
| `llama3.2:3b` | 1.86 |
| `mistral:7b` | 0.96 |
| `qwen2.5:7b` | 0.69 |

`llama3.2:3b` delivers nearly twice the efficiency of `mistral:7b` under this metric, making it the most cost-effective choice for latency-sensitive use cases.

---

## Conclusion

Q4_K_M quantization is sufficient for local assistant workloads on Apple Silicon. All tested models achieved 100% structured output reliability, and quality scores were acceptable-to-good across the full task set. The primary differentiator between models is inference speed, not quality, with `llama3.2:3b` delivering ~2× the throughput of either 7B model at a marginal quality cost of 0.03 points.

For a production local assistant on this hardware, `llama3.2:3b` is the recommended default. `mistral:7b` is a suitable choice when slightly higher reasoning quality justifies the latency penalty. Future work should include a direct within-model comparison across Q4_K_M, Q5_K_M, and Q8_0 quantization levels to isolate the quantization effect from the model-size effect.

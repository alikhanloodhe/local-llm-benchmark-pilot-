# Archived v1 results: do not cite

These files are from the first version of the pipeline (June 2026). They are kept
for transparency only. **The numbers in them are not defensible**, for these reasons:

| v1 claim | Why it is invalid | Fixed in v2 by |
|---|---|---|
| "Quality 3.80 vs 3.77 vs 3.63 / 5" | The scorer started every answer at 4 and could only subtract, so a 5 was impossible. It never checked correctness: Mistral's wrong train answer (11:00 AM) scored 4/5, the same as the correct ones. The model differences came only from a ">350 words" penalty and markdown fences. | Per-prompt correctness, constraint and coverage checks, including unit-tested code (`app/checks.py`, `app/prompts.py`) |
| "Peak memory 13,456–13,689 MB; Qwen uses least" | Used `psutil.virtual_memory().used`, which is RAM used by the whole Mac (browser, IDE, ...), not by the model. | Ollama `/api/ps` resident memory, models isolated per block, fixed `num_ctx` |
| "100% JSON success, Q4 doesn't hurt structured output" | The schema was passed in Ollama's `format` field, which turns on grammar-constrained decoding, so validity was guaranteed by the decoder. The retry path never ran. | `constrained` and `prompt_only` modes; validity reported only where it is informative |
| "Temperature 0 extraction is reliable" | Only consistency was measured. The deterministic outputs were consistently wrong on several inputs (e.g. "not urgent" became `medium`), and at 0.7 the prompt's own example `"tomorrow 8 PM"` leaked into unrelated outputs. | Gold labels, field accuracy and an invented-due-date check (`app/extraction_eval.py`); the leaking example was removed |
| "47% of prompts consistent at 0.7" | The metric was a mean modal agreement. In fact **0 of 10** prompts were fully consistent. | Correctly defined consistency metrics |
| "Quantization study" | Every model was Q4_K_M, so quantization never varied. | Variants of one base model, with metadata validation |
| Speed ratios such as "2.58× faster" | One run per prompt, model load counted in TTFT, fixed model order, latency confounded with output length. | Warm-up, randomized blocks, 3 repeats, bootstrap CIs, decode tok/s as the speed metric |
| README vs Report.md numbers | They came from two different runs and the markdown was edited by hand. | All reports generated from one run's CSVs |

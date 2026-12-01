"""Run only the quantization study (wrapper around run_all.py).

    ollama pull llama3.2:3b-instruct-q4_K_M
    ollama pull llama3.2:3b-instruct-q8_0
    ollama pull llama3.2:3b-instruct-fp16
    python run_quantization_study.py --quant-variants llama3.2:3b-instruct-q4_K_M llama3.2:3b-instruct-q8_0 llama3.2:3b-instruct-fp16

The variants must be the same base model; the study checks this from Ollama
metadata and relabels itself a size comparison if they are not.
Accepts every run_all.py option; see `python run_all.py --help`.
"""

import sys

import run_all

if __name__ == "__main__":
    sys.argv += ["--skip-comparison", "--skip-temperature"]
    run_all.main()

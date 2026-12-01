"""Run only the model comparison study (wrapper around run_all.py).

    python run_model_comparison.py --models llama3.2:3b mistral:7b qwen2.5:7b --repeats 3

Accepts every run_all.py option; see `python run_all.py --help`.
"""

import sys

import run_all

if __name__ == "__main__":
    sys.argv += ["--skip-temperature", "--skip-quantization"]
    run_all.main()

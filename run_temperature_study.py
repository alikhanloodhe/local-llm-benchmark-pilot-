"""Run only the temperature study (wrapper around run_all.py).

    python run_temperature_study.py --models llama3.2:3b mistral:7b qwen2.5:7b --temperature-runs 5

Accepts every run_all.py option; see `python run_all.py --help`.
"""

import sys

import run_all

if __name__ == "__main__":
    sys.argv += ["--skip-comparison", "--skip-quantization"]
    run_all.main()

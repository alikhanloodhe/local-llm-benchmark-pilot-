"""Run configuration, environment capture, and preflight checks.

Every study writes into one run directory together with `environment.json`, so
each number in a report can be traced to the exact models (by digest), Ollama
version, hardware, and generation settings that produced it.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import psutil

from app.ollama_client import OllamaClient, OllamaError


DEFAULT_MODELS = ["llama3.2:3b", "mistral:7b", "qwen2.5:7b"]
REPORTS_ROOT = Path("reports")
RUNS_ROOT = REPORTS_ROOT / "runs"


@dataclass(frozen=True)
class GenerationConfig:
    """Generation settings held fixed across every model in a study.

    - `num_ctx` is pinned because the KV cache (and therefore memory) scales
      with context length, and Ollama's default differs between versions and
      models.
    - `num_predict` caps runaway generations; capped rows are flagged
      `truncated=True` instead of silently inflating latency.
    - `seed` makes sampling reproducible. Repetition r uses `seed + r - 1`, so
      repeats differ from each other but the whole run can be replayed.
    - `keep_alive` keeps the model resident for the duration of a block.
    """

    num_ctx: int = 4096
    num_predict: int = 1024
    seed: int = 1234
    keep_alive: str = "15m"

    def options(self, *, run: int = 1) -> dict[str, Any]:
        return {
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "seed": self.seed_for_run(run),
        }

    def seed_for_run(self, run: int) -> int:
        return self.seed + run - 1


def add_generation_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("generation settings (held fixed across models)")
    group.add_argument("--num-ctx", type=int, default=GenerationConfig.num_ctx)
    group.add_argument("--num-predict", type=int, default=GenerationConfig.num_predict)
    group.add_argument("--seed", type=int, default=GenerationConfig.seed)
    group.add_argument("--keep-alive", default=GenerationConfig.keep_alive)


def config_from_args(args: argparse.Namespace) -> GenerationConfig:
    return GenerationConfig(
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
        seed=args.seed,
        keep_alive=args.keep_alive,
    )


def new_run_dir(root: Path = RUNS_ROOT, label: str | None = None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}-{label}" if label else stamp
    path = root / name
    path.mkdir(parents=True, exist_ok=False)
    (REPORTS_ROOT / "LATEST_RUN.txt").write_text(f"{path}\n", encoding="utf-8")
    return path


def preflight(client: OllamaClient, models: list[str]) -> None:
    """Fail early, with actionable messages, if Ollama or a model is missing."""

    try:
        installed = {model.name for model in client.list_models()}
    except OllamaError as exc:
        raise SystemExit(
            f"Cannot reach Ollama ({exc}).\nStart it with `ollama serve` (or open the Ollama app) and retry."
        ) from exc

    missing = [model for model in models if model not in installed and f"{model}:latest" not in installed]
    if missing:
        pulls = "\n".join(f"  ollama pull {model}" for model in missing)
        raise SystemExit(f"These models are not installed locally:\n{pulls}")


def _sysctl(key: str) -> str | None:
    if sys.platform != "darwin":
        return None
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def describe_model(client: OllamaClient, model: str) -> dict[str, Any]:
    """Model identity from the Ollama API (not from parsing CLI text)."""

    info: dict[str, Any] = {"model_name": model}
    try:
        shown = client.show(model)
    except OllamaError as exc:
        info["error"] = str(exc)
        return info

    details = shown.get("details", {}) or {}
    model_info = shown.get("model_info", {}) or {}
    info.update(
        {
            "family": details.get("family"),
            "families": details.get("families"),
            "parameter_size": details.get("parameter_size"),
            "quantization_level": details.get("quantization_level"),
            "format": details.get("format"),
            # GGUF architecture string. Mistral 7B reports "llama" here because
            # it reuses the Llama graph layout - it is NOT a Llama-family model.
            "gguf_architecture": model_info.get("general.architecture"),
            "parameter_count": model_info.get("general.parameter_count"),
        }
    )

    try:
        for tag in client.list_models():
            if tag.name == model or tag.name == f"{model}:latest":
                info["digest"] = tag.digest
                info["size_bytes"] = tag.size
                info["size_gb"] = round(tag.size / 1e9, 2) if tag.size else None
    except OllamaError:
        pass
    return info


def capture_environment(
    client: OllamaClient,
    models: list[str],
    config: GenerationConfig,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        ollama_version = client.version()
    except OllamaError:
        ollama_version = "unknown"

    return {
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "hardware_model": _sysctl("hw.model"),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "total_memory_gib": round(psutil.virtual_memory().total / 2**30, 1),
        "on_ac_power": _on_ac_power(),
        "ollama_version": ollama_version,
        "generation_config": asdict(config),
        "models": [describe_model(client, model) for model in models],
        **(extra or {}),
    }


def _on_ac_power() -> bool | None:
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    return None if battery is None else bool(battery.power_plugged)


def write_environment(path: Path, environment: dict[str, Any]) -> None:
    path.write_text(json.dumps(environment, indent=2, default=str), encoding="utf-8")

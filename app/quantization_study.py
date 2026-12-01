"""Quantization study: same base model, different quantization levels.

v1 compared three *different* models that were all Q4_K_M, so quantization
never varied - it was a model-size comparison confounded by architecture and
training data. This version runs the full pipeline (benchmark, check-based
quality, structured extraction) on quantization variants of ONE base model,
e.g.:

    llama3.2:3b-instruct-q4_K_M  llama3.2:3b-instruct-q8_0  llama3.2:3b-instruct-fp16

`validate_variants` verifies from Ollama metadata that the variants share the
same family and parameter size and differ in quantization level. If they do
not, the study is labelled a size/family comparison instead, and the report
says so.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from app.ollama_client import OllamaClient
from app.runtime import describe_model


DEFAULT_VARIANTS = [
    "llama3.2:3b-instruct-q4_K_M",
    "llama3.2:3b-instruct-q8_0",
    "llama3.2:3b-instruct-fp16",
]

# Approximate bits per weight, used only to order variants in reports.
_BITS = {"Q2": 2, "Q3": 3, "Q4": 4, "Q5": 5, "Q6": 6, "Q8": 8, "F16": 16, "BF16": 16, "F32": 32}


@dataclass(frozen=True)
class QuantizationMetadata:
    model_name: str
    family: str | None
    gguf_architecture: str | None
    parameter_size: str | None
    quantization: str | None
    size_gb: float | None = None
    digest: str | None = None

    @property
    def approx_bits(self) -> float | None:
        if not self.quantization:
            return None
        key = self.quantization.upper().split("_")[0]
        return _BITS.get(key)


def metadata_from_description(info: dict) -> QuantizationMetadata:
    return QuantizationMetadata(
        model_name=info["model_name"],
        family=info.get("family"),
        gguf_architecture=info.get("gguf_architecture"),
        parameter_size=info.get("parameter_size"),
        quantization=info.get("quantization_level"),
        size_gb=info.get("size_gb"),
        digest=info.get("digest"),
    )


def load_model_metadata(client: OllamaClient, models: Sequence[str]) -> list[QuantizationMetadata]:
    return [metadata_from_description(describe_model(client, model)) for model in models]


def validate_variants(metadata: Sequence[QuantizationMetadata]) -> tuple[bool, str]:
    """(is_quantization_study, explanation)."""

    families = {m.family for m in metadata}
    sizes = {m.parameter_size for m in metadata}
    quants = [m.quantization for m in metadata]
    digests = [m.digest for m in metadata if m.digest]
    if len(digests) != len(set(digests)):
        return False, "Two of the given tags point to the same model digest (identical weights)."
    if len(families) != 1 or len(sizes) != 1:
        return False, (
            f"Variants differ in family {sorted(map(str, families))} or parameter size "
            f"{sorted(map(str, sizes))}; this is a model size/family comparison, not a quantization study."
        )
    if len(set(quants)) != len(quants):
        return False, f"Quantization levels are not all different: {quants}."
    return True, (
        f"All variants are {next(iter(families))} {next(iter(sizes))}; only quantization differs ({', '.join(map(str, quants))})."
    )


def build_quantization_summary(
    *,
    metadata: Sequence[QuantizationMetadata],
    comparison_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Join metadata onto the comparison summary and order by bits per weight."""

    meta = pd.DataFrame([{**asdict(m), "approx_bits": m.approx_bits} for m in metadata])
    summary = meta.merge(comparison_summary, on="model_name", how="left")
    return summary.sort_values("approx_bits", na_position="last").reset_index(drop=True)


def write_summary_csv(summary: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)

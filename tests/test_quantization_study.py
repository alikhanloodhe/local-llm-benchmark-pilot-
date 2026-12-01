"""Fix 6: the quantization study must actually vary only quantization."""

from __future__ import annotations

from app.quantization_study import QuantizationMetadata, validate_variants


def _meta(name, family="llama", size="3.2B", quant="Q4_K_M", digest=None):
    return QuantizationMetadata(name, family, "llama", size, quant, 2.0, digest or f"d-{name}")


def test_same_model_different_quantization_is_valid() -> None:
    ok, why = validate_variants([_meta("a", quant="Q4_K_M"), _meta("b", quant="Q8_0"), _meta("c", quant="F16")])
    assert ok is True and "only quantization differs" in why


def test_v1_setup_is_rejected_as_size_comparison() -> None:
    v1 = [_meta("llama3.2:3b", "llama", "3.2B"), _meta("mistral:7b", "llama", "7.2B"), _meta("qwen2.5:7b", "qwen2", "7.6B")]
    ok, why = validate_variants(v1)
    assert ok is False and "not a quantization study" in why


def test_identical_digests_are_rejected() -> None:
    ok, _ = validate_variants([_meta("llama3.2:3b", digest="x"), _meta("llama3.2:3b-instruct-q4_K_M", quant="Q8_0", digest="x")])
    assert ok is False


def test_bits_ordering() -> None:
    assert _meta("a", quant="Q4_K_M").approx_bits == 4
    assert _meta("a", quant="F16").approx_bits == 16

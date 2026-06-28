"""Tests for the Phase 4 temperature reliability study."""

from __future__ import annotations

from app.ollama_client import OllamaError
from app.schemas import ChatResponse
from app.temperature_study import (
    TemperaturePrompt,
    TemperatureStudyResult,
    find_variation_examples,
    run_temperature_generation,
    summarize_temperature_results,
)


class FakeTemperatureClient:
    """Fake client with queued model outputs."""

    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs
        self.calls = 0

    def generate(self, **kwargs: object) -> ChatResponse:
        self.calls += 1
        if not self.outputs:
            raise OllamaError("no fake outputs left")
        return ChatResponse(model=str(kwargs["model"]), response=self.outputs.pop(0))


def test_temperature_generation_retries_and_records_success() -> None:
    client = FakeTemperatureClient(
        [
            '{"task":"Submit assignment","priority":"urgent"}',
            (
                '{"task":"Submit assignment","due_date":"tomorrow 8 PM",'
                '"priority":"high","category":"academic"}'
            ),
        ]
    )

    result = run_temperature_generation(
        client=client,
        model="llama3.2:3b",
        prompt=TemperaturePrompt("temp_test", "Submit assignment tomorrow at 8 PM."),
        temperature=0.7,
        run=1,
    )

    assert result.success is True
    assert result.first_attempt_schema_valid is False
    assert result.attempts == 2
    assert result.priority == "high"
    assert client.calls == 2


def test_temperature_summary_tracks_failure_variation_and_consistency() -> None:
    results = [
        _result("temp_01", 0.0, 1, True, '{"task":"A"}'),
        _result("temp_01", 0.0, 2, True, '{"task":"A"}'),
        _result("temp_01", 0.0, 3, True, '{"task":"A"}'),
        _result("temp_01", 0.7, 1, True, '{"task":"A"}'),
        _result("temp_01", 0.7, 2, True, '{"task":"B"}'),
        _result("temp_01", 0.7, 3, False, None),
    ]

    summary = summarize_temperature_results(results)

    cold = summary[summary["temperature"] == 0.0].iloc[0]
    warm = summary[summary["temperature"] == 0.7].iloc[0]
    assert cold["answer_consistency"] == 1.0
    assert cold["final_schema_failure_rate"] == 0.0
    assert warm["answer_consistency"] == 0.3333
    assert warm["final_schema_failure_rate"] == 0.3333
    assert warm["avg_unique_outputs_per_prompt"] == 2.0


def test_find_variation_examples_returns_temperature_07_examples() -> None:
    results = [
        _result("temp_01", 0.7, 1, True, '{"task":"A"}'),
        _result("temp_01", 0.7, 2, True, '{"task":"B"}'),
        _result("temp_01", 0.7, 3, True, '{"task":"B"}'),
    ]

    examples = find_variation_examples(results, temperature=0.7)

    assert len(examples) == 1
    assert examples[0]["prompt_id"] == "temp_01"
    assert len(examples[0]["outputs"]) == 2


def _result(
    prompt_id: str,
    temperature: float,
    run: int,
    success: bool,
    normalized_output: str | None,
) -> TemperatureStudyResult:
    return TemperatureStudyResult(
        model_name="llama3.2:3b",
        prompt_id=prompt_id,
        prompt="Prompt text",
        temperature=temperature,
        run=run,
        success=success,
        first_attempt_schema_valid=success,
        attempts=1,
        total_latency_s=1.0,
        task="A" if success else None,
        due_date="tomorrow" if success else None,
        priority="high" if success else None,
        category="academic" if success else None,
        normalized_output=normalized_output,
        raw_output=normalized_output,
        error=None if success else "failed",
    )


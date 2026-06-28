"""Tests for the final assistant application endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.benchmark import write_benchmark_csv
from app.main import app
from app.schemas import BenchmarkResult, ChatResponse


class FakeFinalClient:
    """Fake Ollama client for final API endpoint tests."""

    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs

    def generate(self, **kwargs: object) -> ChatResponse:
        return ChatResponse(
            model=str(kwargs["model"]),
            response=self.outputs.pop(0),
            eval_count=20,
            eval_duration_s=1.0,
        )


def test_summarize_endpoint(monkeypatch: object) -> None:
    monkeypatch.setattr("app.main.client", FakeFinalClient(["Local inference runs models on your own hardware."]))
    api_client = TestClient(app)

    response = api_client.post(
        "/summarize",
        json={
            "text": "Local inference means running AI models on a laptop instead of a cloud API.",
            "model": "llama3.2:3b",
            "max_sentences": 2,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["summary"] == "Local inference runs models on your own hardware."
    assert body["tokens_per_second"] == 20.0


def test_classify_endpoint_returns_structured_envelope(monkeypatch: object) -> None:
    monkeypatch.setattr(
        "app.main.client",
        FakeFinalClient(['{"label":"billing","rationale":"The user mentions being charged twice."}']),
    )
    api_client = TestClient(app)

    response = api_client.post(
        "/classify",
        json={
            "text": "I was charged twice this month.",
            "labels": ["billing", "technical", "account", "other"],
            "model": "llama3.2:3b",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["label"] == "billing"


def test_benchmark_results_endpoint_reads_csv(tmp_path: Path, monkeypatch: object) -> None:
    csv_path = tmp_path / "benchmark_results.csv"
    write_benchmark_csv(
        [
            BenchmarkResult(
                model_name="llama3.2:3b",
                prompt_id="prompt_01",
                prompt_category="summarization",
                prompt="Summarize this.",
                run=1,
                temperature=0.2,
                input_tokens=3,
                prompt_length_chars=15,
                output_tokens=5,
                time_to_first_token_s=0.1,
                total_latency_s=0.5,
                tokens_per_second=10.0,
                memory_before_mb=100.0,
                memory_after_mb=101.0,
                peak_memory_mb=102.0,
                response_text="A short summary.",
            )
        ],
        csv_path,
    )
    monkeypatch.setattr("app.main.BENCHMARK_RESULTS_PATH", csv_path)
    api_client = TestClient(app)

    response = api_client.get("/benchmark/results")

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["model_name"] == "llama3.2:3b"


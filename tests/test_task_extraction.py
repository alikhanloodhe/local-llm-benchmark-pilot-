"""Tests for Phase 3 structured task extraction."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.schemas import ChatResponse, TaskExtractionRequest
from app.task_extractor import build_task_extraction_prompt, extract_task


class FakeTaskClient:
    """Fake Ollama client that returns predefined raw model outputs."""

    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs
        self.prompts: list[str] = []

    def generate(self, **kwargs: object) -> ChatResponse:
        self.prompts.append(str(kwargs["prompt"]))
        return ChatResponse(model=str(kwargs["model"]), response=self.outputs.pop(0))


def test_build_task_extraction_prompt_includes_schema_and_user_text() -> None:
    prompt = build_task_extraction_prompt(
        "Remind me to submit my AI assignment tomorrow at 8 PM and mark it high priority."
    )

    assert "Required JSON schema" in prompt
    assert '"priority"' in prompt
    assert '"academic"' in prompt
    assert "submit my AI assignment" in prompt


def test_extract_task_returns_valid_data_without_retry() -> None:
    client = FakeTaskClient(
        [
            (
                '{"task":"Submit AI assignment","due_date":"tomorrow 8 PM",'
                '"priority":"high","category":"academic"}'
            )
        ]
    )

    result = extract_task(
        client=client,
        request=TaskExtractionRequest(
            text="Remind me to submit my AI assignment tomorrow at 8 PM and mark it high priority."
        ),
    )

    assert result.success is True
    assert result.data is not None
    assert result.data.task == "Submit AI assignment"
    assert result.data.priority == "high"
    assert len(client.prompts) == 1


def test_extract_task_retries_once_after_invalid_json() -> None:
    client = FakeTaskClient(
        [
            '{"task":"Submit AI assignment","due_date":"tomorrow 8 PM","priority":"urgent"}',
            (
                '{"task":"Submit AI assignment","due_date":"tomorrow 8 PM",'
                '"priority":"high","category":"academic"}'
            ),
        ]
    )

    result = extract_task(
        client=client,
        request=TaskExtractionRequest(
            text="Remind me to submit my AI assignment tomorrow at 8 PM and mark it high priority."
        ),
    )

    assert result.success is True
    assert result.data is not None
    assert result.data.category == "academic"
    assert len(client.prompts) == 2
    assert "previous response failed validation" in client.prompts[1].lower()


def test_extract_task_fails_gracefully_after_retry() -> None:
    client = FakeTaskClient(
        [
            '{"task":"Submit AI assignment","priority":"urgent"}',
            '{"task":"Submit AI assignment","priority":"urgent"}',
        ]
    )

    result = extract_task(
        client=client,
        request=TaskExtractionRequest(text="Submit my AI assignment tomorrow."),
    )

    assert result.success is False
    assert result.error == "Model failed to return valid JSON after retry."
    assert result.raw_output == '{"task":"Submit AI assignment","priority":"urgent"}'


def test_extract_task_endpoint_returns_success_envelope(monkeypatch: object) -> None:
    fake_client = FakeTaskClient(
        [
            (
                '{"task":"Submit AI assignment","due_date":"tomorrow 8 PM",'
                '"priority":"high","category":"academic"}'
            )
        ]
    )
    monkeypatch.setattr("app.main.client", fake_client)
    api_client = TestClient(app)

    response = api_client.post(
        "/extract-task",
        json={
            "text": "Remind me to submit my AI assignment tomorrow at 8 PM and mark it high priority.",
            "model": "llama3.2:3b",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["priority"] == "high"
    assert body["error"] is None


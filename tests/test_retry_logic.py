"""Tests for structured generation retry behavior."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.ollama_client import OllamaClient
from app.schemas import ChatResponse, StructuredSummary


def test_generate_structured_retries_after_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    client = OllamaClient()
    responses = [
        ChatResponse(model="llama3.2:3b", response='{"topic": "Local inference"}'),
        ChatResponse(
            model="llama3.2:3b",
            response=(
                '{"topic": "Local inference", '
                '"summary": "Running models on your own hardware.", '
                '"key_points": ["offline", "private"]}'
            ),
        ),
    ]

    def fake_generate(**_: object) -> ChatResponse:
        return responses.pop(0)

    monkeypatch.setattr(client, "generate", fake_generate)

    result = client.generate_structured(
        model="llama3.2:3b",
        prompt="Summarize local inference.",
        schema=StructuredSummary,
        max_retries=1,
    )

    assert result.summary == "Running models on your own hardware."
    assert responses == []


def test_generate_structured_raises_after_retry_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    client = OllamaClient()

    def fake_generate(**_: object) -> ChatResponse:
        return ChatResponse(model="llama3.2:3b", response='{"topic": "Local inference"}')

    monkeypatch.setattr(client, "generate", fake_generate)

    with pytest.raises(ValidationError):
        client.generate_structured(
            model="llama3.2:3b",
            prompt="Summarize local inference.",
            schema=StructuredSummary,
            max_retries=1,
        )


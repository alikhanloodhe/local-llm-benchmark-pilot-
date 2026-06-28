"""Tests for Pydantic request and structured-output validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import ChatRequest, StructuredSummary, validate_model_json


def test_chat_request_strips_prompt_and_model() -> None:
    request = ChatRequest(prompt="  hello  ", model="  llama3.2:3b  ")

    assert request.prompt == "hello"
    assert request.model == "llama3.2:3b"


def test_structured_summary_accepts_valid_json() -> None:
    raw_json = """
    {
      "topic": "Local inference",
      "summary": "Running a model on your own machine.",
      "key_points": ["offline", "private", "hardware dependent"]
    }
    """

    result = validate_model_json(StructuredSummary, raw_json)

    assert result.topic == "Local inference"
    assert result.key_points == ["offline", "private", "hardware dependent"]


def test_structured_summary_rejects_missing_fields() -> None:
    with pytest.raises(ValidationError):
        validate_model_json(StructuredSummary, '{"topic": "Local inference"}')


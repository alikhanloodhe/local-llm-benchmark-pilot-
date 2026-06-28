"""Reusable assistant actions exposed by the FastAPI application."""

from __future__ import annotations

import json

from pydantic import ValidationError

from app.ollama_client import OllamaClient, OllamaError
from app.schemas import (
    ClassificationData,
    ClassificationRequest,
    ClassificationResponse,
    SummarizeRequest,
    SummarizeResponse,
    json_schema_for,
    validate_model_json,
)


CLASSIFICATION_SYSTEM_PROMPT = (
    "You classify user text into one of the provided labels. "
    "Return only valid JSON matching the schema."
)


def summarize_text(*, client: OllamaClient, request: SummarizeRequest) -> SummarizeResponse:
    """Summarize text with model selection and temperature control."""

    prompt = (
        f"Summarize the following text in no more than {request.max_sentences} sentences. "
        "Be concise and preserve the main facts.\n\n"
        f"Text:\n{request.text}"
    )
    response = client.generate(
        model=request.model,
        prompt=prompt,
        temperature=request.temperature,
        stream=False,
    )
    return SummarizeResponse(
        model=response.model,
        summary=response.response.strip(),
        total_duration_s=response.total_duration_s,
        eval_count=response.eval_count,
        tokens_per_second=response.tokens_per_second,
    )


def classify_text(
    *,
    client: OllamaClient,
    request: ClassificationRequest,
    max_retries: int = 1,
) -> ClassificationResponse:
    """Classify text into allowed labels with structured JSON validation."""

    validation_error: Exception | None = None
    raw_output: str | None = None

    for _ in range(max_retries + 1):
        prompt = build_classification_prompt(
            request,
            validation_error=validation_error,
            raw_output=raw_output,
        )
        try:
            response = client.generate(
                model=request.model,
                prompt=prompt,
                system_prompt=CLASSIFICATION_SYSTEM_PROMPT,
                temperature=request.temperature,
                stream=False,
                output_format=json_schema_for(ClassificationData),
            )
        except OllamaError as exc:
            return ClassificationResponse(success=False, error=str(exc))

        raw_output = response.response
        try:
            data = validate_model_json(ClassificationData, raw_output)
            normalized_label = data.label.strip().lower()
            if normalized_label not in request.labels:
                raise ValueError(
                    f"label must be one of {request.labels}, got {data.label!r}"
                )
            return ClassificationResponse(
                success=True,
                data=ClassificationData(label=normalized_label, rationale=data.rationale),
            )
        except (ValidationError, ValueError) as exc:
            validation_error = exc

    return ClassificationResponse(
        success=False,
        error="Model failed to return a valid classification after retry.",
        raw_output=raw_output,
    )


def build_classification_prompt(
    request: ClassificationRequest,
    *,
    validation_error: Exception | None = None,
    raw_output: str | None = None,
) -> str:
    """Build a schema-grounded classification prompt."""

    schema_json = json.dumps(json_schema_for(ClassificationData), indent=2)
    prompt = (
        "Classify the user's text into exactly one allowed label.\n\n"
        f"Allowed labels: {', '.join(request.labels)}\n\n"
        "Required JSON schema:\n"
        f"{schema_json}\n\n"
        "Rules:\n"
        "- Return only JSON. Do not include markdown fences or commentary.\n"
        "- The label must exactly match one allowed label.\n"
        "- Keep the rationale to one short sentence.\n\n"
        f"User text:\n{request.text}"
    )
    if validation_error is None:
        return prompt

    return (
        f"{prompt}\n\n"
        "The previous response failed validation.\n"
        f"Validation error:\n{validation_error}\n\n"
        f"Previous raw output:\n{raw_output or ''}\n\n"
        "Try once more. Return only valid JSON."
    )


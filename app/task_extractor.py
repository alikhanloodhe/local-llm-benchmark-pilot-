"""Structured task extraction with JSON schema validation and retry logic."""

from __future__ import annotations

import json

from pydantic import ValidationError

from app.ollama_client import OllamaClient, OllamaError
from app.schemas import (
    TaskExtraction,
    TaskExtractionRequest,
    TaskExtractionResponse,
    json_schema_for,
    validate_model_json,
)


SYSTEM_PROMPT = (
    "You extract task details from messy user text. "
    "Return only valid JSON that matches the provided schema."
)


def build_task_extraction_prompt(
    user_text: str,
    *,
    validation_error: ValidationError | None = None,
    raw_output: str | None = None,
) -> str:
    """Build a schema-grounded prompt for Ollama structured output."""

    schema_json = json.dumps(json_schema_for(TaskExtraction), indent=2)
    # v1 used the literal example "tomorrow 8 PM" here. That string leaked into
    # outputs for inputs that never mentioned it (a hallucinated due date), so
    # the rules below avoid concrete example values. The priority/category
    # rules are explicit so the gold labels in app/extraction_eval.py follow
    # directly from instructions the model was given.
    prompt = (
        "Convert the user's text into a structured task object.\n\n"
        "Required JSON schema:\n"
        f"{schema_json}\n\n"
        "Rules:\n"
        "- Return only JSON. Do not include markdown fences or commentary.\n"
        "- task: a short description of the action itself, without the date or time.\n"
        "- due_date: copy the date/time wording from the user's text, keeping relative expressions "
        "relative. Never invent a date or time that the text does not contain. If there is none, "
        'use "unspecified".\n'
        "- priority (low, medium, high): use the priority the user states. If they say it is important "
        "or urgent, use high. If they say it is not urgent or low priority, use low. Otherwise use medium.\n"
        "- category (academic, work, personal, other): academic = school, courses, research, advisors, "
        "seminars; work = job, office, colleagues, clients; personal = health, home, errands, shopping, "
        "bills and finances; other = anything else.\n\n"
        f"User text:\n{user_text}"
    )

    if validation_error is None:
        return prompt

    # The retry includes the validation error and prior output so the model can
    # correct exactly what failed while still seeing the original user request.
    return (
        f"{prompt}\n\n"
        "The previous response failed validation.\n"
        f"Validation error:\n{validation_error}\n\n"
        f"Previous raw output:\n{raw_output or ''}\n\n"
        "Try once more. Return only valid JSON matching the schema."
    )


def extract_task(
    *,
    client: OllamaClient,
    request: TaskExtractionRequest,
    max_retries: int = 1,
) -> TaskExtractionResponse:
    """Prompt Ollama, validate JSON with Pydantic, and retry once on failure."""

    validation_error: ValidationError | None = None
    raw_output: str | None = None

    for _ in range(max_retries + 1):
        prompt = build_task_extraction_prompt(
            request.text,
            validation_error=validation_error,
            raw_output=raw_output,
        )

        try:
            response = client.generate(
                model=request.model,
                prompt=prompt,
                system_prompt=SYSTEM_PROMPT,
                temperature=request.temperature,
                stream=False,
                output_format=json_schema_for(TaskExtraction),
            )
        except OllamaError as exc:
            return TaskExtractionResponse(success=False, error=str(exc))

        raw_output = response.response

        try:
            task = validate_model_json(TaskExtraction, raw_output)
        except ValidationError as exc:
            validation_error = exc
            continue

        return TaskExtractionResponse(success=True, data=task)

    return TaskExtractionResponse(
        success=False,
        error="Model failed to return valid JSON after retry.",
        raw_output=raw_output,
    )


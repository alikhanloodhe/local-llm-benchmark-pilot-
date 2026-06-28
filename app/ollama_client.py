"""Small Ollama HTTP client used by the CLI, API, and benchmarks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from app.schemas import ChatResponse, ModelInfo, json_schema_for, validate_model_json


NANOSECONDS_PER_SECOND = 1_000_000_000


class OllamaError(RuntimeError):
    """Raised when Ollama cannot be reached or returns an error response."""


@dataclass(frozen=True)
class StreamedGenerateResult:
    """Response text plus raw Ollama timing metadata from a streamed request."""

    model: str
    response: str
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    eval_duration_s: float | None = None


def _ns_to_seconds(value: int | float | None) -> float | None:
    if value is None:
        return None
    return float(value) / NANOSECONDS_PER_SECOND


class OllamaClient:
    """Synchronous client for Ollama's local HTTP API."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout_s: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def list_models(self) -> list[ModelInfo]:
        """Return local models known to the running Ollama daemon."""

        data = self._request("GET", "/api/tags")
        return [
            ModelInfo(
                name=item["name"],
                size=item.get("size"),
                modified_at=item.get("modified_at"),
                digest=item.get("digest"),
            )
            for item in data.get("models", [])
        ]

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        stream: bool = False,
        output_format: str | Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> ChatResponse:
        """Generate a response from a local Ollama model."""

        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": stream,
            "options": {"temperature": temperature, **dict(options or {})},
        }
        if system_prompt:
            payload["system"] = system_prompt
        if output_format is not None:
            payload["format"] = output_format

        data = self._request("POST", "/api/generate", json=payload)
        return ChatResponse(
            model=data.get("model", model),
            response=data.get("response", ""),
            total_duration_s=_ns_to_seconds(data.get("total_duration")),
            load_duration_s=_ns_to_seconds(data.get("load_duration")),
            prompt_eval_count=data.get("prompt_eval_count"),
            eval_count=data.get("eval_count"),
            eval_duration_s=_ns_to_seconds(data.get("eval_duration")),
        )

    def generate_stream(
        self,
        *,
        model: str,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        output_format: str | Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> StreamedGenerateResult:
        """Generate a response with Ollama streaming enabled.

        Ollama returns newline-delimited JSON chunks. The optional `on_token`
        callback is invoked for each non-empty streamed response fragment, which
        lets the benchmark capture time to first token without mixing timing
        logic into this HTTP client.
        """

        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {"temperature": temperature, **dict(options or {})},
        }
        if system_prompt:
            payload["system"] = system_prompt
        if output_format is not None:
            payload["format"] = output_format

        url = f"{self.base_url}/api/generate"
        chunks: list[str] = []
        final_data: dict[str, Any] = {}

        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                with client.stream("POST", url, json=payload) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise OllamaError(f"Ollama streamed invalid JSON: {line}") from exc

                        token = data.get("response", "")
                        if token:
                            chunks.append(token)
                            if on_token is not None:
                                on_token(token)

                        if data.get("done"):
                            final_data = data
        except httpx.HTTPStatusError as exc:
            raise OllamaError(f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}") from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Could not reach Ollama at {self.base_url}: {exc}") from exc

        return StreamedGenerateResult(
            model=final_data.get("model", model),
            response="".join(chunks),
            prompt_eval_count=final_data.get("prompt_eval_count"),
            eval_count=final_data.get("eval_count"),
            eval_duration_s=_ns_to_seconds(final_data.get("eval_duration")),
        )

    def generate_structured(
        self,
        *,
        model: str,
        prompt: str,
        schema: type[BaseModel],
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> BaseModel:
        """Generate JSON and retry when the model output fails validation."""

        active_prompt = prompt
        last_error: Exception | None = None

        for attempt in range(max_retries + 1):
            response = self.generate(
                model=model,
                prompt=active_prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                stream=False,
                output_format=json_schema_for(schema),
            )

            try:
                return validate_model_json(schema, response.response)
            except ValidationError as exc:
                last_error = exc
                active_prompt = self._retry_prompt(prompt, response.response, exc, attempt + 1)

        if last_error is None:
            raise OllamaError("structured generation failed without a validation error")
        raise last_error

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                response = client.request(method, url, **kwargs)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as exc:
            raise OllamaError(f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}") from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Could not reach Ollama at {self.base_url}: {exc}") from exc
        except ValueError as exc:
            raise OllamaError("Ollama returned a non-JSON response") from exc

    @staticmethod
    def _retry_prompt(original_prompt: str, invalid_json: str, error: ValidationError, attempt: int) -> str:
        # The retry keeps the original task visible and gives the model the exact
        # validation failure, which usually fixes malformed structured output.
        return (
            f"{original_prompt}\n\n"
            f"Retry attempt {attempt}: your previous response was invalid JSON for the required schema.\n"
            f"Validation error: {error}\n"
            f"Previous response:\n{invalid_json}\n\n"
            "Return only valid JSON. Do not include markdown fences or commentary."
        )

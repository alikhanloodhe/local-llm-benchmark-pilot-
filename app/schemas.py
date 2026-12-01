"""Pydantic schemas shared by the CLI, API, and benchmark runner."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    """Input accepted by both the CLI and the FastAPI chat endpoint."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1)
    model: str = Field(default="llama3.2:3b", min_length=1)
    system_prompt: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    stream: bool = False

    @field_validator("prompt", "model")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value cannot be blank")
        return value

    @field_validator("system_prompt")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class ChatResponse(BaseModel):
    """Normalized response returned by Ollama."""

    model_config = ConfigDict(extra="forbid")

    model: str
    response: str
    total_duration_s: float | None = None
    load_duration_s: float | None = None
    prompt_eval_count: int | None = None
    prompt_eval_duration_s: float | None = None
    eval_count: int | None = None
    eval_duration_s: float | None = None
    done_reason: str | None = None

    @property
    def tokens_per_second(self) -> float | None:
        if not self.eval_count or not self.eval_duration_s:
            return None
        return self.eval_count / self.eval_duration_s


class ModelInfo(BaseModel):
    """Subset of Ollama model metadata shown by the API."""

    name: str
    size: int | None = None
    modified_at: str | None = None
    digest: str | None = None


class BenchmarkRequest(BaseModel):
    """Request body for a benchmark run."""

    model_config = ConfigDict(extra="forbid")

    models: list[str] = Field(default_factory=lambda: ["llama3.2:3b"])
    prompts: list[str] | None = None
    limit_prompts: int | None = Field(default=None, ge=1, le=50)
    repeat: int = Field(default=1, ge=1, le=20)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class BenchmarkResult(BaseModel):
    """One measured prompt completion.

    Timing fields come from two sources:
    - client-side wall clock: `time_to_first_token_s`, `total_latency_s`
    - Ollama's own counters: `output_tokens`, `tokens_per_second` (decode
      speed = eval_count / eval_duration), `prefill_tokens_per_second`,
      `load_duration_s`.

    Memory fields:
    - `model_resident_mb` / `model_vram_mb`: Ollama's accounting of memory held
      by the loaded model (weights + KV cache + graph) from `GET /api/ps`.
      This is the primary memory metric.
    - `ollama_rss_peak_mb`: peak summed RSS of all Ollama processes sampled
      during generation (secondary; on Apple Silicon Metal allocations may not
      be fully visible in RSS).
    - `system_memory_used_mb`: whole-machine used memory before the request.
      Context only - it includes every other application and must not be
      attributed to the model.
    """

    model_name: str
    prompt_id: str
    prompt_category: str
    prompt: str
    run: int
    temperature: float
    input_tokens: int
    prompt_length_chars: int
    output_tokens: int
    time_to_first_token_s: float | None
    total_latency_s: float
    tokens_per_second: float
    response_text: str
    seed: int | None = None
    num_ctx: int | None = None
    num_predict: int | None = None
    block_position: int | None = None
    prompt_position: int | None = None
    prefill_tokens_per_second: float | None = None
    load_duration_s: float | None = None
    cold_load: bool | None = None
    done_reason: str | None = None
    truncated: bool | None = None
    model_resident_mb: float | None = None
    model_vram_mb: float | None = None
    ollama_rss_peak_mb: float | None = None
    system_memory_used_mb: float | None = None


class StructuredSummary(BaseModel):
    """Example schema for proving structured JSON generation works."""

    topic: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=1)
    key_points: list[str] = Field(..., min_length=1)

    @field_validator("key_points")
    @classmethod
    def strip_key_points(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("key_points must contain at least one non-blank item")
        return cleaned


class TaskExtractionRequest(BaseModel):
    """Messy user text that should be converted into a structured task."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1)
    model: str = Field(default="llama3.2:3b", min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    @field_validator("text", "model")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value cannot be blank")
        return value


class TaskExtraction(BaseModel):
    """Validated task object returned by the model."""

    model_config = ConfigDict(extra="forbid")

    task: str = Field(..., min_length=1)
    due_date: str = Field(..., min_length=1)
    priority: Literal["low", "medium", "high"]
    category: Literal["academic", "work", "personal", "other"]

    @field_validator("task", "due_date")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value cannot be blank")
        return value


class TaskExtractionResponse(BaseModel):
    """Stable success/failure envelope for structured task extraction."""

    success: bool
    data: TaskExtraction | None = None
    error: str | None = None
    raw_output: str | None = None


class ClassificationRequest(BaseModel):
    """Text classification request with caller-provided labels."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1)
    labels: list[str] = Field(default_factory=lambda: ["billing", "technical", "account", "other"])
    model: str = Field(default="llama3.2:3b", min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    @field_validator("text", "model")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value cannot be blank")
        return value

    @field_validator("labels")
    @classmethod
    def clean_labels(cls, value: list[str]) -> list[str]:
        cleaned = [label.strip().lower() for label in value if label.strip()]
        if not cleaned:
            raise ValueError("labels must contain at least one non-blank label")
        return list(dict.fromkeys(cleaned))


class ClassificationData(BaseModel):
    """Validated classification object returned by the model."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(..., min_length=1)
    rationale: str = Field(..., min_length=1)

    @field_validator("label", "rationale")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value cannot be blank")
        return value


class ClassificationResponse(BaseModel):
    """Stable success/failure envelope for classification."""

    success: bool
    data: ClassificationData | None = None
    error: str | None = None
    raw_output: str | None = None


class SummarizeRequest(BaseModel):
    """Summarization request with model and temperature controls."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1)
    model: str = Field(default="llama3.2:3b", min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_sentences: int = Field(default=3, ge=1, le=10)

    @field_validator("text", "model")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value cannot be blank")
        return value


class SummarizeResponse(BaseModel):
    """Summary plus the most useful Ollama timing fields."""

    model: str
    summary: str
    total_duration_s: float | None = None
    eval_count: int | None = None
    tokens_per_second: float | None = None


def validate_model_json(schema: type[BaseModel], raw_json: str) -> BaseModel:
    """Validate a raw JSON string against a Pydantic model.

    Keeping this as a tiny helper makes retry logic easy to unit test and keeps
    Ollama-specific concerns out of schema validation.
    """

    return schema.model_validate_json(raw_json)


def json_schema_for(model: type[BaseModel]) -> dict[str, Any]:
    """Return a JSON Schema object accepted by Ollama's `format` field."""

    return model.model_json_schema()

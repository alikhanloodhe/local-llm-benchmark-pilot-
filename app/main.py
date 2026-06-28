"""FastAPI entry point for the offline assistant."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException

from app.assistant_actions import classify_text, summarize_text
from app.benchmark import append_benchmark_csv, read_benchmark_csv, run_latency_benchmark
from app.ollama_client import OllamaClient, OllamaError
from app.schemas import (
    BenchmarkRequest,
    BenchmarkResult,
    ChatRequest,
    ChatResponse,
    ClassificationRequest,
    ClassificationResponse,
    ModelInfo,
    SummarizeRequest,
    SummarizeResponse,
    TaskExtractionRequest,
    TaskExtractionResponse,
)
from app.task_extractor import extract_task


app = FastAPI(title="Local AI Assistant", version="0.1.0")
client = OllamaClient()
BENCHMARK_RESULTS_PATH = Path("reports/benchmark_results.csv")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/models", response_model=list[ModelInfo])
def models() -> list[ModelInfo]:
    try:
        return client.list_models()
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        return client.generate(
            model=request.model,
            prompt=request.prompt,
            system_prompt=request.system_prompt,
            temperature=request.temperature,
            stream=False,
        )
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/summarize", response_model=SummarizeResponse)
def summarize(request: SummarizeRequest) -> SummarizeResponse:
    try:
        return summarize_text(client=client, request=request)
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/classify", response_model=ClassificationResponse)
def classify(request: ClassificationRequest) -> ClassificationResponse:
    return classify_text(client=client, request=request, max_retries=1)


@app.post("/benchmark", response_model=list[BenchmarkResult])
def benchmark(request: BenchmarkRequest) -> list[BenchmarkResult]:
    try:
        results = run_latency_benchmark(
            client=client,
            models=request.models,
            prompts=request.prompts,
            limit_prompts=request.limit_prompts,
            repeat=request.repeat,
            temperature=request.temperature,
        )
        append_benchmark_csv(results, BENCHMARK_RESULTS_PATH)
        return results
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/benchmark/results", response_model=list[BenchmarkResult])
def benchmark_results() -> list[BenchmarkResult]:
    return read_benchmark_csv(BENCHMARK_RESULTS_PATH)


@app.post("/extract-task", response_model=TaskExtractionResponse)
def extract_task_endpoint(request: TaskExtractionRequest) -> TaskExtractionResponse:
    return extract_task(client=client, request=request, max_retries=1)

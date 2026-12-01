"""A fake Ollama client that behaves like the real one, for offline tests."""

from __future__ import annotations

import json
import re

from app.ollama_client import RunningModel, StreamedGenerateResult
from app.schemas import ChatResponse, ModelInfo


GOOD_ANSWERS = {
    "train leaves": "Gap is 60 km, closing at 30 km/h, so 2 hours after 10:00.\nFinal answer: 12:00 PM",
    "benchmark runs 30 prompts": "30 x 2.5 = 75, plus 12 = 87.\nFinal answer: 87 seconds",
    "model a uses 3.2": "24-3.2=20.8 and 24-6.8=17.2.\nFinal answer: Model A, by 3.6 GB",
    "7-billion-parameter": "7e9 * 0.5 bytes = 3.5e9 bytes.\nFinal answer: 3.5 GB",
    "customer complaint": "billing",
    "urgent, normal, or low priority": "urgent",
    "sentiment": "negative",
    "benchmark result for an interactive": "poor",
    "what does cpu stand for": "Central Processing Unit",
    "comma-separated": "Privacy, offline access, lower cost",
    "estimate_tokens": "```python\ndef estimate_tokens(text: str) -> int:\n    return len(text.split())\n```",
    "/ping": '```python\nfrom fastapi import FastAPI\n\napp = FastAPI()\n\n@app.get("/ping")\ndef ping():\n    return {"status": "ok"}\n```',
    "pandas snippet": "```python\nresult = df.groupby('model_name')['total_latency_s'].mean()\n```",
    "invoice": '{"name": "Ali Khan", "date": "2026-06-10", "amount": 1250, "organization": "Northwind Labs"}',
    "support ticket": '{"category": "account", "priority": "high", "summary": "Password reset link expires"}',
    "ram_gb": '{"model": "MacBook Pro M4 Pro", "ram_gb": 24, "cpu_cores": 14, "gpu_cores": 20}',
    "keys task, metric, and target": '{"task": "measure", "metric": "total latency", "target": "under 5 seconds"}',
}

# The "weak" model gets these wrong (mirrors real v1 failures).
WEAK_OVERRIDES = {
    "train leaves": "Final answer: 11:00 AM",
    "comma-separated": "1. Privacy\n2. Offline access\n3. Lower cost",
    "invoice": '```json\n{"name": "Ali Khan", "date": "2026-06-10", "amount": "$1,250", "organization": "Northwind Labs"}\n```',
}


def _extraction_json(user_text: str, weak: bool) -> dict[str, str]:
    text = user_text.lower()
    priority = "high" if ("high priority" in text or "important" in text) else "low" if ("not urgent" in text or "low priority" in text) else "medium"
    category = (
        "academic" if any(w in text for w in ("assignment", "advisor", "seminar"))
        else "work" if any(w in text for w in ("work", "office", "colleague"))
        else "personal"
    )
    due = re.search(r"(tomorrow at 8 pm|next friday morning|next week|tonight at 9|monday 10 am|tomorrow afternoon|saturday|june 20 at 3 pm|wednesday evening|this weekend)", text)
    due_date = due.group(1) if due else "unspecified"
    if weak and "advisor" in text:
        due_date = "tomorrow 8 PM"  # invented time (hallucination)
    task = re.sub(r"[^a-z0-9 ']", "", text)[:60]
    return {"task": task, "due_date": due_date, "priority": priority, "category": category}


class FakeOllama:
    """Supports every OllamaClient method the pipeline uses."""

    def __init__(self, weak_models: tuple[str, ...] = ("weak:7b",)) -> None:
        self.weak_models = weak_models
        self.loaded: set[str] = set()
        self.calls: list[dict] = []
        self.unload_calls = 0

    # model management -------------------------------------------------
    def version(self) -> str:
        return "0.0-test"

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(name=m, size=2_000_000_000, digest=f"digest-{m}") for m in ("good:3b", "weak:7b", "llama3.2:3b")]

    def show(self, model: str) -> dict:
        return {"details": {"family": "llama", "parameter_size": "3.2B", "quantization_level": "Q4_K_M"},
                "model_info": {"general.architecture": "llama"}}

    def list_running(self) -> list[RunningModel]:
        return [RunningModel(name=m, size_bytes=3_000_000_000, size_vram_bytes=3_000_000_000) for m in self.loaded]

    def unload(self, model: str) -> None:
        self.loaded.discard(model)

    def unload_all(self) -> None:
        self.unload_calls += 1
        self.loaded.clear()

    # generation -------------------------------------------------------
    def _answer(self, model: str, prompt: str, output_format: object) -> str:
        weak = model in self.weak_models
        if "structured task object" in prompt:
            user_text = prompt.split("User text:\n", 1)[1].split("\n\n", 1)[0]
            data = json.dumps(_extraction_json(user_text, weak))
            if output_format is None and weak and "previous response failed" not in prompt.lower():
                return f"```json\n{data}\n```"  # prompt-only mode: fenced first attempt
            return data
        lowered = prompt.lower()
        for key, answer in GOOD_ANSWERS.items():
            if key in lowered:
                return WEAK_OVERRIDES.get(key, answer) if weak else answer
        return "A reasonable generic answer about latency, memory, privacy and hardware."

    def generate(self, *, model: str, prompt: str, output_format: object = None, **kwargs: object) -> ChatResponse:
        self.calls.append({"model": model, "prompt": prompt, "format": output_format, **kwargs})
        load = 0.0 if model in self.loaded else 1.5
        self.loaded.add(model)
        return ChatResponse(model=model, response=self._answer(model, prompt, output_format), load_duration_s=load,
                            eval_count=20, eval_duration_s=0.2, prompt_eval_count=10, prompt_eval_duration_s=0.01)

    def generate_stream(self, *, model: str, prompt: str, on_token=None, output_format: object = None, **kwargs: object) -> StreamedGenerateResult:
        self.calls.append({"model": model, "prompt": prompt, "stream": True, **kwargs})
        load = 0.0 if model in self.loaded else 1.5
        self.loaded.add(model)
        text = self._answer(model, prompt, output_format)
        if on_token:
            on_token(text[:3])
        speed = 0.1 if model in self.weak_models else 0.05
        return StreamedGenerateResult(model=model, response=text, prompt_eval_count=12, eval_count=50,
                                      eval_duration_s=speed * 10, prompt_eval_duration_s=0.02,
                                      load_duration_s=load, done_reason="stop")

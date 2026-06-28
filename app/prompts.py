"""Reusable prompt sets for smoke tests and Phase 2 benchmarks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkPrompt:
    """Prompt metadata used to group benchmark results by task type."""

    prompt_id: str
    category: str
    text: str


PHASE_2_PROMPTS: list[BenchmarkPrompt] = [
    BenchmarkPrompt(
        "prompt_01",
        "summarization",
        (
            "Summarize this paragraph in exactly three bullet points: Local inference means "
            "running an AI model on your own device instead of sending prompts to a remote "
            "cloud service. It can improve privacy, reduce dependency on internet access, "
            "and make experiments more controllable, but performance depends on local hardware."
        ),
    ),
    BenchmarkPrompt(
        "prompt_02",
        "summarization",
        (
            "Summarize the following meeting note in two sentences: The data team agreed to "
            "benchmark llama3.2:3b and mistral:7b on the MacBook Pro. They will measure latency, "
            "time to first token, output speed, and memory usage before deciding which model "
            "to use for the offline assistant prototype."
        ),
    ),
    BenchmarkPrompt(
        "prompt_03",
        "summarization",
        (
            "Create a short executive summary of this idea: A local AI assistant can answer "
            "questions, summarize notes, extract structured information, and help write code "
            "without sending private documents outside the laptop."
        ),
    ),
    BenchmarkPrompt(
        "prompt_04",
        "reasoning",
        "A train leaves at 9:00 AM traveling 60 km/h. Another leaves the same station at 10:00 AM traveling 90 km/h. When does the second train catch the first?",
    ),
    BenchmarkPrompt(
        "prompt_05",
        "reasoning",
        "If all project benchmarks must be reproducible, and streaming changes timing measurements, what two controls should be documented before comparing models?",
    ),
    BenchmarkPrompt(
        "prompt_06",
        "reasoning",
        "A laptop has 24 GB RAM. Model A uses 3.2 GB and Model B uses 6.8 GB. Explain which model leaves more room for multitasking and by how much.",
    ),
    BenchmarkPrompt(
        "prompt_07",
        "classification",
        "Classify this customer complaint as billing, technical, account, or other: I was charged twice this month even though my plan says one monthly payment.",
    ),
    BenchmarkPrompt(
        "prompt_08",
        "classification",
        "Classify this message as urgent, normal, or low priority: The production API is returning 500 errors for every login request.",
    ),
    BenchmarkPrompt(
        "prompt_09",
        "classification",
        "Classify the sentiment as positive, neutral, or negative: The assistant is useful, but it becomes slow whenever I ask for long summaries.",
    ),
    BenchmarkPrompt(
        "prompt_10",
        "json_extraction",
        (
            "Extract name, date, amount, and organization as JSON from this text: Ali Khan "
            "submitted an invoice for $1,250 to Northwind Labs on 2026-06-10."
        ),
    ),
    BenchmarkPrompt(
        "prompt_11",
        "json_extraction",
        (
            "Return only JSON for this support ticket with keys category, priority, and summary: "
            "The user cannot reset their password because the email link expires immediately."
        ),
    ),
    BenchmarkPrompt(
        "prompt_12",
        "json_extraction",
        (
            "Extract a JSON object with keys model, ram_gb, cpu_cores, and gpu_cores from this "
            "text: MacBook Pro with Apple M4 Pro, 24 GB unified memory, 14 CPU cores, and 20 GPU cores."
        ),
    ),
    BenchmarkPrompt(
        "prompt_13",
        "coding",
        "Write a Python function that estimates token count using whitespace word count and returns an integer.",
    ),
    BenchmarkPrompt(
        "prompt_14",
        "coding",
        "Write a small FastAPI endpoint named /ping that returns {'status': 'ok'}.",
    ),
    BenchmarkPrompt(
        "prompt_15",
        "coding",
        "Explain how you would measure time to first token when calling a streaming HTTP API in Python.",
    ),
    BenchmarkPrompt(
        "prompt_16",
        "rewriting",
        "Rewrite this sentence to be clearer and more professional: local llms are cool because your stuff stays on the machine and its faster sometimes.",
    ),
    BenchmarkPrompt(
        "prompt_17",
        "rewriting",
        "Rewrite this paragraph for a technical report: I ran some prompts and the model felt pretty fast, but I need numbers to prove it.",
    ),
    BenchmarkPrompt(
        "prompt_18",
        "rewriting",
        "Convert this into a concise README instruction: first make sure ollama is installed then pull the models then run the python script.",
    ),
    BenchmarkPrompt(
        "prompt_19",
        "instruction_following",
        "Answer in exactly four words: What does CPU stand for?",
    ),
    BenchmarkPrompt(
        "prompt_20",
        "instruction_following",
        "Give exactly three comma-separated benefits of offline inference. Do not add a sentence.",
    ),
    BenchmarkPrompt(
        "prompt_21",
        "instruction_following",
        "Return a numbered list with exactly three steps for starting a local Ollama benchmark.",
    ),
    BenchmarkPrompt(
        "prompt_22",
        "multi_step_planning",
        "Create a five-step plan to compare llama3.2:3b and mistral:7b for an offline assistant project.",
    ),
    BenchmarkPrompt(
        "prompt_23",
        "multi_step_planning",
        "Plan a benchmark run that records latency, time to first token, tokens per second, and memory usage.",
    ),
    BenchmarkPrompt(
        "prompt_24",
        "multi_step_planning",
        "Design a simple validation workflow for generated JSON that includes retry logic and final failure handling.",
    ),
    BenchmarkPrompt(
        "prompt_25",
        "summarization",
        "Summarize what quantization trade-offs mean for a beginner in two short paragraphs.",
    ),
    BenchmarkPrompt(
        "prompt_26",
        "reasoning",
        "Why might a smaller quantized model respond faster than a larger model even if the larger model has better quality?",
    ),
    BenchmarkPrompt(
        "prompt_27",
        "classification",
        "Classify this benchmark result as good, acceptable, or poor: latency 18 seconds, 7 tokens per second, peak memory 19 GB on a 24 GB laptop.",
    ),
    BenchmarkPrompt(
        "prompt_28",
        "json_extraction",
        "Return only JSON with keys task, metric, and target from this sentence: Measure total latency and keep the average under 5 seconds.",
    ),
    BenchmarkPrompt(
        "prompt_29",
        "coding",
        "Write a pandas snippet that groups benchmark rows by model_name and computes mean total_latency_s.",
    ),
    BenchmarkPrompt(
        "prompt_30",
        "instruction_following",
        "Explain recursion to a beginner using one analogy and no more than 70 words.",
    ),
]


DEFAULT_BENCHMARK_PROMPTS = [prompt.text for prompt in PHASE_2_PROMPTS[:3]]

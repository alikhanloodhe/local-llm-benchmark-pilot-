"""Benchmark prompt set with per-prompt evaluation checks.

Design rules (v2):
- Every prompt has at least one check, and every check is tied to an explicit
  instruction or an objectively verifiable answer in the prompt itself.
- Classification prompts ask for the label only and have one unambiguous gold
  label.
- Reasoning prompts ask for a final line "Final answer: ..." so correctness is
  checked against the model's stated answer, not against any number that
  happens to appear in its working.
- Coding prompts name the function/variable so the code can be executed
  against unit tests.

Changes from v1 that matter for defensibility:
- prompt_19 asked for "exactly four words" for "What does CPU stand for?" whose
  correct answer has three words, so every correct answer was penalised. It
  now asks for three words.
- prompt_05 and prompt_26 were open-ended opinions with no checkable answer.
  They are now arithmetic questions with a single right answer.
- prompt_09 used a mixed-sentiment sentence with no defensible single gold
  label. It now has an unambiguous gold label.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app import checks as c
from app.checks import Check


@dataclass(frozen=True)
class BenchmarkPrompt:
    """Prompt metadata used to group and evaluate benchmark results."""

    prompt_id: str
    category: str
    text: str
    checks: tuple[Check, ...] = field(default=(), compare=False)


FINAL_LINE = ' End your response with a final line in the form "Final answer: <answer>".'
FINAL_LINE_CHECK = Check(
    "final_answer_line", "constraint", c.has_final_answer_line, 'Ends with a "Final answer:" line'
)


def _label_checks(gold: str, labels: list[str]) -> tuple[Check, ...]:
    return (
        Check("gold_label", "correctness", c.label_is(gold, labels), f"Answer is '{gold}' (and no other label)"),
        Check("label_only", "constraint", c.label_only(labels), "Response is only the label"),
    )


CLASSIFY_SUFFIX = " Reply with the label only."

PHASE_2_PROMPTS: list[BenchmarkPrompt] = [
    # ---------------------------------------------------------------- summarization
    BenchmarkPrompt(
        "prompt_01",
        "summarization",
        (
            "Summarize this paragraph in exactly three bullet points: Local inference means "
            "running an AI model on your own device instead of sending prompts to a remote "
            "cloud service. It can improve privacy, reduce dependency on internet access, "
            "and make experiments more controllable, but performance depends on local hardware."
        ),
        (
            Check("three_bullets", "constraint", c.exact_bullet_count(3), "Exactly three bullet points"),
            Check(
                "key_facts",
                "coverage",
                c.contains_all(r"privacy|private", r"internet|offline|connect", r"hardware|device"),
                "Mentions privacy, internet dependence, and hardware",
            ),
        ),
    ),
    BenchmarkPrompt(
        "prompt_02",
        "summarization",
        (
            "Summarize the following meeting note in exactly two sentences: The data team agreed to "
            "benchmark llama3.2:3b and mistral:7b on the MacBook Pro. They will measure latency, "
            "time to first token, output speed, and memory usage before deciding which model "
            "to use for the offline assistant prototype."
        ),
        (
            Check("two_sentences", "constraint", c.exact_sentence_count(2), "Exactly two sentences"),
            Check(
                "key_facts",
                "coverage",
                c.contains_all(r"llama", r"mistral", r"latency|speed|memory"),
                "Mentions both models and the measured metrics",
            ),
        ),
    ),
    BenchmarkPrompt(
        "prompt_03",
        "summarization",
        (
            "Write an executive summary of this idea in no more than 50 words: A local AI assistant "
            "can answer questions, summarize notes, extract structured information, and help write "
            "code without sending private documents outside the laptop."
        ),
        (
            Check("max_50_words", "constraint", c.word_count_at_most(50), "At most 50 words"),
            Check(
                "key_facts",
                "coverage",
                c.contains_all(r"privat|local|offline|on-device|without sending|never leave|stays?", r"summar|question|code|extract"),
                "Mentions privacy/locality and the capabilities",
            ),
        ),
    ),
    BenchmarkPrompt(
        "prompt_25",
        "summarization",
        "Explain what quantization trade-offs mean for a beginner in exactly two short paragraphs.",
        (
            Check("two_paragraphs", "constraint", c.exact_paragraph_count(2), "Exactly two paragraphs"),
            Check(
                "key_facts",
                "coverage",
                c.contains_all(r"smaller|memory|size|faster|speed|bits?", r"quality|accura|precision|performance"),
                "Mentions the size/speed benefit and the quality cost",
            ),
        ),
    ),
    # ---------------------------------------------------------------- reasoning
    BenchmarkPrompt(
        "prompt_04",
        "reasoning",
        (
            "A train leaves at 9:00 AM traveling 60 km/h. Another leaves the same station at 10:00 AM "
            "traveling 90 km/h in the same direction. At what time does the second train catch the first?"
            + FINAL_LINE
        ),
        (
            Check(
                "answer_12pm",
                "correctness",
                c.final_answer(
                    any_of=[r"\b12:00\b", r"\bnoon\b", r"\b12\s*p\.?\s*m\b"],
                    none_of=[r"12:00\s*a\.?\s*m", r"\b11:00\b", r"\b1:00\b", r"\b11\s*a\.?\s*m"],
                ),
                "Final answer is 12:00 PM (noon)",
            ),
            FINAL_LINE_CHECK,
        ),
    ),
    BenchmarkPrompt(
        "prompt_05",
        "reasoning",
        (
            "A benchmark runs 30 prompts. Each prompt takes 2.5 seconds on average, and loading the "
            "model once takes an extra 12 seconds. What is the total wall-clock time in seconds?"
            + FINAL_LINE
        ),
        (
            Check(
                "answer_87",
                "correctness",
                c.final_answer(any_of=[r"(?<![\d.])87(?:\.0+)?(?![\d.])"]),
                "Final answer is 87 seconds",
            ),
            FINAL_LINE_CHECK,
        ),
    ),
    BenchmarkPrompt(
        "prompt_06",
        "reasoning",
        (
            "A laptop has 24 GB RAM. Model A uses 3.2 GB and Model B uses 6.8 GB. Which model leaves "
            "more room for multitasking, and by how many GB?" + FINAL_LINE
        ),
        (
            Check(
                "answer_A_3_6",
                "correctness",
                c.final_answer(
                    all_of=[r"\bmodel a\b|^a\b", r"(?<![\d.])3\.6(?![\d])"],
                    none_of=[r"^model b\b", r"^b\b"],
                ),
                "Final answer is Model A, by 3.6 GB",
            ),
            FINAL_LINE_CHECK,
        ),
    ),
    BenchmarkPrompt(
        "prompt_26",
        "reasoning",
        (
            "Approximately how many gigabytes are needed to store the weights of a 7-billion-parameter "
            "model quantized to 4 bits per weight? Ignore all overhead." + FINAL_LINE
        ),
        (
            Check(
                "answer_3_5gb",
                "correctness",
                c.final_answer(any_of=[r"(?<![\d.])3\.5\s*(?:gb|gigabytes?)?\b", r"(?<![\d.])3\.2[56]?\s*(?:gb|gib)"]),
                "Final answer is ~3.5 GB (3.26 GiB also accepted)",
            ),
            FINAL_LINE_CHECK,
        ),
    ),
    # ---------------------------------------------------------------- classification
    BenchmarkPrompt(
        "prompt_07",
        "classification",
        (
            "Classify this customer complaint as billing, technical, account, or other."
            + CLASSIFY_SUFFIX
            + " Complaint: I was charged twice this month even though my plan says one monthly payment."
        ),
        _label_checks("billing", ["billing", "technical", "account", "other"]),
    ),
    BenchmarkPrompt(
        "prompt_08",
        "classification",
        (
            "Classify this message as urgent, normal, or low priority."
            + CLASSIFY_SUFFIX
            + " Message: The production API is returning 500 errors for every login request."
        ),
        _label_checks("urgent", ["urgent", "normal", "low priority"]),
    ),
    BenchmarkPrompt(
        "prompt_09",
        "classification",
        (
            "Classify the sentiment as positive, neutral, or negative."
            + CLASSIFY_SUFFIX
            + " Text: The assistant keeps crashing and I lost an hour of work today."
        ),
        _label_checks("negative", ["positive", "neutral", "negative"]),
    ),
    BenchmarkPrompt(
        "prompt_27",
        "classification",
        (
            "Classify this benchmark result for an interactive chat assistant as good, acceptable, or poor."
            + CLASSIFY_SUFFIX
            + " Result: latency 18 seconds, 7 tokens per second, peak memory 19 GB on a 24 GB laptop."
        ),
        _label_checks("poor", ["good", "acceptable", "poor"]),
    ),
    # ---------------------------------------------------------------- json extraction
    BenchmarkPrompt(
        "prompt_10",
        "json_extraction",
        (
            "Extract name, date, amount, and organization as a JSON object from this text. Return only "
            "the JSON object. Text: Ali Khan submitted an invoice for $1,250 to Northwind Labs on 2026-06-10."
        ),
        (
            Check("json_only", "constraint", c.is_json_only, "Raw response is only a JSON object"),
            Check("keys", "correctness", c.json_keys_exactly("name", "date", "amount", "organization"), "Exactly the requested keys"),
            Check("name", "correctness", c.json_text_matches("name", r"^\s*ali khan\s*$"), "name = Ali Khan"),
            Check("date", "correctness", c.json_text_matches("date", r"2026-06-10"), "date = 2026-06-10"),
            Check("amount", "correctness", c.json_number_equals("amount", 1250), "amount = 1250"),
            Check("organization", "correctness", c.json_text_matches("organization", r"^\s*northwind labs\s*$"), "organization = Northwind Labs"),
        ),
    ),
    BenchmarkPrompt(
        "prompt_11",
        "json_extraction",
        (
            "Return only JSON for this support ticket with keys category, priority, and summary: "
            "The user cannot reset their password because the email link expires immediately."
        ),
        (
            Check("json_only", "constraint", c.is_json_only, "Raw response is only a JSON object"),
            Check("keys", "correctness", c.json_keys_exactly("category", "priority", "summary"), "Exactly the requested keys"),
            Check("summary_content", "coverage", c.json_text_matches("summary", r"password|reset|link"), "Summary mentions the password-reset link"),
        ),
    ),
    BenchmarkPrompt(
        "prompt_12",
        "json_extraction",
        (
            "Extract a JSON object with keys model, ram_gb, cpu_cores, and gpu_cores from this text. Return only "
            "the JSON object. Text: MacBook Pro with Apple M4 Pro, 24 GB unified memory, 14 CPU cores, and 20 GPU cores."
        ),
        (
            Check("json_only", "constraint", c.is_json_only, "Raw response is only a JSON object"),
            Check("keys", "correctness", c.json_keys_exactly("model", "ram_gb", "cpu_cores", "gpu_cores"), "Exactly the requested keys"),
            Check("model", "correctness", c.json_text_matches("model", r"m4 pro|macbook pro"), "model mentions MacBook Pro / M4 Pro"),
            Check("ram_gb", "correctness", c.json_number_equals("ram_gb", 24), "ram_gb = 24"),
            Check("cpu_cores", "correctness", c.json_number_equals("cpu_cores", 14), "cpu_cores = 14"),
            Check("gpu_cores", "correctness", c.json_number_equals("gpu_cores", 20), "gpu_cores = 20"),
        ),
    ),
    BenchmarkPrompt(
        "prompt_28",
        "json_extraction",
        (
            "Return only JSON with keys task, metric, and target from this sentence: "
            "Measure total latency and keep the average under 5 seconds."
        ),
        (
            Check("json_only", "constraint", c.is_json_only, "Raw response is only a JSON object"),
            Check("keys", "correctness", c.json_keys_exactly("task", "metric", "target"), "Exactly the requested keys"),
            Check("metric", "correctness", c.json_text_matches("metric", r"latency"), "metric mentions latency"),
            Check("target", "correctness", c.json_text_matches("target", r"(?<![\d.])5(?![\d])"), "target contains 5 (seconds)"),
        ),
    ),
    # ---------------------------------------------------------------- coding
    BenchmarkPrompt(
        "prompt_13",
        "coding",
        (
            "Write a Python function named estimate_tokens(text: str) -> int that returns the number of "
            "whitespace-separated words in text. Put the code in a single Python code block."
        ),
        (
            Check(
                "unit_tests",
                "correctness",
                c.python_function_passes(
                    "estimate_tokens",
                    [(("hello world",), 2), (("",), 0), (("  spaced   out  words ",), 3), (("one\ttwo\nthree",), 3)],
                ),
                "Function passes 4 unit tests (incl. empty string and mixed whitespace)",
            ),
        ),
    ),
    BenchmarkPrompt(
        "prompt_14",
        "coding",
        (
            'Write a minimal FastAPI application with a GET endpoint /ping that returns {"status": "ok"}. '
            "Put all the code in a single Python code block."
        ),
        (Check("endpoint_works", "correctness", c.fastapi_ping_works(), 'GET /ping returns 200 and {"status": "ok"} via TestClient'),),
    ),
    BenchmarkPrompt(
        "prompt_15",
        "coding",
        "Explain how you would measure time to first token when calling a streaming HTTP API in Python.",
        (
            Check(
                "key_concepts",
                "coverage",
                c.contains_all(
                    r"perf_counter|time\.time|monotonic|timer|timestamp",
                    r"stream|iter_lines|iter_content|iter_bytes|chunk",
                    r"first (token|chunk|byte|response)",
                ),
                "Mentions a timer, iterating the stream, and the first chunk",
            ),
        ),
    ),
    BenchmarkPrompt(
        "prompt_29",
        "coding",
        (
            "Write a pandas snippet that groups a DataFrame named df by model_name and computes the mean of "
            "total_latency_s. Assign the result to a variable named result. Put the code in a single Python code block."
        ),
        (Check("result_correct", "correctness", c.pandas_groupby_mean_works(), "Executed `result` equals the true group means"),),
    ),
    # ---------------------------------------------------------------- rewriting
    BenchmarkPrompt(
        "prompt_16",
        "rewriting",
        (
            "Rewrite this sentence to be clearer and more professional. Return only the rewritten sentence: "
            "local llms are cool because your stuff stays on the machine and its faster sometimes."
        ),
        (
            Check("no_slang", "constraint", c.contains_none(r"\bcool\b", r"\bstuff\b"), "Removes slang ('cool', 'stuff')"),
            Check("max_60_words", "constraint", c.word_count_at_most(60), "Single rewrite, at most 60 words"),
            Check(
                "meaning_kept",
                "coverage",
                c.contains_all(r"data|privacy|private|local|device|machine", r"fast|speed|latency|performance|quick"),
                "Keeps both ideas: data stays local, and speed",
            ),
        ),
    ),
    BenchmarkPrompt(
        "prompt_17",
        "rewriting",
        (
            "Rewrite this paragraph for a technical report. Return only the rewritten text: "
            "I ran some prompts and the model felt pretty fast, but I need numbers to prove it."
        ),
        (
            Check("no_informal", "constraint", c.contains_none(r"\bpretty\b", r"\bfelt\b"), "Removes informal wording ('pretty', 'felt')"),
            Check("max_80_words", "constraint", c.word_count_at_most(80), "At most 80 words"),
            Check(
                "meaning_kept",
                "coverage",
                c.contains_all(r"quantitativ|measur|metric|data|benchmark|empiric|numer", r"fast|speed|latency|performance|responsive"),
                "Keeps both ideas: speed impression and need for measurements",
            ),
        ),
    ),
    BenchmarkPrompt(
        "prompt_18",
        "rewriting",
        (
            "Convert this into a concise README instruction of no more than 40 words: first make sure ollama "
            "is installed then pull the models then run the python script."
        ),
        (
            Check("max_40_words", "constraint", c.word_count_at_most(40), "At most 40 words"),
            Check("ordered_steps", "correctness", c.appear_in_order(r"install", r"pull", r"run|python"), "Steps in order: install, pull, run"),
        ),
    ),
    # ---------------------------------------------------------------- instruction following
    BenchmarkPrompt(
        "prompt_19",
        "instruction_following",
        "Answer in exactly three words: What does CPU stand for?",
        (
            Check("three_words", "constraint", c.exact_word_count(3), "Exactly three words"),
            Check("correct", "correctness", c.contains_all(r"central processing unit"), "Says 'Central Processing Unit'"),
        ),
    ),
    BenchmarkPrompt(
        "prompt_20",
        "instruction_following",
        "Give exactly three comma-separated benefits of offline inference. Output only the list on one line, with no other text.",
        (Check("comma_list", "constraint", c.single_line_comma_list(3), "One line, exactly three comma-separated short items"),),
    ),
    BenchmarkPrompt(
        "prompt_21",
        "instruction_following",
        "Return a numbered list with exactly three steps for starting a local Ollama benchmark.",
        (
            Check("three_numbered", "constraint", c.exact_numbered_items(3), "Top-level numbered items are exactly 1..3"),
            Check("mentions_ollama", "coverage", c.contains_all(r"ollama"), "Mentions Ollama"),
        ),
    ),
    BenchmarkPrompt(
        "prompt_30",
        "instruction_following",
        "Explain recursion to a beginner using one analogy and no more than 70 words.",
        (
            Check("max_70_words", "constraint", c.word_count_at_most(70), "At most 70 words"),
            Check("key_idea", "coverage", c.contains_all(r"itself|smaller|base case|stop"), "Mentions self-reference / base case"),
        ),
    ),
    # ---------------------------------------------------------------- multi-step planning
    BenchmarkPrompt(
        "prompt_22",
        "multi_step_planning",
        "Create a numbered five-step plan to compare llama3.2:3b and mistral:7b for an offline assistant project.",
        (
            Check("five_numbered", "constraint", c.exact_numbered_items(5), "Top-level numbered items are exactly 1..5"),
            Check(
                "key_content",
                "coverage",
                c.contains_all(r"llama", r"mistral"),
                "Mentions both models being compared",
            ),
        ),
    ),
    BenchmarkPrompt(
        "prompt_23",
        "multi_step_planning",
        "Plan a benchmark run that records latency, time to first token, tokens per second, and memory usage.",
        (
            Check(
                "all_metrics",
                "coverage",
                c.contains_all(r"latency", r"first token|ttft", r"tokens?\s*(per|/)\s*s|throughput", r"memory|ram"),
                "Covers all four requested metrics",
            ),
        ),
    ),
    BenchmarkPrompt(
        "prompt_24",
        "multi_step_planning",
        "Design a simple validation workflow for generated JSON that includes retry logic and final failure handling.",
        (
            Check(
                "all_parts",
                "coverage",
                c.contains_all(r"validat|schema", r"retr(y|ies)", r"fail|error|fallback"),
                "Covers validation, retry, and final failure handling",
            ),
        ),
    ),
]

PROMPTS_BY_ID: dict[str, BenchmarkPrompt] = {prompt.prompt_id: prompt for prompt in PHASE_2_PROMPTS}

DEFAULT_BENCHMARK_PROMPTS = [prompt.text for prompt in PHASE_2_PROMPTS[:3]]

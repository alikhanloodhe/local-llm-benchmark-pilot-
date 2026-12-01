"""Fix 1: check-based evaluation must verify correctness, not style."""

from __future__ import annotations

from app import checks as c
from app.evaluator import evaluate_response
from app.prompts import PHASE_2_PROMPTS, PROMPTS_BY_ID


def _run(prompt_id: str, response: str) -> dict:
    return evaluate_response(PROMPTS_BY_ID[prompt_id], response).check_results


def test_every_prompt_has_checks_and_unique_ids() -> None:
    assert len(PHASE_2_PROMPTS) == 30
    assert len(PROMPTS_BY_ID) == 30
    assert all(prompt.checks for prompt in PHASE_2_PROMPTS)


def test_wrong_arithmetic_answer_fails_even_with_long_working() -> None:
    # Real v1 Mistral output ended "...catches up with the first train at 11:00 AM" and scored 4/5.
    wrong = "Let x be the hours... 30x = 3600, x = 120 minutes.\nFinal answer: 11:00 AM"
    right = "The gap is 60 km at 30 km/h relative speed.\nFinal answer: 12:00 PM"
    assert _run("prompt_04", wrong)["answer_12pm"] is False
    assert _run("prompt_04", right)["answer_12pm"] is True
    assert _run("prompt_04", right)["final_answer_line"] is True


def test_final_answer_takes_precedence_over_numbers_in_working() -> None:
    response = "First I guessed 12:00 but that is wrong.\nFinal answer: 11:00 AM"
    assert _run("prompt_04", response)["answer_12pm"] is False


def test_three_word_cpu_prompt_accepts_correct_answer() -> None:
    # v1 asked for four words, so this correct answer was penalised for every model.
    assert _run("prompt_19", "Central Processing Unit.") == {"three_words": True, "correct": True}


def test_label_checks_reject_off_list_and_multiple_labels() -> None:
    assert _run("prompt_09", "negative") == {"gold_label": True, "label_only": True}
    assert _run("prompt_09", "Mixed, leaning negative")["label_only"] is False
    assert _run("prompt_09", "neutral or negative")["gold_label"] is False
    assert _run("prompt_08", "Low priority")["gold_label"] is False


def test_json_checks_separate_format_from_content() -> None:
    fenced = '```json\n{"name": "Ali Khan", "date": "2026-06-10", "amount": "$1,250", "organization": "Northwind Labs"}\n```'
    result = _run("prompt_10", fenced)
    assert result["json_only"] is False
    assert all(result[k] for k in ("keys", "name", "date", "amount", "organization"))


def test_comma_list_constraint_rejects_numbered_list() -> None:
    assert _run("prompt_20", "Privacy, offline access, lower cost")["comma_list"] is True
    assert _run("prompt_20", "1. Privacy\n2. Offline\n3. Cost")["comma_list"] is False


def test_numbered_items_ignore_sub_items() -> None:
    plan = "1. Install\n   1. sub step\n2. Pull models\n3. Run benchmark"
    assert c.exact_numbered_items(3)(plan) is True
    assert c.exact_numbered_items(3)("1. a\n2. b\n3. c\n4. d") is False


def test_code_is_executed_against_unit_tests() -> None:
    good = "```python\ndef estimate_tokens(text: str) -> int:\n    return len(text.split())\n```"
    buggy = "```python\ndef estimate_tokens(text: str) -> int:\n    return len(text.split(' '))\n```"
    assert _run("prompt_13", good)["unit_tests"] is True
    assert _run("prompt_13", buggy)["unit_tests"] is False


def test_fastapi_and_pandas_snippets_are_executed() -> None:
    app_code = '```python\nfrom fastapi import FastAPI\napp = FastAPI()\n@app.get("/ping")\ndef ping():\n    return {"status": "ok"}\n```'
    wrong_app = app_code.replace('"ok"', '"up"')
    assert _run("prompt_14", app_code)["endpoint_works"] is True
    assert _run("prompt_14", wrong_app)["endpoint_works"] is False

    snippet = "```python\nimport pandas as pd\nresult = df.groupby('model_name')['total_latency_s'].mean()\n```"
    wrong = "```python\nresult = df.groupby('model_name')['total_latency_s'].sum()\n```"
    assert _run("prompt_29", snippet)["result_correct"] is True
    assert _run("prompt_29", wrong)["result_correct"] is False


def test_code_checks_are_not_evaluated_when_execution_disabled(monkeypatch) -> None:
    monkeypatch.setattr(c, "CODE_EXECUTION_ENABLED", False)
    result = evaluate_response(PROMPTS_BY_ID["prompt_13"], "def estimate_tokens(t): return 0")
    assert result.check_results["unit_tests"] is None
    assert result.checks_evaluated == 0
    assert result.overall_score is None


def test_scores_can_reach_full_marks_and_empty_fails() -> None:
    perfect = evaluate_response(PROMPTS_BY_ID["prompt_07"], "billing")
    assert perfect.overall_score == 1.0 and perfect.all_correct is True
    empty = evaluate_response(PROMPTS_BY_ID["prompt_07"], "")
    assert empty.overall_score == 0.0 and empty.all_correct is False

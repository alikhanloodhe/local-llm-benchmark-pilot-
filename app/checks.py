"""Deterministic, per-prompt checks used to evaluate benchmark responses.

Every benchmark prompt carries a list of `Check`s. Each check returns:
- True  -> passed
- False -> failed
- None  -> not evaluated (e.g. code execution disabled); excluded from scores

Check kinds:
- "correctness": the response contains the objectively right answer
  (arithmetic result, gold label, extracted field value, code that passes
  unit tests).
- "constraint":  an explicit instruction in the prompt was obeyed (exact word
  count, number of bullets, JSON-only output, label-only answer, ...).
- "coverage":    the response mentions the content it must mention (keyword
  groups). This is weaker evidence than correctness and is reported
  separately so it can never inflate the correctness numbers.

All checks are case-insensitive unless stated otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Literal


CheckKind = Literal["correctness", "constraint", "coverage"]
CheckFn = Callable[[str], "bool | None"]

# Code-execution checks run model-generated Python in a subprocess with a
# timeout. Set to False (CLI: --no-code-exec) to skip them; they are then
# reported as "not evaluated" rather than failed.
CODE_EXECUTION_ENABLED = True
CODE_TIMEOUT_S = 30


@dataclass(frozen=True)
class Check:
    name: str
    kind: CheckKind
    fn: CheckFn
    description: str

    def __call__(self, response: str) -> bool | None:
        try:
            return self.fn(response)
        except Exception:  # noqa: BLE001 - a crashing check is a failed check
            return False


# ---------------------------------------------------------------------- #
# Text helpers
# ---------------------------------------------------------------------- #
_MARKDOWN_CHARS = re.compile(r"[*_`#>]")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", _MARKDOWN_CHARS.sub("", text)).strip().lower()


def words(text: str) -> list[str]:
    """Words as a human would count them (punctuation stripped)."""

    cleaned = _MARKDOWN_CHARS.sub("", text)
    return [token for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9'’.\-/:]*", cleaned)]


_FINAL_ANSWER = re.compile(r"final answer\s*[:\-–]\s*(.+)", re.IGNORECASE)


def final_answer_text(text: str, tail_chars: int = 200) -> str:
    """The text of the last 'Final answer: ...' line, else the response tail."""

    matches = _FINAL_ANSWER.findall(text)
    if matches:
        return normalize(matches[-1])
    return normalize(text[-tail_chars:])


def has_final_answer_line(text: str) -> bool:
    return bool(_FINAL_ANSWER.search(text))


def sentences(text: str) -> list[str]:
    body = normalize(text)
    # Split on . ! ? followed by whitespace/end; ignores decimals like 3.2.
    parts = re.split(r"(?<=[.!?])\s+", body)
    return [part for part in parts if re.search(r"[a-z0-9]", part)]


def paragraphs(text: str) -> list[str]:
    return [block for block in re.split(r"\n\s*\n", text.strip()) if block.strip()]


_BULLET = re.compile(r"^\s*(?:[-*•‣▪]|•)\s+\S")
_NUMBERED = re.compile(r"^(\s*)(?:#+\s*)?(?:\*\*)?(?:step\s*)?(\d+)\s*[.):]", re.IGNORECASE)


def bullet_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if _BULLET.match(line)]


def top_level_numbers(text: str) -> list[int]:
    """Numbers that start top-level list items ('1.', '2)', '**Step 3:**')."""

    numbers: list[int] = []
    for line in text.splitlines():
        match = _NUMBERED.match(line)
        if match and len(match.group(1).expandtabs(4)) < 2:
            numbers.append(int(match.group(2)))
    return numbers


# ---------------------------------------------------------------------- #
# Generic check factories
# ---------------------------------------------------------------------- #
def contains_all(*groups: str | Sequence[str]) -> CheckFn:
    """Each group is a regex (or list of alternative regexes); all groups must match."""

    compiled = [
        [re.compile(p, re.IGNORECASE) for p in ([g] if isinstance(g, str) else g)] for g in groups
    ]

    def check(text: str) -> bool:
        body = normalize(text)
        return all(any(p.search(body) for p in group) for group in compiled)

    return check


def contains_none(*patterns: str) -> CheckFn:
    compiled = [re.compile(p, re.IGNORECASE) for p in patterns]

    def check(text: str) -> bool:
        body = normalize(text)
        return not any(p.search(body) for p in compiled)

    return check


def appear_in_order(*patterns: str) -> CheckFn:
    compiled = [re.compile(p, re.IGNORECASE) for p in patterns]

    def check(text: str) -> bool:
        body = normalize(text)
        position = -1
        for pattern in compiled:
            match = pattern.search(body, position + 1)
            if not match:
                return False
            position = match.start()
        return True

    return check


def final_answer(
    *,
    all_of: Sequence[str] = (),
    any_of: Sequence[str] = (),
    none_of: Sequence[str] = (),
) -> CheckFn:
    """Check the final answer (the 'Final answer:' line, else the last 200 chars)."""

    def check(text: str) -> bool:
        answer = final_answer_text(text)
        if any(re.search(p, answer, re.IGNORECASE) for p in none_of):
            return False
        if all_of and not all(re.search(p, answer, re.IGNORECASE) for p in all_of):
            return False
        if any_of and not any(re.search(p, answer, re.IGNORECASE) for p in any_of):
            return False
        return True

    return check


def word_count_at_most(limit: int) -> CheckFn:
    return lambda text: len(words(text)) <= limit


def exact_word_count(count: int) -> CheckFn:
    return lambda text: len(words(text)) == count


def exact_sentence_count(count: int) -> CheckFn:
    return lambda text: len(sentences(text)) == count


def exact_paragraph_count(count: int) -> CheckFn:
    return lambda text: len(paragraphs(text)) == count


def exact_bullet_count(count: int) -> CheckFn:
    return lambda text: len(bullet_lines(text)) == count


def exact_numbered_items(count: int) -> CheckFn:
    """Top-level numbered items are exactly 1..count (sub-items ignored)."""

    return lambda text: sorted(set(top_level_numbers(text))) == list(range(1, count + 1))


def single_line_comma_list(count: int, max_words_per_item: int = 8) -> CheckFn:
    def check(text: str) -> bool:
        body = text.strip()
        if "\n" in body:
            return False
        items = [item.strip(" .") for item in body.split(",")]
        return (
            len(items) == count
            and all(items)
            and all(len(words(item)) <= max_words_per_item for item in items)
        )

    return check


# ---------------------------------------------------------------------- #
# Classification
# ---------------------------------------------------------------------- #
def _labels_mentioned(text: str, labels: Sequence[str]) -> set[str]:
    body = normalize(text)
    found: set[str] = set()
    # Longest labels first so "low priority" is not also counted as "low".
    for label in sorted(labels, key=len, reverse=True):
        pattern = rf"\b{re.escape(label)}\b"
        if re.search(pattern, body):
            found.add(label)
            body = re.sub(pattern, " ", body)
    return found


def label_is(gold: str, labels: Sequence[str]) -> CheckFn:
    """Correct iff the gold label is the only allowed label mentioned."""

    return lambda text: _labels_mentioned(text, labels) == {gold}


def label_only(labels: Sequence[str]) -> CheckFn:
    """Constraint: the whole response is just one allowed label."""

    allowed = {label.lower() for label in labels}
    return lambda text: normalize(text).strip(" .\"'") in allowed


# ---------------------------------------------------------------------- #
# JSON
# ---------------------------------------------------------------------- #
_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n?(.*?)```", re.DOTALL)


def parse_json_lenient(text: str) -> Any:
    """Parse JSON allowing markdown fences / surrounding prose. Raises on failure."""

    body = text.strip()
    for candidate in [body, *_FENCE.findall(body)]:
        try:
            return json.loads(candidate.strip())
        except json.JSONDecodeError:
            continue
    start, end = body.find("{"), body.rfind("}")
    if start != -1 and end > start:
        return json.loads(body[start : end + 1])
    raise ValueError("no JSON object found")


def is_json_only(text: str) -> bool:
    """Constraint: the raw response is a JSON object and nothing else."""

    try:
        return isinstance(json.loads(text.strip()), dict)
    except json.JSONDecodeError:
        return False


def json_keys_exactly(*keys: str) -> CheckFn:
    expected = {key.lower() for key in keys}

    def check(text: str) -> bool:
        data = parse_json_lenient(text)
        return isinstance(data, dict) and {str(k).lower() for k in data} == expected

    return check


def _json_value(text: str, key: str) -> Any:
    data = parse_json_lenient(text)
    if not isinstance(data, dict):
        raise ValueError("not an object")
    lowered = {str(k).lower(): v for k, v in data.items()}
    return lowered[key.lower()]


def _as_number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("bool is not a number")
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"-?\d[\d,]*(?:\.\d+)?", str(value))
    if not match:
        raise ValueError(f"no number in {value!r}")
    return float(match.group(0).replace(",", ""))


def json_number_equals(key: str, expected: float) -> CheckFn:
    return lambda text: abs(_as_number(_json_value(text, key)) - expected) < 1e-9


def json_text_matches(key: str, pattern: str) -> CheckFn:
    return lambda text: bool(re.search(pattern, str(_json_value(text, key)), re.IGNORECASE))


# ---------------------------------------------------------------------- #
# Code execution
# ---------------------------------------------------------------------- #
_SKIP_FENCE_LANGS = {"bash", "sh", "shell", "console", "zsh", "text", "json", "output", "plaintext"}
_FENCE_WITH_LANG = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)


def extract_python_code(text: str) -> str:
    blocks = [
        body for lang, body in _FENCE_WITH_LANG.findall(text) if lang.lower() not in _SKIP_FENCE_LANGS
    ]
    candidates = ["\n\n".join(blocks)] + sorted(blocks, key=len, reverse=True) if blocks else [text]
    for candidate in candidates:
        try:
            compile(candidate, "<llm>", "exec")
            return candidate
        except SyntaxError:
            continue
    return candidates[0]


def _run_harness(code: str, harness: str) -> bool | None:
    """Run `harness` (which exec()s CODE) in a fresh interpreter; True on exit code 0."""

    if not CODE_EXECUTION_ENABLED:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "snippet.py").write_text(code, encoding="utf-8")
        (tmp_path / "harness.py").write_text(harness, encoding="utf-8")
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "harness.py"],
                cwd=tmp_path,
                capture_output=True,
                timeout=CODE_TIMEOUT_S,
                text=True,
            )
        except subprocess.TimeoutExpired:
            return False
        return completed.returncode == 0


_HARNESS_PREAMBLE = """
import pathlib
CODE = pathlib.Path("snippet.py").read_text(encoding="utf-8")
ns = {"__name__": "__llm_snippet__"}
"""


def python_function_passes(function_name: str, cases: Sequence[tuple[tuple[Any, ...], Any]]) -> CheckFn:
    """Correctness: the extracted function returns the expected value for every case."""

    def check(text: str) -> bool | None:
        code = extract_python_code(text)
        harness = (
            _HARNESS_PREAMBLE
            + f"""
exec(compile(CODE, "snippet.py", "exec"), ns)
fn = ns[{function_name!r}]
for args, expected in {list(cases)!r}:
    got = fn(*args)
    assert got == expected and type(got) is type(expected), (args, got, expected)
"""
        )
        return _run_harness(code, harness)

    return check


def fastapi_ping_works() -> CheckFn:
    """Correctness: the snippet defines a FastAPI app whose GET /ping returns {"status": "ok"}."""

    def check(text: str) -> bool | None:
        code = extract_python_code(text)
        harness = (
            _HARNESS_PREAMBLE
            + """
exec(compile(CODE, "snippet.py", "exec"), ns)
from fastapi import FastAPI
from fastapi.testclient import TestClient
apps = [v for v in ns.values() if isinstance(v, FastAPI)]
assert apps, "no FastAPI app defined"
response = TestClient(apps[0]).get("/ping")
assert response.status_code == 200, response.status_code
assert response.json() == {"status": "ok"}, response.json()
"""
        )
        return _run_harness(code, harness)

    return check


def pandas_groupby_mean_works() -> CheckFn:
    """Correctness: `result` equals df.groupby('model_name')['total_latency_s'].mean().

    A test DataFrame named `df` is injected. If the snippet builds its own
    `df`, the expected value is computed from that frame instead, so a
    correct snippet with example data still passes.
    """

    def check(text: str) -> bool | None:
        code = extract_python_code(text)
        harness = (
            _HARNESS_PREAMBLE
            + """
import pandas as pd
ns["pd"] = pd
ns["df"] = pd.DataFrame({
    "model_name": ["a", "a", "b", "b", "b"],
    "total_latency_s": [1.0, 3.0, 2.0, 4.0, 6.0],
    "prompt_id": ["p1", "p2", "p1", "p2", "p3"],
})
exec(compile(CODE, "snippet.py", "exec"), ns)
result = ns["result"]
expected = ns["df"].groupby("model_name")["total_latency_s"].mean()
if isinstance(result, pd.DataFrame):
    result = result.set_index("model_name")["total_latency_s"] if "model_name" in result.columns else result["total_latency_s"]
result = pd.Series(result).astype(float)
assert sorted(result.index.tolist()) == sorted(expected.index.tolist())
assert all(abs(result[k] - expected[k]) < 1e-9 for k in expected.index)
"""
        )
        return _run_harness(code, harness)

    return check

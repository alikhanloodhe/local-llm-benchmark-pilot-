"""Check-based evaluation of benchmark responses.

Replaces the v1 heuristic scorer, which started every response at 4/5, never
awarded 5, and never verified correctness (a wrong arithmetic answer scored
the same as a right one).

Each response is run through its prompt's checks (see `app/prompts.py`) and
gets pass rates per check kind:

- correctness_rate : share of correctness checks passed (verifiable answers)
- constraint_rate  : share of instruction/format checks passed
- coverage_rate    : share of key-content checks passed
- overall_score    : share of all evaluated checks passed (0-1)
- all_correct      : every correctness check passed (None if the prompt has none)

Checks that return None (not evaluated) are excluded from every denominator.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.prompts import BenchmarkPrompt


@dataclass(frozen=True)
class EvaluationResult:
    overall_score: float | None
    correctness_rate: float | None
    constraint_rate: float | None
    coverage_rate: float | None
    all_correct: bool | None
    checks_evaluated: int
    checks_passed: int
    failed_checks: list[str] = field(default_factory=list)
    check_results: dict[str, bool | None] = field(default_factory=dict)


def _rate(results: list[bool]) -> float | None:
    return sum(results) / len(results) if results else None


def evaluate_response(prompt: BenchmarkPrompt, response: str) -> EvaluationResult:
    by_kind: dict[str, list[bool]] = {"correctness": [], "constraint": [], "coverage": []}
    check_results: dict[str, bool | None] = {}
    failed: list[str] = []

    text = response or ""
    for check in prompt.checks:
        outcome = check(text) if text.strip() else False
        check_results[check.name] = outcome
        if outcome is None:
            continue
        by_kind[check.kind].append(bool(outcome))
        if not outcome:
            failed.append(check.name)

    evaluated = [result for results in by_kind.values() for result in results]
    correctness = by_kind["correctness"]
    return EvaluationResult(
        overall_score=_rate(evaluated),
        correctness_rate=_rate(correctness),
        constraint_rate=_rate(by_kind["constraint"]),
        coverage_rate=_rate(by_kind["coverage"]),
        all_correct=all(correctness) if correctness else None,
        checks_evaluated=len(evaluated),
        checks_passed=sum(evaluated),
        failed_checks=failed,
        check_results=check_results,
    )


def describe_checks(prompts: list[BenchmarkPrompt]) -> list[dict[str, str]]:
    """Flat table of every check, for the methodology appendix of reports."""

    return [
        {
            "prompt_id": prompt.prompt_id,
            "category": prompt.category,
            "check": check.name,
            "kind": check.kind,
            "description": check.description,
        }
        for prompt in prompts
        for check in prompt.checks
    ]

"""Output-quality helpers for model comparison phases."""

from __future__ import annotations


def basic_response_score(response: str) -> float:
    """Return a lightweight 0-1 score based on whether the output is usable.

    This is intentionally simple for Phase 1. Later phases can replace it with
    rubric-based scoring or a validated structured evaluator.
    """

    text = response.strip()
    if not text:
        return 0.0

    score = 0.4
    if len(text.split()) >= 30:
        score += 0.3
    if any(marker in text.lower() for marker in ("because", "for example", "means")):
        score += 0.2
    if text[-1] in ".!?":
        score += 0.1
    return min(score, 1.0)


def rubric_quality_score(*, prompt_category: str, prompt: str, response: str) -> tuple[int, str]:
    """Return a 1-5 review score with a short rubric note.

    This helper gives a consistent first-pass score for the Phase 5 review CSV.
    The report still treats the scores as review judgments over actual outputs,
    using the project rubric: correctness, instruction following, clarity,
    format reliability, and hallucination risk.
    """

    text = response.strip()
    if not text:
        return 1, "failed: empty response"

    lower_prompt = prompt.lower()
    lower_text = text.lower()
    words = text.split()

    score = 4
    notes: list[str] = []

    if prompt_category == "json_extraction":
        if text.startswith("{") and text.endswith("}"):
            notes.append("kept JSON-like format")
        else:
            score -= 1
            notes.append("did not return only a JSON object")
    elif prompt_category == "classification":
        expected_labels = _labels_from_prompt(lower_prompt)
        if expected_labels and any(label in lower_text for label in expected_labels):
            notes.append("selected an expected class")
        elif expected_labels:
            score -= 1
            notes.append("expected class label not obvious")
        if len(words) > 80:
            score -= 1
            notes.append("classification answer is overly long")
    elif prompt_category == "instruction_following":
        if "exactly four words" in lower_prompt and len(words) != 4:
            score -= 2
            notes.append("missed exact word-count instruction")
        elif "exactly three" in lower_prompt and text.count(",") < 2 and text.count("\n") < 2:
            score -= 1
            notes.append("may have missed exact three-item instruction")
        elif "no more than 70 words" in lower_prompt and len(words) > 70:
            score -= 1
            notes.append("exceeded requested word limit")
        else:
            notes.append("followed visible constraints")
    elif prompt_category == "coding":
        if "```" in text or "def " in text or "import " in text or "endpoint" in lower_text:
            notes.append("provided concrete coding guidance")
        else:
            score -= 1
            notes.append("coding response lacks concrete code or implementation detail")
    elif prompt_category == "reasoning":
        if any(marker in lower_text for marker in ("because", "therefore", "so", "by")):
            notes.append("shows reasoning steps")
        else:
            score -= 1
            notes.append("reasoning is thin")
    elif prompt_category == "summarization":
        if "bullet" in lower_prompt and not any(marker in text for marker in ("-", "*", "•")):
            score -= 1
            notes.append("missed requested bullet format")
        else:
            notes.append("summary is readable")
    else:
        notes.append("usable response")

    if len(words) < 3:
        score -= 1
        notes.append("too terse to be useful")
    if len(words) > 350:
        score -= 1
        notes.append("unnecessarily verbose")
    if any(marker in lower_text for marker in ("i don't know", "cannot answer", "as an ai")):
        score -= 1
        notes.append("contains avoidant or low-confidence phrasing")

    return max(1, min(5, score)), "; ".join(notes)


def _labels_from_prompt(prompt: str) -> list[str]:
    label_sets = [
        ["billing", "technical", "account", "other"],
        ["urgent", "normal", "low priority"],
        ["positive", "neutral", "negative"],
        ["good", "acceptable", "poor"],
    ]
    for labels in label_sets:
        if all(label in prompt for label in labels):
            return labels
    return []

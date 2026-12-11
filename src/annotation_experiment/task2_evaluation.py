"""Task 2 scoring: UAS, LS and LAS over eojeols, plus sentence exact match.

A response that fails format parsing (invalid JSON, wrong length, invalid head
or label) scores every eojeol of that sentence wrong. Its eojeols stay in the
denominator, so a format failure can never raise a score.
"""

from __future__ import annotations

from annotation_experiment.task2_prompt import parse_parse

SCORE_NAMES = ("uas", "ls", "las", "exact_match", "format_failure_rate")


def score_item(response: str, gold: list[tuple[int, str]]) -> dict[str, object]:
    """Score one sentence's raw response against its gold [(head, label)]."""
    if not gold:
        raise ValueError("gold must be nonempty")
    counts = {"n_words": len(gold), "head_correct": 0, "label_correct": 0,
              "both_correct": 0, "format_ok": False, "error": None}
    try:
        predicted = parse_parse(response, expected_words=len(gold))
    except ValueError as exc:
        # Format failure, including a length mismatch: every eojeol counts as wrong.
        counts["error"] = str(exc)
        return counts
    counts["format_ok"] = True
    # Compare each eojeol's predicted head and label with gold.
    for (pred_head, pred_label), (gold_head, gold_label) in zip(predicted, gold):
        head_ok = pred_head == gold_head
        label_ok = pred_label == gold_label
        counts["head_correct"] += head_ok
        counts["label_correct"] += label_ok
        counts["both_correct"] += head_ok and label_ok
    return counts


def aggregate(items: list[dict[str, object]]) -> dict[str, float | int]:
    """Micro-average item counts over eojeols; exact match and failures over sentences."""
    if not items:
        raise ValueError("No scored items")
    words = sum(int(item["n_words"]) for item in items)
    return {
        "n_items": len(items),
        "n_words": words,
        "uas": sum(int(item["head_correct"]) for item in items) / words,
        "ls": sum(int(item["label_correct"]) for item in items) / words,
        "las": sum(int(item["both_correct"]) for item in items) / words,
        "exact_match": sum(item["both_correct"] == item["n_words"] for item in items) / len(items),
        "format_failure_rate": sum(not item["format_ok"] for item in items) / len(items),
    }

"""Task 3 (named entities) scoring: entity-level micro precision, recall and F1.

An entity counts as correct only when its character span and fine label both match
gold exactly. Secondary scores relax one part at a time:
    span_f1    span only (boundary detection, label ignored)
    coarse_f1  span and coarse class (PS, OG, LC, ...; AFA_/AFW_ -> AF, OGG_ -> OG, ...)
Exact match is per sentence (prediction set == gold set, including empty gold).

A format failure (invalid JSON, bad shape, bad eojeol number, empty text) scores as an
empty prediction: its gold entities stay in the recall denominator, so a format failure
never raises a score. Wrong predictions that are well formed stay in the prediction
count as false positives:
    unaligned      text not found where the mention says
    invalid_label  label outside the 150-label inventory; its span can still count for
                   span_f1, never for f1 or coarse_f1
Duplicated predictions count once per copy.
"""

from __future__ import annotations

from collections import Counter

from annotation_experiment.task3_prompt import COARSE, LABELS, Span, align_mention, parse_mentions

COUNT_KEYS = ("n_gold", "n_pred", "correct", "span_correct", "coarse_correct", "unaligned", "invalid_label")
SCORE_NAMES = ("precision", "recall", "f1", "span_f1", "coarse_f1", "exact_match", "format_failure_rate",
               "invalid_label_rate")


def predicted_spans(response: str, eojeols: list[str]) -> tuple[list[Span | None], str | None]:
    """Aligned spans of a response (None = unaligned mention), or ([], error) on a format failure."""
    try:
        mentions = parse_mentions(response, len(eojeols))
    except ValueError as exc:
        return [], str(exc)
    return [align_mention(eojeols, mention) for mention in mentions], None


def _matches(predicted: list[tuple], gold: list[tuple]) -> int:
    """Multiset intersection size: each gold entity can match one prediction at most."""
    return sum((Counter(predicted) & Counter(gold)).values())


def score_item(response: str, gold: list[Span], eojeols: list[str]) -> dict[str, object]:
    """Score one sentence's raw response against its gold [(begin, end, label)]."""
    spans, error = predicted_spans(response or "", eojeols)
    aligned = [span for span in spans if span is not None]
    gold = [tuple(span) for span in gold]
    exact = error is None and len(spans) == len(aligned) and Counter(aligned) == Counter(gold)
    return {
        "n_gold": len(gold),
        "n_pred": len(spans),
        "correct": _matches(aligned, gold),
        "span_correct": _matches([(b, e) for b, e, _ in aligned], [(b, e) for b, e, _ in gold]),
        # 목록 밖 라벨은 대분류가 없으므로(None) 대분류 일치에도 들지 않는다.
        "coarse_correct": _matches([(b, e, COARSE.get(l)) for b, e, l in aligned if l in LABELS],
                                   [(b, e, COARSE[l]) for b, e, l in gold]),
        "unaligned": len(spans) - len(aligned),
        "invalid_label": sum(span is not None and span[2] not in LABELS for span in spans),
        "exact": exact,
        "format_ok": error is None,
        "error": error,
    }


def _f1(correct: int, n_pred: int, n_gold: int) -> float:
    """F1 = 2·correct / (pred + gold); 1.0 when both are empty."""
    return 2 * correct / (n_pred + n_gold) if n_pred + n_gold else 1.0


def aggregate(items: list[dict[str, object]]) -> dict[str, float | int]:
    """Micro-average entity counts over items; exact match and format failures over sentences."""
    if not items:
        raise ValueError("No scored items")
    totals = {key: sum(int(item.get(key, 0)) for item in items) for key in COUNT_KEYS}
    return {
        "n_items": len(items),
        **totals,
        "precision": totals["correct"] / totals["n_pred"] if totals["n_pred"] else 0.0,
        "recall": totals["correct"] / totals["n_gold"] if totals["n_gold"] else 0.0,
        "f1": _f1(totals["correct"], totals["n_pred"], totals["n_gold"]),
        "span_f1": _f1(totals["span_correct"], totals["n_pred"], totals["n_gold"]),
        "coarse_f1": _f1(totals["coarse_correct"], totals["n_pred"], totals["n_gold"]),
        "exact_match": sum(bool(item["exact"]) for item in items) / len(items),
        "format_failure_rate": sum(not item["format_ok"] for item in items) / len(items),
        # 예측 개체 가운데 목록 밖 라벨의 비율(형식 실패가 아닌 오답의 한 종류).
        "invalid_label_rate": totals["invalid_label"] / totals["n_pred"] if totals["n_pred"] else 0.0,
    }

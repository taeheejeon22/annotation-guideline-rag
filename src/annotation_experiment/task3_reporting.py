"""Task 3 (named entities) result export: item CSVs, per-label errors, cumulative table, bootstrap CIs.

Every CSV is derived from the append-only run logs and can be rebuilt at any time
(scripts/run_task3.py --stage export). The cumulative table results/task3_results.csv has
one row per experiment x model x split x condition (one attempt per item, no retry);
re-exporting replaces those rows instead of appending duplicates.
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

from annotation_experiment import task3_evaluation as evaluation
from annotation_experiment.task1_morphology_v2 import read_jsonl
from annotation_experiment.task3_prompt import COARSE, mention_of_span

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
RESULTS_CSV = RESULTS_DIR / "task3_results.csv"
RESULTS_XLSX = RESULTS_DIR / "task3_results.xlsx"
METRICS = ("f1", "precision", "recall", "span_f1", "coarse_f1", "exact_match", "format_failure_rate",
           "invalid_label_rate")
KEY_COLUMNS = ("experiment", "model_key", "split", "condition")
SUMMARY_COLUMNS = (*KEY_COLUMNS, *METRICS, "n_items", "n_gold", "n_pred", "correct", "unaligned", "invalid_label",
                   "complete", "model_id", "revision", "git_commit", "created_at")


def write_csv(path: Path, rows: Iterable[dict[str, Any]], columns: Sequence[str]) -> Path:
    """Write UTF-8-SIG CSV (opens cleanly in Excel)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8-SIG CSV; empty list when it does not exist yet."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def render_spans(eojeols: list[str], spans: Iterable[tuple]) -> str:
    """Human-readable 'text/LABEL' list of spans for CSV cells."""
    return " | ".join(f"{mention_of_span(eojeols, tuple(s))[1]}/{s[2]}" for s in sorted(spans))


def item_rows(events: dict[str, dict], gold: dict[str, list], eojeols: dict[str, list[str]],
              key: str = "analysis") -> list[dict[str, Any]]:
    """One CSV row per item: sentence, gold, prediction, counts, status."""
    rows = []
    # 문항마다 예측을 다시 채점해 사람이 볼 열을 만든다.
    for item_id, event in events.items():
        words = eojeols[item_id]
        spans, error = evaluation.predicted_spans(event.get(key) or "", words)
        counts = evaluation.score_item(event.get(key) or "", gold[item_id], words)
        rows.append({"item_id": item_id, "sentence": " ".join(words),
                     "gold": render_spans(words, gold[item_id]),
                     "pred": render_spans(words, [s for s in spans if s is not None]),
                     "unaligned": counts["unaligned"], "invalid_label": counts["invalid_label"], "n_gold": counts["n_gold"], "n_pred": counts["n_pred"],
                     "correct": counts["correct"], "exact": counts["exact"],
                     "status": event.get("status"),
                     "error": error or "", "evidence_sections": " ".join(event.get("evidence_sections") or [])})
    return rows


def label_errors(events: dict[str, dict], gold: dict[str, list], eojeols: dict[str, list[str]],
                 key: str = "analysis") -> list[dict[str, Any]]:
    """Per fine label: gold count, recall, predicted count, precision, and the most common confusion."""
    n_gold, n_pred, correct, confusion = Counter(), Counter(), Counter(), {}
    # 같은 범위를 다른 라벨로 단 경우를 혼동으로 센다.
    for item_id, event in events.items():
        spans, _ = evaluation.predicted_spans(event.get(key) or "", eojeols[item_id])
        predicted = [s for s in spans if s is not None]
        gold_set = Counter(tuple(s) for s in gold[item_id])
        by_range = {(b, e): l for b, e, l in predicted}
        for b, e, label in gold_set.elements():
            n_gold[label] += 1
            other = by_range.get((b, e))
            if other == label:
                correct[label] += 1
            elif other is not None:
                confusion.setdefault(label, Counter())[other] += 1
        for b, e, label in predicted:
            n_pred[label] += 1
    rows = []
    for label in sorted(set(n_gold) | set(n_pred), key=lambda l: (-n_gold[l], l)):
        top = confusion.get(label, Counter()).most_common(1)
        rows.append({"label": label, "coarse": COARSE.get(label, "(invalid)"), "n_gold": n_gold[label], "n_pred": n_pred[label],
                     "correct": correct[label],
                     "recall": round(correct[label] / n_gold[label], 4) if n_gold[label] else "",
                     "precision": round(correct[label] / n_pred[label], 4) if n_pred[label] else "",
                     "top_confusion": top[0][0] if top else "", "top_confusion_count": top[0][1] if top else 0})
    return rows


def upsert_results(rows: list[dict[str, Any]]) -> Path:
    """Replace this export's rows in results/task3_results.csv and mirror it to xlsx."""
    keys = {tuple(str(row[k]) for k in KEY_COLUMNS) for row in rows}
    kept = [old for old in read_csv(RESULTS_CSV) if tuple(old[k] for k in KEY_COLUMNS) not in keys]
    merged = kept + rows
    write_csv(RESULTS_CSV, merged, SUMMARY_COLUMNS)
    try:
        import pandas as pd
        pd.DataFrame(merged, columns=list(SUMMARY_COLUMNS)).to_excel(RESULTS_XLSX, index=False)
    except ImportError:  # openpyxl/pandas가 없으면 CSV만 남긴다
        pass
    return RESULTS_CSV


def boot_f1(a: dict[str, dict], b: dict[str, dict], draws: int = 2000, seed: int = 0,
            correct_key: str = "correct") -> tuple[float, float, float]:
    """Paired bootstrap of the micro-F1 difference b - a over items: (point, 2.5%, 97.5%) in %p.

    F1 is recomputed from summed counts of each resample (2*correct / (pred + gold)), so
    sentences with many entities weigh as much as they do in the point estimate.
    correct_key "span_correct" gives span F1 (boundaries only), as in task3_evaluation.aggregate.
    """
    ids = sorted(a)
    assert ids == sorted(b), "paired bootstrap needs the same items"
    rng = random.Random(seed)

    def f1(counts: dict[str, dict], sample: list[str]) -> float:
        total = sum(counts[i]["n_pred"] + counts[i]["n_gold"] for i in sample)
        return 2 * sum(counts[i][correct_key] for i in sample) / total if total else 1.0

    point = f1(b, ids) - f1(a, ids)
    # 문항을 복원 추출해 차이를 다시 계산한다.
    samples = sorted(f1(b, s) - f1(a, s) for s in ([ids[rng.randrange(len(ids))] for _ in ids] for _ in range(draws)))
    low, high = samples[int(0.025 * draws)], samples[int(0.975 * draws) - 1]
    return round(point * 100, 2), round(low * 100, 2), round(high * 100, 2)


def item_counts(events: dict[str, dict], gold: dict[str, list], eojeols: dict[str, list[str]],
                key: str = "analysis") -> dict[str, dict]:
    """item_id -> score_item counts, for the bootstrap."""
    return {i: evaluation.score_item(e.get(key) or "", gold[i], eojeols[i]) for i, e in events.items()}


def load_eojeols(data_dir: Path, split: str) -> dict[str, list[str]]:
    """item_id -> eojeols of one split."""
    return {r["item_id"]: r["input"]["eojeols"] for r in read_jsonl(data_dir / f"inputs_{split}.jsonl")}

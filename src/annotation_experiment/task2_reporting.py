"""Task 2 result export: item CSV, per-label error table, cumulative results table.

Everything here is derived from the append-only run logs and frozen gold and can
be regenerated at any time. The cumulative table is results/task2_results.csv
(mirrored to .xlsx when openpyxl is installed), one row per experiment/model/condition.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

from annotation_experiment.task1_reporting_v2 import (
    CONDITION_ORDER,
    MODEL_ORDER,
    _last_error,
    _last_usage,
    _total_latency,
    read_csv,
    summary_sort_key,
    utc_now,
    write_csv,
)
from annotation_experiment.task2_evaluation import aggregate, score_item
from annotation_experiment.task2_prompt import serialize_parse

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
RESULTS_CSV = RESULTS_DIR / "task2_results.csv"
RESULTS_XLSX = RESULTS_DIR / "task2_results.xlsx"

SCORE_NAMES = ("uas", "ls", "las", "exact_match")

ITEM_COLUMNS = (
    "item_id", "model_key", "model_id", "condition", "domain",
    "status", "truncated", "sentence", "n_words", "gold", "pred_answer", "pred_raw",
    "head_correct", "label_correct", "both_correct", "uas", "ls", "las", "exact_match",
    "n_attempts", "prompt_tokens", "completion_tokens", "latency_seconds",
    "item_seconds", "error", "started_at",
)

LABEL_COLUMNS = (
    "gold_label", "n_words", "head_accuracy", "label_accuracy", "las",
    "top_wrong_label", "top_wrong_count",
)

SUMMARY_COLUMNS = (
    "created_at", "experiment", "model_key", "model_id", "revision", "condition", "domain",
    "n_items", "n_words", "n_format_failure", "n_truncated", *SCORE_NAMES,
    "max_length", "max_new_tokens", "do_sample", "format_retries",
    "total_latency_seconds", "mean_item_seconds", "git_commit", "note",
)
SUMMARY_KEY = ("experiment", "model_key", "condition")


def build_item_rows(*, records: Iterable[dict[str, Any]], gold_by_id: dict[str, list[tuple[int, str]]],
                    sentences_by_id: dict[str, str], domain: str,
                    max_new_tokens: int) -> list[dict[str, Any]]:
    """Score every logged item against gold and flatten it into one CSV row."""
    rows = []
    # One terminal event per item; a failed item scores all of its eojeols wrong.
    for record in records:
        gold = gold_by_id[record["item_id"]]
        counts = score_item(record.get("analysis") or "", gold)
        attempts = record.get("attempts") or []
        usage = _last_usage(record)
        n_words = int(counts["n_words"])
        rows.append({
            "item_id": record["item_id"], "model_key": record["model_key"],
            "model_id": record["model_id"], "condition": record["condition"], "domain": domain,
            "status": record["status"],
            "truncated": bool(usage) and int(usage.get("completion_tokens", 0)) >= max_new_tokens,
            "sentence": sentences_by_id[record["item_id"]], "n_words": n_words,
            "gold": serialize_parse(gold),
            "pred_answer": (attempts[-1].get("answer") or "") if attempts else "",
            "pred_raw": (attempts[-1].get("raw_response") or "") if attempts else "",
            "head_correct": counts["head_correct"], "label_correct": counts["label_correct"],
            "both_correct": counts["both_correct"],
            "uas": counts["head_correct"] / n_words, "ls": counts["label_correct"] / n_words,
            "las": counts["both_correct"] / n_words,
            "exact_match": float(counts["both_correct"] == n_words),
            "n_attempts": len(attempts), "prompt_tokens": usage.get("prompt_tokens", ""),
            "completion_tokens": usage.get("completion_tokens", ""),
            "latency_seconds": _total_latency(record), "item_seconds": record.get("item_seconds", ""),
            "error": _last_error(record), "started_at": record.get("started_at", ""),
            # Kept for summarize_item_rows; not a CSV column.
            "format_ok": counts["format_ok"],
        })
    return rows


def summarize_item_rows(item_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Micro-average UAS/LS/LAS over eojeols and count failures and truncations."""
    summary = aggregate([{"n_words": row["n_words"], "head_correct": row["head_correct"],
                          "label_correct": row["label_correct"], "both_correct": row["both_correct"],
                          "format_ok": row["format_ok"]} for row in item_rows])
    latencies = [float(row["latency_seconds"]) for row in item_rows if row["latency_seconds"] != ""]
    seconds = [float(row["item_seconds"]) for row in item_rows if row["item_seconds"] != ""]
    return {**summary,
            "n_format_failure": sum(not row["format_ok"] for row in item_rows),
            "n_truncated": sum(bool(row["truncated"]) for row in item_rows),
            "total_latency_seconds": round(sum(latencies), 3),
            "mean_item_seconds": round(sum(seconds) / len(seconds), 3) if seconds else ""}


def label_error_rows(item_rows: Sequence[dict[str, Any]],
                     gold_by_id: dict[str, list[tuple[int, str]]]) -> list[dict[str, Any]]:
    """Per-gold-label accuracy over format-valid items, with the most frequent wrong label."""
    import json
    stats: dict[str, Counter] = {}
    wrong: dict[str, Counter] = {}
    # Only parsed items have per-eojeol predictions; failures are already all-wrong in the summary.
    for row in item_rows:
        if not row["format_ok"]:
            continue
        predicted = json.loads(row["pred_answer"])
        for (gold_head, gold_label), (pred_head, pred_label) in zip(gold_by_id[row["item_id"]], predicted):
            counter = stats.setdefault(gold_label, Counter())
            counter["n"] += 1
            counter["head"] += pred_head == gold_head
            counter["label"] += pred_label == gold_label
            counter["both"] += pred_head == gold_head and pred_label == gold_label
            if pred_label != gold_label:
                wrong.setdefault(gold_label, Counter())[pred_label] += 1
    rows = []
    # Most frequent gold labels first, since they dominate the micro averages.
    for label, counter in sorted(stats.items(), key=lambda item: -item[1]["n"]):
        top = wrong.get(label, Counter()).most_common(1)
        rows.append({"gold_label": label, "n_words": counter["n"],
                     "head_accuracy": counter["head"] / counter["n"],
                     "label_accuracy": counter["label"] / counter["n"],
                     "las": counter["both"] / counter["n"],
                     "top_wrong_label": top[0][0] if top else "",
                     "top_wrong_count": top[0][1] if top else 0})
    return rows


def condition_dir(experiment: str) -> Path:
    """Per-experiment CSV output directory."""
    return RESULTS_DIR / "task2" / experiment


def _mirror_xlsx(rows: Sequence[dict[str, Any]]) -> Path | None:
    """Mirror the cumulative CSV to xlsx; skipped when openpyxl is missing."""
    try:
        from openpyxl import Workbook
    except ImportError:
        return None
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "task2"
    sheet.append(list(SUMMARY_COLUMNS))
    # Same column order as the CSV, one condition per row.
    for row in rows:
        sheet.append([row.get(column, "") for column in SUMMARY_COLUMNS])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    workbook.save(RESULTS_XLSX)
    return RESULTS_XLSX


def upsert_summary_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Insert or replace one (experiment, model, condition) row in the cumulative table."""
    key = tuple(str(row.get(name, "")) for name in SUMMARY_KEY)
    merged = [old for old in read_csv(RESULTS_CSV)
              if tuple(str(old.get(name, "")) for name in SUMMARY_KEY) != key]
    merged.append({column: row.get(column, "") for column in SUMMARY_COLUMNS})
    merged.sort(key=summary_sort_key)
    write_csv(RESULTS_CSV, merged, SUMMARY_COLUMNS)
    _mirror_xlsx(merged)
    return merged


def export_condition(*, experiment: str, model_key: str, condition: str,
                     item_rows: Sequence[dict[str, Any]], summary: dict[str, Any],
                     gold_by_id: dict[str, list[tuple[int, str]]],
                     provenance: dict[str, Any], quiet: bool = False) -> dict[str, Path]:
    """Write the item CSV, the per-label error CSV and one cumulative-table row."""
    directory = condition_dir(experiment)
    written = {
        "items": write_csv(directory / f"items_{model_key}_{condition}.csv", item_rows, ITEM_COLUMNS),
        "errors_label": write_csv(directory / f"errors_label_{model_key}_{condition}.csv",
                                  label_error_rows(item_rows, gold_by_id), LABEL_COLUMNS),
    }
    upsert_summary_row({"created_at": utc_now(), "experiment": experiment, "model_key": model_key,
                        "condition": condition, **provenance, **summary})
    written["results"] = RESULTS_CSV
    if not quiet:
        print(f"\n=== {model_key} {condition}: {summary['n_items']} items, {summary['n_words']} eojeols ===")
        # Percentages, one metric per line.
        for name in SCORE_NAMES:
            print(f"  {name:12s} {float(summary[name]) * 100:6.2f}%")
        print(f"  format failures {summary['n_format_failure']}, truncated {summary['n_truncated']}")
        for name, path in written.items():
            print(f"  {name}: {path}")
    return written


def export_pair(*, experiment: str, model_key: str, left_condition: str, right_condition: str,
                left_rows: Sequence[dict[str, Any]], right_rows: Sequence[dict[str, Any]]) -> Path:
    """Write one side-by-side item CSV for two completed conditions of one model."""
    right_by_id = {row["item_id"]: row for row in right_rows}
    rows = []
    # Pair on item_id; both conditions ran the same frozen test IDs.
    for left in left_rows:
        right = right_by_id[left["item_id"]]
        rows.append({"item_id": left["item_id"], "sentence": left["sentence"], "gold": left["gold"],
                     f"{left_condition}_pred": left["pred_answer"],
                     f"{right_condition}_pred": right["pred_answer"],
                     f"{left_condition}_las": left["las"], f"{right_condition}_las": right["las"],
                     "delta_las": right["las"] - left["las"],
                     "delta_uas": right["uas"] - left["uas"]})
    columns = ("item_id", "sentence", "gold", f"{left_condition}_pred", f"{right_condition}_pred",
               f"{left_condition}_las", f"{right_condition}_las", "delta_las", "delta_uas")
    name = (f"paired_{model_key}.csv" if (left_condition, right_condition) == ("vanilla", "sft")
            else f"paired_{model_key}_{left_condition}_vs_{right_condition}.csv")
    return write_csv(condition_dir(experiment) / name, rows, columns)


def load_items(experiment: str, model_key: str, condition: str):
    """Read an exported item CSV as a DataFrame (inspection helper)."""
    import pandas as pd
    return pd.read_csv(condition_dir(experiment) / f"items_{model_key}_{condition}.csv",
                       encoding="utf-8-sig")


def comparison_table():
    """Cumulative results with metrics as percentages, ordered condition -> model."""
    import pandas as pd
    if not RESULTS_CSV.exists():
        return pd.DataFrame(columns=list(SUMMARY_COLUMNS))
    table = pd.read_csv(RESULTS_CSV, encoding="utf-8-sig")
    order = sorted(range(len(table)), key=lambda i: summary_sort_key(table.iloc[i].to_dict()))
    view = table.iloc[order][["experiment", "model_key", "condition", "n_items", "n_words",
                              "n_format_failure", "n_truncated", *SCORE_NAMES]].copy()
    # Stored as 0-1 ratios; shown as percentages.
    for name in SCORE_NAMES:
        view[name] = (view[name].astype(float) * 100).round(2)
    return view.reset_index(drop=True)


def sample_predictions(frame, n: int = 5, only_errors: bool = True):
    """Gold next to prediction for a few items (inspection helper)."""
    if only_errors:
        frame = frame[frame["las"].astype(float) < 1.0]
    return frame[["item_id", "sentence", "gold", "pred_answer", "status", "uas", "las"]].head(n)


assert CONDITION_ORDER[:2] == ("vanilla", "sft") and MODEL_ORDER, "Task 1 ordering constants changed"

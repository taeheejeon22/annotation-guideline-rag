"""Append a frontier Batch run (Tasks 1-2) to results/task{1,2}_results.csv.

Rows use the same columns and metric definitions as the local runs:
condition "vanilla" = no guideline, "vanilla_rag" = guideline clauses injected (no SFT). Idempotent:
rows already present for this experiment are not written again. The overview table
results/frontier_summary.{csv,xlsx} is built by scripts/make_final_comparison.py.

Task 3 frontier runs are read directly by scripts/make_final_comparison.py and make_task3_comparison.py.

    PYTHONPATH=src python scripts/export_frontier_results.py                 # GPT-5.6 Sol
    PYTHONPATH=src python scripts/export_frontier_results.py --model=astra   # GPT-6 Astra
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment import task2_evaluation as eval2  # noqa: E402
from annotation_experiment.task1_engine_v2 import utc_now  # noqa: E402
from annotation_experiment.task1_morphology_v2 import parse_analysis, read_jsonl, score_words  # noqa: E402

RUN = ROOT / "runs" / "frontier_batch" / "gpt-5.6-sol-none-t0" / "test"
EXPERIMENT = "frontier-gpt-5.6-sol-none-t0-batch"
PLAN = {1: ("vanilla", "rag"), 2: ("vanilla", "rag")}
MODEL_KEY, MODEL_ID = "gpt-5.6-sol", "gpt-5.6-sol (OpenAI Batch API, reasoning none, temperature 0)"
DO_SAMPLE = "False (temperature 0)"
MAX_NEW = {1: 768, 2: 768}
# --model=astra: GPT-6 Astra Batch. 추론을 끌 수 없어 effort low, temperature는 API 기본값.
if "--model=astra" in sys.argv:
    RUN = ROOT / "runs" / "frontier_batch" / "gpt-6-astra-low" / "test"
    EXPERIMENT = "frontier-gpt-6-astra-low-batch"
    PLAN = {1: ("vanilla", "rag"), 2: ("vanilla", "rag")}
    MODEL_KEY, MODEL_ID = "gpt-6-astra", "gpt-6-astra (OpenAI Batch API, reasoning low, temperature API default)"
    DO_SAMPLE = "API default (reasoning low; temperature not settable)"
    MAX_NEW = {1: 8192, 2: 8192}
CONDITION = {"vanilla": "vanilla", "rag": "vanilla_rag"}
DATA = {1: ROOT / "data/task1/morphology-written-v3-json-eojeols", 2: ROOT / "data/task2/dependency-written-v1"}
RESULTS_CSV = {1: "results/task1_results.csv", 2: "results/task2_results.csv"}


def task1_row(events: dict, rows: list[dict], gold: dict) -> dict:
    """Task 1 metrics: word_* weighted by gold eojeols, the rest averaged over items (as task1_reporting_v2)."""
    names = ("word_seg_accuracy", "word_full_accuracy", "seg_strict", "full_strict", "seg_degree", "full_degree")
    totals, words = {k: 0.0 for k in names}, 0
    # 문항마다 채점한다. 형식 실패는 모든 지표 0.
    for r in rows:
        n = len(r["input"]["eojeols"])
        g = parse_analysis(json.dumps(gold[r["item_id"]]["analyses"], ensure_ascii=False), expected_words=n)
        a = events[r["item_id"]].get("analysis")
        s = score_words(g, parse_analysis(a, expected_words=n)) if a else {k: 0.0 for k in names}
        words += n
        for k in names:
            totals[k] += s[k] * (n if k.startswith("word_") else 1)
    return {k: totals[k] / (words if k.startswith("word_") else len(rows)) for k in names}


def main() -> None:
    summary = {(s["task"], s["condition"]): s for s in json.loads((RUN / "summary.json").read_text(encoding="utf-8"))}
    config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    for task in PLAN:
        path = ROOT / RESULTS_CSV[task]
        with path.open(encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            columns, existing = reader.fieldnames, list(reader)
        if any(r["experiment"] == EXPERIMENT for r in existing):
            print(f"task{task}: already exported")
            continue
        rows = read_jsonl(DATA[task] / "inputs_test.jsonl")
        gold = {r["item_id"]: r for r in read_jsonl(DATA[task] / "gold_test.jsonl")}
        new = []
        # 조건마다 로컬 실행과 같은 지표를 계산해 한 행으로 만든다.
        for cond in PLAN[task]:
            events = {e["item_id"]: e for e in read_jsonl(RUN / f"task{task}_{cond}_events.jsonl")}
            row = {c: "" for c in columns}
            row.update({"created_at": utc_now(), "experiment": EXPERIMENT, "model_key": MODEL_KEY, "model_id": MODEL_ID,
                        "revision": "API", "condition": CONDITION[cond], "domain": "written", "n_items": len(rows),
                        "n_format_failure": sum(e["status"] != "parsed" for e in events.values()), "n_truncated": 0,
                        "max_new_tokens": MAX_NEW[task], "do_sample": DO_SAMPLE, "format_retries": 0,
                        "git_commit": config.get("git_commit", ""),
                        "note": f"{RUN.relative_to(ROOT)}; cost ${summary[(task, cond)]['cost_usd']}"})
            if task == 1:
                row.update({k: round(v, 6) for k, v in task1_row(events, rows, gold).items()})
                row["n_shots"] = 0
            else:
                items = [eval2.score_item(events[r["item_id"]].get("analysis") or "",
                                          list(zip(gold[r["item_id"]]["heads"], gold[r["item_id"]]["labels"]))) for r in rows]
                agg = eval2.aggregate(items)
                row.update({"n_words": agg["n_words"], **{k: round(agg[k], 6) for k in ("uas", "ls", "las", "exact_match")}})
            new.append(row)
        with path.open("a", encoding="utf-8", newline="") as handle:
            csv.DictWriter(handle, fieldnames=columns).writerows(new)
        print(f"task{task}: appended {len(new)} rows -> {path}")


if __name__ == "__main__":
    main()

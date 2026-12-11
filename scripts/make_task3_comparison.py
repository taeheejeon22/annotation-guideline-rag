#!/usr/bin/env python3
"""Build results/task3_final_comparison.{csv,xlsx}: test scores of every Task 3 condition + paired bootstrap CIs.

One attempt per item (no format retry), as Tasks 1-2.

Sheets:
    요약             one row per metric, one column per model x condition (test, %)
    차이_부트스트랩   paired bootstrap 95% CI of the micro-F1 differences below, per model
Same design as scripts/make_final_comparison.py: resample the
test items with replacement 2,000 times (random.Random(0)), F1 recomputed from summed counts.
Missing runs are left blank, so the table can be built while the queue is still running.

    PYTHONPATH=src .venv/bin/python scripts/make_task3_comparison.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment import task3_engine as engine  # noqa: E402
from annotation_experiment import task3_evaluation as evaluation  # noqa: E402
from annotation_experiment import task3_reporting as reporting  # noqa: E402
from annotation_experiment.task1_morphology_v2 import read_jsonl  # noqa: E402
from annotation_experiment.task3_data import DATA_DIR  # noqa: E402

SPLIT = "test"
MODELS = {"gemma4_12b": "Gemma", "qwen38_27b": "Qwen"}
LABELS = {"vanilla": "vanilla", "vanilla_rag": "vanilla + RAG", "sft": "SFT", "sft_rag": "SFT + RAG",
          "raft": "RAFT (No-RAG)", "raft_rag": "RAFT + RAG"}
METRICS = [("개체 F1 (범위+세분류)", "f1"), ("정밀도", "precision"), ("재현율", "recall"),
           ("범위 F1", "span_f1"), ("대분류 F1", "coarse_f1"), ("문장 정확 일치", "exact_match"),
           ("형식 실패율", "format_failure_rate"),
           ("목록 밖 라벨 비율(예측 개체 중)", "invalid_label_rate")]
# (설명, 기준 조건, 비교 조건): 비교 − 기준.
COMPARISONS = [("SFT − vanilla", "vanilla", "sft"), ("vanilla + RAG − vanilla", "vanilla", "vanilla_rag"),
               ("SFT + RAG − SFT", "sft", "sft_rag"), ("RAFT + RAG − SFT", "sft", "raft_rag"),
               ("RAFT + RAG − RAFT (No-RAG)", "raft", "raft_rag")]
# 프론티어 모델은 버전까지 적는다.
# 키 -> (열 이름, Batch 결과 폴더). 6 Astra는 추론을 끌 수 없어 effort low로 돈 참고 칸.
FRONTIERS = {"sol": ("5.6 Sol", engine.RUN_DIR / "frontier" / "gpt-5.6-sol-none-t0" / SPLIT),
             "astra": ("6 Astra", engine.RUN_DIR / "frontier" / "gpt-6-astra-low" / SPLIT)}


def first_attempt_events() -> dict[tuple[str, str], dict[str, dict]]:
    """(model, condition) -> complete test events; incomplete runs are skipped."""
    n_items = len(read_jsonl(DATA_DIR / f"inputs_{SPLIT}.jsonl"))
    out = {}
    # 모델 × 조건마다 완료된 로그만 쓴다(진행 중인 run은 표에 넣지 않는다).
    for model in MODELS:
        for condition in LABELS:
            events = engine.condition_events(model, SPLIT, condition)
            if events and len(events) == n_items:
                out[(model, condition)] = events
    # 프론티어 모델 × 조건마다 Batch 결과를 읽는다.
    for key, (_, folder) in FRONTIERS.items():
        for condition in ("vanilla", "vanilla_rag"):
            path = folder / condition / f"{condition}_events.jsonl"
            if path.exists():
                out[(key, condition)] = {e["item_id"]: e for e in read_jsonl(path)}
    return out


def main() -> int:
    """Write the summary and bootstrap sheets."""
    gold = engine.load_gold(SPLIT)
    eojeols = reporting.load_eojeols(DATA_DIR, SPLIT)
    events = first_attempt_events()
    counts = {key: reporting.item_counts(ev, gold, eojeols) for key, ev in events.items()}
    scores = {key: evaluation.aggregate(list(c.values())) for key, c in counts.items()}
    rows = []
    # 지표마다 한 줄: 프론티어 모델마다 두 열, 모델별 여섯 열.
    for name, column in METRICS:
        row = {"지표": name}
        for key, (frontier_label, _) in FRONTIERS.items():
            for condition in ("vanilla", "vanilla_rag"):
                row[f"{frontier_label} {LABELS[condition]}"] = (round(scores[(key, condition)][column] * 100, 2)
                                                               if (key, condition) in scores else None)
        for model, label in MODELS.items():
            for condition, condition_label in LABELS.items():
                key = (model, condition)
                row[f"{label} {condition_label}"] = round(scores[key][column] * 100, 2) if key in scores else None
        rows.append(row)
    boot = []
    # 모델마다 정해 둔 비교의 F1 차이와 95% 구간.
    for model, label in MODELS.items():
        for name, base, other in COMPARISONS:
            if (model, base) in counts and (model, other) in counts:
                point, low, high = reporting.boot_f1(counts[(model, base)], counts[(model, other)])
                boot.append({"모델": label, "비교": name, "차이(%p)": point, "2.5%": low, "97.5%": high,
                             "유의(0 미포함)": not (low <= 0 <= high)})
    summary, bootstrap = pd.DataFrame(rows), pd.DataFrame(boot)
    out = ROOT / "results" / "task3_final_comparison.xlsx"
    with pd.ExcelWriter(out) as writer:
        summary.to_excel(writer, sheet_name="요약", index=False)
        bootstrap.to_excel(writer, sheet_name="차이_부트스트랩", index=False)
    summary.to_csv(ROOT / "results" / "task3_final_comparison.csv", index=False, encoding="utf-8-sig")
    bootstrap.to_csv(ROOT / "results" / "task3_final_bootstrap.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print(bootstrap.to_string(index=False))
    print(json.dumps({"runs_included": sorted(f"{m}:{c}" for m, c in events)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

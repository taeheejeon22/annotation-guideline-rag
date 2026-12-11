#!/usr/bin/env python3
"""CPU-only check on the prepared sample data (run by scripts/smoke_test.sh): prompts, parsing, scoring.

For every task, on the test split: build the Vanilla prompt (and the RAG prompt for Task 2 from its frozen
evidence), feed the gold annotation back as if it were the model's answer and check that it scores 100%,
then feed a cut-off answer and check that it is a format failure. No model is loaded.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment import task2_evaluation as e2  # noqa: E402
from annotation_experiment import task2_prompt as p2  # noqa: E402
from annotation_experiment import task3_evaluation as e3  # noqa: E402
from annotation_experiment import task3_prompt as p3  # noqa: E402
from annotation_experiment.task1_data_v3 import DATA_DIR as D1  # noqa: E402
from annotation_experiment.task1_engine_v2 import make_messages as make_messages1  # noqa: E402
from annotation_experiment.task1_morphology_v2 import parse_analysis, read_jsonl, score_words  # noqa: E402
from annotation_experiment.task2_data import DATA_DIR as D2  # noqa: E402
from annotation_experiment.task3_data import DATA_DIR as D3  # noqa: E402


def pairs(data_dir: Path) -> list[tuple[dict, dict]]:
    """(input record, gold record) of the test split."""
    gold = {g["item_id"]: g for g in read_jsonl(data_dir / "gold_test.jsonl")}
    return [(row, gold[row["item_id"]]) for row in read_jsonl(data_dir / "inputs_test.jsonl")]


def show(title: str, messages: list[dict]) -> None:
    print(f"--- {title}: user message ---\n{messages[1]['content']}\n")


def task1() -> None:
    rows = pairs(D1)
    show("Task 1 vanilla", make_messages1(rows[0][0]["input"]["eojeols"]))
    full = words = 0.0
    for row, gold in rows:
        n = len(row["input"]["eojeols"])
        g = parse_analysis(json.dumps(gold["analyses"], ensure_ascii=False), expected_words=n)
        s = score_words(g, parse_analysis(json.dumps(gold["analyses"], ensure_ascii=False), expected_words=n))
        full, words = full + s["word_full_accuracy"] * n, words + n
    assert full == words, "gold answer must score 100%"
    try:
        parse_analysis(json.dumps(rows[0][1]["analyses"], ensure_ascii=False)[:-5], expected_words=n)
        raise AssertionError("a cut-off answer must be a format failure")
    except ValueError:
        pass
    print(f"Task 1: {len(rows)} test items, gold as answer -> word accuracy 100%, cut-off answer -> format failure")


def task2() -> None:
    rows = pairs(D2)
    evidence = {e["item_id"]: e for e in read_jsonl(ROOT / "runs/task2/evidence_sft/v3/evidence_test.jsonl")}
    first = rows[0][0]
    show("Task 2 vanilla + RAG", p2.make_messages(first["input"]["eojeols"], evidence[first["item_id"]]["evidence_text"]))
    items = [e2.score_item(p2.serialize_parse(list(zip(g["heads"], g["labels"]))), list(zip(g["heads"], g["labels"])))
             for _, g in rows]
    agg = e2.aggregate(items)
    assert agg["uas"] == agg["las"] == 1.0, agg
    bad = e2.score_item("[[2, \"NP_SBJ\"]", list(zip(rows[0][1]["heads"], rows[0][1]["labels"])))
    assert not bad["format_ok"], bad
    print(f"Task 2: {len(rows)} test items, gold as answer -> UAS/LAS 100%, cut-off answer -> format failure")


def task3() -> None:
    rows = pairs(D3)
    show("Task 3 vanilla", p3.make_messages(rows[0][0]["input"]["eojeols"]))
    items = []
    for row, gold in rows:
        eojeols = row["input"]["eojeols"]
        spans = [tuple(s) for s in gold["entities"]]
        items.append(e3.score_item(p3.serialize_mentions(eojeols, spans), spans, eojeols))
    agg = e3.aggregate(items)
    assert agg["f1"] == 1.0, agg
    bad = e3.score_item("[[1, \"민수\"", [tuple(s) for s in rows[0][1]["entities"]], rows[0][0]["input"]["eojeols"])
    assert not bad["format_ok"], bad
    print(f"Task 3: {len(rows)} test items, gold as answer -> entity F1 100%, cut-off answer -> format failure")


if __name__ == "__main__":
    task1()
    task2()
    task3()
    print("smoke check passed")

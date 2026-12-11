#!/usr/bin/env python3
"""Count first-attempt format failures by cause for every task × model × condition (test, 1,250 items).

Writes results/format_failure_breakdown.csv. One row per task/model/condition; the causes are exclusive,
assigned in this order:
    truncated            the completion used the whole max_new_tokens budget (the parser error is a symptom)
    empty_answer         no answer text / not a nonempty JSON array
    json_parse           the answer is not valid JSON
    length_mismatch      the array length differs from the number of input eojeols (Tasks 1-2)
    invalid_head_self    Task 2: an eojeol names itself as its head
    invalid_head_range   Task 2: head is 0, < -1, > the array length or not an integer
    invalid_label        Task 2 label outside the tag list; Task 3 empty label
    malformed_element    Task 2 element not [head, label]; Task 3 mention not [start, text, label] / bad start / empty text
    invalid_morph_token  Task 1: a token is not "form/TAG" (TAG = 1-3 capitals; the tag list is not checked)
    transport            OSError / TimeoutError / RuntimeError while generating
    other                anything else (listed in the example column)
Gold is not read. 5.6 Sol and 6 Astra vanilla / vanilla_rag rows follow the local rows (truncated = output
tokens incl. reasoning >= the run's max_output_tokens). Sources: the vanilla logs, the Vanilla + RAG run
(run_vanilla_rag_frozen.py), sftfix-e3 (SFT, SFT + RAG), esftfix-* (RAFT, RAFT + RAG), Task 3 runs/task3/task3-ner-written-v1.

    PYTHONPATH=src python scripts/make_format_failure_breakdown.py
"""

from __future__ import annotations

import ast
import collections
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "format_failure_breakdown.csv"
MODELS = ("gemma4_12b", "qwen38_27b")
MAX_NEW_TOKENS = {1: 768, 2: 768, 3: 1536}
CAUSES = ("truncated", "empty_answer", "json_parse", "length_mismatch", "invalid_head_self", "invalid_head_range",
          "invalid_label", "malformed_element", "invalid_morph_token", "transport", "other")
MAIN = {1: ROOT / "runs/task1/2026-09-28/task1-morphology-written-v4-minprompt/logs",
        2: ROOT / "runs/task2/2026-09-28/task2-dependency-written-v2-minprompt/logs"}
VRAG = {1: ROOT / "runs/task1/2026-10-26/task1-morphology-written-v4-minprompt-vrag-ev4/logs",
        2: ROOT / "runs/task2/2026-10-26/task2-dependency-written-v2-minprompt-vrag-ev3/logs"}
RAFT = {1: "esftfix-v4-e3", 2: "esftfix-v3-e3"}
TASK3 = ROOT / "runs/task3/task3-ner-written-v1"
# 프론티어(OpenAI Batch, 문항당 한 번). Task 1·2는 runs/frontier_batch, Task 3(개체명)은 TASK3/frontier.
# 5.6 Sol의 Task 1 vanilla_rag는 v4 증거 실행(test_t1v4 폴더가 있으면 그것, 없으면 test).
FRONTIER = {"gpt-5.6-sol": "gpt-5.6-sol-none-t0", "gpt-6-astra": "gpt-6-astra-low"}


def jsonl(path: Path) -> list[dict]:
    """Read one JSON object per line."""
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def as_dict(value) -> dict:
    """Usage is stored as a dict in some logs and as its repr string in others."""
    if isinstance(value, dict):
        return value
    return ast.literal_eval(value) if isinstance(value, str) and value.startswith("{") else {}


def first_attempts(task: int, model: str, condition: str) -> tuple[list[dict], str] | None:
    """First attempt of every item as {error, answer, usage}; None when that run does not exist."""
    # vanilla 엔진(이벤트 안에 attempts 목록)과 SFT·RAFT 스크립트(attempt 파일)의 형식이 다르다.
    if task in (1, 2) and condition in ("vanilla", "vanilla_rag"):
        folder = {"vanilla": MAIN, "vanilla_rag": VRAG}[condition][task]
        path = folder / f"{model}_{condition}.jsonl"
        if not path.exists():
            return None
        return [event["attempts"][0] for event in jsonl(path)], str(path.relative_to(ROOT))
    if task in (1, 2):
        run = "sftfix-e3" if condition.startswith("sft") else RAFT[task]
        file = {"sft": "sft", "sft_rag": "sft_rag", "raft": "esft", "raft_rag": "esft_rag"}[condition]
        path = ROOT / f"runs/task{task}/evidence_sft/{run}/{model}/test/{file}_attempts.jsonl"
        rows = [a for a in jsonl(path) if str(a["attempt"]) == "1"]
    else:
        path = TASK3 / model / "test" / f"{condition}_attempts.jsonl"
        if not path.exists():
            return None
        # 이어 돌리기로 같은 문항의 첫 시도가 두 번 남았으면 마지막 것을 쓴다(이벤트와 같은 기준).
        rows = list({a["item_id"]: a for a in jsonl(path) if str(a["attempt_index"]) == "0"}.values())
    return rows, str(path.relative_to(ROOT))


def frontier_attempts(task: int, model: str, condition: str) -> tuple[list[dict], str, int] | None:
    """Single attempt of every item of one frontier run as {error, usage}, its source, and its max_output_tokens."""
    folder = FRONTIER[model]
    if task == 3:
        run = TASK3 / "frontier" / folder / "test" / condition
        path = run / f"{condition}_events.jsonl"
    else:
        # 5.6 Sol Task 1 vanilla_rag: v4 증거 실행 폴더.
        sub = ("test_t1v4" if (task, condition) == (1, "vanilla_rag") and model == "gpt-5.6-sol"
               and (ROOT / "runs/frontier_batch" / folder / "test_t1v4").exists() else "test")
        run = ROOT / "runs/frontier_batch" / folder / sub
        path = run / f"task{task}_{'vanilla' if condition == 'vanilla' else 'rag'}_events.jsonl"
    if not path.exists():
        return None
    limit = json.loads((run / "config.json").read_text(encoding="utf-8"))["max_output_tokens"]
    limit = int(limit[str(task)] if isinstance(limit, dict) else limit)
    # 출력 토큰 수(추론 토큰 포함)를 로컬 로그와 같은 completion_tokens 이름으로 옮긴다.
    rows = [{"error": e.get("error"), "usage": {"completion_tokens": (e.get("usage") or {}).get("output_tokens", 0)}}
            for e in jsonl(path)]
    return rows, str(path.relative_to(ROOT)), limit


def classify(task: int, attempt: dict, limit: int | None = None) -> str | None:
    """Cause of one first-attempt failure, or None when the attempt parsed (limit: generation cap, default MAX_NEW_TOKENS)."""
    error = attempt.get("error")
    if error in (None, "None", ""):
        return None
    error = str(error)
    usage = as_dict(attempt.get("usage"))
    # 생성 한도를 다 쓴 실패는 파서 오류가 무엇이든 잘림으로 센다.
    if usage.get("completion_tokens", 0) >= (limit or MAX_NEW_TOKENS[task]):
        return "truncated"
    if error.startswith(("OSError", "TimeoutError", "RuntimeError")):
        return "transport"
    rules = (("Expected a nonempty JSON array", "empty_answer"), ("Expected a JSON array", "empty_answer"),
             ("Invalid JSON", "json_parse"), ("eojeol analyses, found", "length_mismatch"),
             ("eojeol parses, found", "length_mismatch"), ("invalid label", "invalid_label"),
             ("label must be a nonempty string", "invalid_label"), ("expected [head, label]", "malformed_element"),
             ("Mention", "malformed_element"), ("Invalid morphology token", "invalid_morph_token"),
             ("Each eojeol analysis must be a nonempty string", "invalid_morph_token"))
    match = re.search(r"Eojeol (\d+): invalid head (-?\d+)", error)
    if match:
        return "invalid_head_self" if match[1] == match[2] else "invalid_head_range"
    if "invalid head" in error:
        return "invalid_head_range"
    # 위 규칙을 차례로 맞춰 본다.
    for needle, cause in rules:
        if needle in error:
            return cause
    return "other"


def main() -> None:
    """Build one row per task × model × condition and write the CSV."""
    plan = [(1, c) for c in ("vanilla", "vanilla_rag", "sft", "sft_rag", "raft", "raft_rag")]
    plan += [(2, c) for c in ("vanilla", "vanilla_rag", "sft", "sft_rag", "raft", "raft_rag")]
    plan += [(3, c) for c in ("vanilla", "vanilla_rag", "sft", "sft_rag", "raft", "raft_rag")]
    # 프론티어 행은 로컬 행 뒤에 붙인다.
    frontier_plan = [(t, c, m) for m in FRONTIER for t in (1, 2, 3) for c in ("vanilla", "vanilla_rag")]
    jobs = [(t, c, m) for t, c in plan for m in MODELS] + frontier_plan
    rows = []
    # 과업·조건·모델마다 첫 시도를 분류한다.
    for task, condition, model in jobs:
        if model in FRONTIER:
            loaded = frontier_attempts(task, model, condition)
        else:
            local = first_attempts(task, model, condition)
            loaded = local and (*local, None)  # 로컬은 MAX_NEW_TOKENS 기준
        if loaded is None:
            print(f"skip task{task} {model} {condition}: no log yet")
            continue
        attempts, source, limit = loaded
        counts, examples = collections.Counter(), {}
        for attempt in attempts:
            cause = classify(task, attempt, limit)
            if cause:
                counts[cause] += 1
                examples.setdefault(cause, str(attempt.get("error"))[:80])
        rows.append({"task": task, "model": model, "condition": condition, "n_items": len(attempts),
                     "n_format_failure": sum(counts.values()), **{c: counts[c] for c in CAUSES},
                     "examples": " | ".join(f"{c}: {e}" for c, e in examples.items()), "source": source})
    with OUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # 화면에는 예시·경로를 뺀 표만 보인다.
    for row in rows:
        print(row["task"], row["model"], row["condition"], row["n_items"], row["n_format_failure"],
              {c: row[c] for c in CAUSES if row[c]})
    print("->", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()

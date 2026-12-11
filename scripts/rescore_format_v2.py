#!/usr/bin/env python3
"""Rescore the first outputs (test, 1,250 items) under the format-failure rule used in the paper (format_v2).

No generation. The rule is in annotation_experiment.format_v2 (structure and tag lists are format
failures; wrong Task 2 heads and Task 3 starts are wrong units). Conditions: Gemma and Qwen vanilla,
vanilla + RAG, SFT, SFT + RAG, RAFT, RAFT + RAG; 5.6 Sol and 6 Astra vanilla, vanilla + RAG.
The first outputs come from the same logs as scripts/make_final_comparison.py and
scripts/make_format_failure_breakdown.py; the script asserts that, under the old rule, it reads the
same texts and pass/fail as those scripts' loaders. Run those two scripts and
scripts/make_task3_comparison.py first: their outputs are the old-rule reference columns.

Writes results/rescore_format_v2/ (existing result files are not touched):
    scores.csv             one row per task × model × condition: new-rule scores, old-rule scores (old_*)
    bootstrap.csv          the 86 rows of final_test_comparison.xlsx 차이_부트스트랩, same comparisons, order,
                           seeds (random.Random(0) per model, Task 3 seed 0 per comparison) and 2,000 draws,
                           recomputed under the new rule; 기존_* = the existing values
    task3_bootstrap.csv    the rows of task3_final_bootstrap.csv recomputed the same way
    format_failures.csv    one row per (task, model, condition, item) that fails the new rule, one 0/1 column per type
    changes.csv            per condition: format failures before/after, fail→pass, pass→fail, type counts
    rescore_format_v2.xlsx all of the above as sheets, plus 설명
Gold is read only for scoring.

    PYTHONPATH=src .venv/bin/python scripts/rescore_format_v2.py
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import make_final_comparison as mfc  # noqa: E402
import make_format_failure_breakdown as mfb  # noqa: E402
from annotation_experiment import format_v2 as fv2  # noqa: E402
from annotation_experiment import task2_evaluation as e2  # noqa: E402
from annotation_experiment import task3_engine as engine3  # noqa: E402
from annotation_experiment import task3_evaluation as e3  # noqa: E402
from annotation_experiment import task3_reporting as reporting3  # noqa: E402
from annotation_experiment.task1_morphology_v2 import parse_analysis  # noqa: E402
from annotation_experiment.task3_data import DATA_DIR as DATA_DIR3  # noqa: E402

OUT_DIR = ROOT / "results" / "rescore_format_v2"
LOCAL = {"gemma4_12b": "Gemma", "qwen38_27b": "Qwen"}
FRONTIER = {"gpt-5.6-sol": ("5.6 Sol", "gpt-5.6-sol-none-t0"), "gpt-6-astra": ("6 Astra", "gpt-6-astra-low")}
CONDITIONS = ("vanilla", "vanilla_rag", "sft", "sft_rag", "raft", "raft_rag")
CONDITION_NAMES = {"vanilla": "vanilla", "vanilla_rag": "vanilla + RAG", "sft": "SFT",
                   "sft_rag": "SFT + RAG", "raft": "RAFT (No-RAG)", "raft_rag": "RAFT + RAG"}
TYPE_NAMES = {1: {"truncated": "생성 한도 초과", "json_error": "JSON 형식 오류", "length_mismatch": "어절 수 불일치",
                  "element_format": "형태소·품사 형식 위배"},
              2: {"truncated": "생성 한도 초과", "json_error": "JSON 형식 오류", "length_mismatch": "어절 수 불일치",
                  "element_format": "번호·태그 형식 위배"},
              3: {"truncated": "생성 한도 초과", "json_error": "JSON 형식 오류", "element_format": "번호·태그 형식 위배"}}

# 채점용 입력 어절 수와 정답(과제별).
N1, G1, G2, W2 = mfc.N1, mfc.G1, mfc.G2, mfc.W2
GOLD1 = {i: parse_analysis(json.dumps(g, ensure_ascii=False), expected_words=N1[i]) for i, g in G1.items()}
N2 = {r["item_id"]: len(r["input"]["eojeols"]) for r in mfc.jsonl(mfc.DATA[2] / "inputs_test.jsonl")}
GOLD3 = engine3.load_gold("test")
EOJEOLS3 = reporting3.load_eojeols(DATA_DIR3, "test")
N_EOJEOLS = {1: N1, 2: N2, 3: {i: len(w) for i, w in EOJEOLS3.items()}}


# --- first outputs -------------------------------------------------------------------------------------------

def read_event_log(path: Path) -> dict[str, dict]:
    """Vanilla / Vanilla + RAG logs: one event per item with an attempts list."""
    out = {}
    # 문항마다 첫 시도의 답 텍스트, 생성 토큰 수, 그 run의 생성 한도, 이전 기준 통과 여부.
    for event in mfc.jsonl(path):
        first = event["attempts"][0]
        out[event["item_id"]] = {"text": first.get("answer"),
                                 "tokens": mfb.as_dict(first.get("usage")).get("completion_tokens", 0),
                                 "limit": int(event["decoding"]["max_new_tokens"]), "old_ok": not first.get("error")}
    return out


def read_attempt_log(path: Path, limit: int) -> dict[str, dict]:
    """Attempt files (evidence SFT: attempt == 1; Task 3: attempt_index == 0, the last copy wins on resume)."""
    out = {}
    # 첫 시도 줄만 쓴다. 같은 문항이 두 번 있으면 뒤의 것(이벤트와 같은 기준).
    for row in mfc.jsonl(path):
        if str(row.get("attempt", "")) != "1" and str(row.get("attempt_index", "")) != "0":
            continue
        out[row["item_id"]] = {"text": row.get("answer"),
                               "tokens": mfb.as_dict(row.get("usage")).get("completion_tokens", 0),
                               "limit": limit, "old_ok": not row.get("error")}
    return out


def read_frontier_log(path: Path) -> dict[str, dict]:
    """OpenAI Batch events (single attempt); the limit is the run's max_output_tokens, tokens include reasoning."""
    limit = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))["max_output_tokens"]
    out = {}
    # 문항마다 응답 텍스트(raw_answer)와 출력 토큰 수.
    for event in mfc.jsonl(path):
        task = event.get("task") or 3
        cap = int(limit[str(task)] if isinstance(limit, dict) else limit)
        out[event["item_id"]] = {"text": event.get("raw_answer"),
                                 "tokens": (event.get("usage") or {}).get("output_tokens", 0),
                                 "limit": cap, "old_ok": event["status"] == "parsed"}
    return out


def source(task: int, model: str, condition: str) -> Path:
    """Log file holding the first outputs of one task × model × condition."""
    if model in FRONTIER:
        folder = FRONTIER[model][1]
        if task == 3:
            return mfb.TASK3 / "frontier" / folder / "test" / condition / f"{condition}_events.jsonl"
        sub = mfc.frontier_t1_rag(folder) if (task, condition) == (1, "vanilla_rag") else f"{folder}/test"
        return ROOT / "runs/frontier_batch" / sub / f"task{task}_{'vanilla' if condition == 'vanilla' else 'rag'}_events.jsonl"
    if task == 3:
        return mfb.TASK3 / model / "test" / f"{condition}_attempts.jsonl"
    if condition in ("vanilla", "vanilla_rag"):
        return {"vanilla": mfc.MAIN_LOG, "vanilla_rag": mfc.VRAG_LOG}[condition][task] / f"{model}_{condition}.jsonl"
    run = "sftfix-e3" if condition.startswith("sft") else mfc.ESFT[task]
    name = {"sft": "sft", "sft_rag": "sft_rag", "raft": "esft", "raft_rag": "esft_rag"}[condition]
    return ROOT / f"runs/task{task}/evidence_sft/{run}/{model}/test/{name}_attempts.jsonl"


CACHE: dict[Path, dict[str, dict]] = {}


def judged(task: int, path: Path) -> dict[str, dict]:
    """item_id → first output + new-rule flags and parsed answer (None on a format failure); cached per file."""
    if path in CACHE:
        return CACHE[path]
    name = path.name
    if "frontier" in str(path):
        items = read_frontier_log(path)
    elif name.endswith("_attempts.jsonl"):
        items = read_attempt_log(path, mfb.MAX_NEW_TOKENS[task] if task != 3 else int(json.loads(
            (path.parent / "config.json").read_text(encoding="utf-8"))["decoding"]["max_new_tokens"]))
    else:
        items = read_event_log(path)
    assert len(items) == 1250, f"{path}: {len(items)} items"
    # 문항마다 새 기준으로 검사한다. 수송 오류(답 없음)는 이 로그들에 없다.
    for item_id, item in items.items():
        assert item["text"] is not None or not item["old_ok"], f"{path} {item_id}: parsed without text"
        truncated = item["tokens"] >= item["limit"]
        item["flags"], item["parsed"] = fv2.CHECK[task](item["text"], N_EOJEOLS[task][item_id], truncated)
        item["json_unreadable"] = int(not isinstance(_try_json(item["text"]), list))
        item["new_ok"] = item["parsed"] is not None
    CACHE[path] = items
    return items


def _try_json(text: str | None):
    """json.loads or None."""
    try:
        return json.loads(text) if isinstance(text, str) else None
    except json.JSONDecodeError:
        return None


# --- new-rule replacements for make_final_comparison's loaders and scorers -------------------------------------

ORIGINAL = {name: getattr(mfc, name) for name in ("events", "vanilla_runs", "frontier_answers", "s1_scores", "s2_scores")}
ORIGINAL_NER = dict(mfc.NER)


def new_events(task: int, model: str, run: str, condition: str) -> dict[str, dict]:
    """mfc.events under the new rule (attempt files instead of analysis_first)."""
    return judged(task, ROOT / f"runs/{mfc.TASK_DIR[task]}/evidence_sft/{run}/{model}/test/{condition}_attempts.jsonl")


def new_vanilla_runs(task: int, model: str) -> tuple:
    """mfc.vanilla_runs under the new rule."""
    return judged(task, source(task, model, "vanilla")), judged(task, source(task, model, "vanilla_rag"))


def new_frontier_answers(folder: str, task: int, condition: str) -> dict[str, dict]:
    """mfc.frontier_answers under the new rule."""
    return judged(task, ROOT / "runs/frontier_batch" / folder / f"task{task}_{condition}_events.jsonl")


def new_s1_scores(answers: dict[str, dict], key: str = "word_full_accuracy") -> dict[str, float]:
    """Task 1 item accuracy; a new-rule format failure scores 0."""
    return {i: fv2.score_task1(a["parsed"], GOLD1[i])[key] for i, a in answers.items()}


def new_s2_scores(answers: dict[str, dict], count: str) -> dict[str, float]:
    """Task 2 item share of eojeols with a correct head / label / both; bad heads are wrong heads."""
    return {i: fv2.score_task2(a["parsed"], G2[i])[count] / W2[i] for i, a in answers.items()}


def ner_counts(task3: dict[str, dict]) -> dict[str, dict]:
    """Task 3 item counts under the new rule."""
    return {i: fv2.score_task3(a["parsed"], GOLD3[i], EOJEOLS3[i]) for i, a in task3.items()}


def install_new_rule() -> None:
    """Point make_final_comparison at the new-rule loaders, scorers and Task 3 counts."""
    mfc.events, mfc.vanilla_runs, mfc.frontier_answers = new_events, new_vanilla_runs, new_frontier_answers
    mfc.s1_scores, mfc.s2_scores = new_s1_scores, new_s2_scores
    mfc.NER = {(m, c): ner_counts(judged(3, source(3, m, c))) for m, c in ORIGINAL_NER}


# --- checks against the old loaders --------------------------------------------------------------------------------

def old_answers(task: int, model: str, condition: str) -> dict[str, str | None]:
    """The old scripts' item_id → answer (None = old format failure) for one condition."""
    if model in FRONTIER:
        folder = FRONTIER[model][1]
        if condition == "vanilla":
            return ORIGINAL["frontier_answers"](f"{folder}/test", task, "vanilla")
        return ORIGINAL["frontier_answers"](mfc.frontier_t1_rag(folder) if task == 1 else f"{folder}/test", task, "rag")
    if condition in ("vanilla", "vanilla_rag"):
        return ORIGINAL["vanilla_runs"](task, model)[condition == "vanilla_rag"]
    run = "sftfix-e3" if condition.startswith("sft") else mfc.ESFT[task]
    name = {"sft": "sft", "sft_rag": "sft_rag", "raft": "esft", "raft_rag": "esft_rag"}[condition]
    return ORIGINAL["events"](task, model, run, name)


def verify_sources(jobs: list[tuple[int, str, str]]) -> None:
    """Old pass/fail and texts read here == what the old tables used; aborts otherwise."""
    # Task 1·2는 이전 로더의 답(실패=None)과, Task 3은 이전 개체 수의 format_ok와 맞춘다.
    for task, model, condition in jobs:
        items = judged(task, source(task, model, condition))
        if task == 3:
            old = ORIGINAL_NER[(model, condition)]
            assert all(old[i]["format_ok"] == items[i]["old_ok"] for i in items), (task, model, condition)
            continue
        old = old_answers(task, model, condition)
        assert set(old) == set(items), (task, model, condition)
        assert all((old[i] is not None) == items[i]["old_ok"] for i in items), (task, model, condition)
        assert all(old[i] == items[i]["text"] for i in items if old[i] is not None), (task, model, condition)


# --- tables --------------------------------------------------------------------------------------------------------

def model_label(model: str) -> str:
    """Display name: Gemma, Qwen, 5.6 Sol, 6 Astra."""
    return LOCAL.get(model) or FRONTIER[model][0]


def score_row(task: int, model: str, condition: str) -> dict:
    """New-rule and old-rule scores (%, 2 decimals) of one condition."""
    items = judged(task, source(task, model, condition))
    row = {"task": task, "model": model_label(model), "condition": CONDITION_NAMES[condition], "n_items": len(items),
           "n_format_failure": sum(not a["new_ok"] for a in items.values()),
           "old_n_format_failure": sum(not a["old_ok"] for a in items.values())}
    if task == 1:
        old = old_answers(task, model, condition)
        # 어절 수 가중 micro 평균(word_*)과 문항 평균(나머지), task1_reporting_v2.summarize_item_rows와 같은 정의.
        new_items = {i: fv2.score_task1(a["parsed"], GOLD1[i]) for i, a in items.items()}
        old_items = {i: fv2.score_task1(None if old[i] is None else parse_analysis(old[i], expected_words=N1[i]),
                                        GOLD1[i]) for i in items}
        for prefix, scored in (("", new_items), ("old_", old_items)):
            total = sum(N1.values())
            for name in ("word_full_accuracy", "word_seg_accuracy"):
                row[prefix + name] = round(100 * sum(s[name] * N1[i] for i, s in scored.items()) / total, 2)
            for name in ("seg_strict", "full_strict", "seg_degree", "full_degree"):
                row[prefix + name] = round(100 * sum(s[name] for s in scored.values()) / len(scored), 2)
    elif task == 2:
        new = e2.aggregate([fv2.score_task2(a["parsed"], G2[i]) for i, a in items.items()])
        old = e2.aggregate([e2.score_item(a["text"] or "", G2[i]) for i, a in items.items()])
        for prefix, agg in (("", new), ("old_", old)):
            row.update({prefix + k: round(100 * agg[k], 2) for k in ("uas", "ls", "las", "exact_match")})
        row["n_invalid_head_eojeols"] = sum(fv2.score_task2(a["parsed"], G2[i])["invalid_head"] for i, a in items.items())
    else:
        counts = mfc.NER[(model, condition)]
        new, old = e3.aggregate(list(counts.values())), e3.aggregate(list(ORIGINAL_NER[(model, condition)].values()))
        keys = ("f1", "precision", "recall", "span_f1", "coarse_f1", "exact_match")
        for prefix, agg in (("", new), ("old_", old)):
            row.update({prefix + k: round(100 * agg[k], 2) for k in keys})
        row["n_invalid_start_mentions"] = sum(c["invalid_start"] for c in counts.values())
        row["old_n_invalid_label_mentions"] = old["invalid_label"]
    return row


def failure_rows(task: int, model: str, condition: str) -> list[dict]:
    """One row per new-rule format failure with every type flag (0/1)."""
    rows = []
    # 새 기준으로 실패한 문항만 쓴다.
    for item_id, a in judged(task, source(task, model, condition)).items():
        if a["new_ok"]:
            continue
        rows.append({"task": task, "model": model_label(model), "condition": CONDITION_NAMES[condition],
                     "item_id": item_id, **{k: a["flags"].get(k, "") for k in fv2.FLAGS[1]},
                     "json_unreadable": a["json_unreadable"], "old_format_failure": int(not a["old_ok"])})
    return rows


def change_row(task: int, model: str, condition: str) -> dict:
    """Per-condition counts of format failures before / after and their types."""
    items = judged(task, source(task, model, condition)).values()
    row = {"task": task, "model": model_label(model), "condition": CONDITION_NAMES[condition],
           "old_format_failure": sum(not a["old_ok"] for a in items),
           "new_format_failure": sum(not a["new_ok"] for a in items),
           "fail_to_pass": sum(not a["old_ok"] and a["new_ok"] for a in items),
           "pass_to_fail": sum(a["old_ok"] and not a["new_ok"] for a in items)}
    # 유형별 해당 문항 수(겹침 허용)와 JSON으로 못 읽은 문항 수.
    for flag in fv2.FLAGS[1]:
        row[flag] = sum(a["flags"].get(flag, 0) for a in items) if flag in fv2.FLAGS[task] else ""
    row["json_unreadable"] = sum(a["json_unreadable"] for a in items)
    return row


def final_bootstrap() -> pd.DataFrame:
    """The 차이_부트스트랩 rows in make_final_comparison.main's order, under the new rule, beside the existing values."""
    local = {key: random.Random(0) for key in mfc.MODELS}
    fronts = {"5.6 Sol": ("gpt-5.6-sol-none-t0", "gpt-5.6-sol", random.Random(0)),
              "6 Astra (참고)": ("gpt-6-astra-low", "gpt-6-astra", random.Random(0))}
    # make_final_comparison.main()과 같은 순서: 본 행 → 프론티어 → 보조 행 → 프론티어 보조 행.
    rows = [r for key, rng in local.items() for r in mfc.bootstrap_rows(key, rng)]
    rows += [r for name, (folder, ner_key, rng) in fronts.items() for r in mfc.frontier_bootstrap_rows(name, folder, ner_key, rng)]
    rows += [r for key, rng in local.items() for r in mfc.supplementary_rows(key, rng)]
    rows += [r for name, (folder, ner_key, rng) in fronts.items()
             for r in mfc.frontier_supplementary_rows(name, folder, ner_key, rng)]
    new = pd.DataFrame(rows)
    old = pd.read_excel(ROOT / "results/final_test_comparison.xlsx", sheet_name="차이_부트스트랩")
    keys = ["모델", "지표", "비교"]
    assert new[keys].equals(old[keys]), "row order differs from final_test_comparison.xlsx"
    for col in ("차이(%p)", "95% 하한", "95% 상한", "유의(0 미포함)"):
        new[f"기존 {col}"] = old[col]
    return new


def task3_bootstrap() -> pd.DataFrame:
    """task3_final_bootstrap.csv rows (make_task3_comparison.COMPARISONS, seed 0 each) under the new rule."""
    import make_task3_comparison as mt3
    rows = []
    # 모델마다 정해 둔 비교 순서대로.
    for model, label in mt3.MODELS.items():
        for name, base, other in mt3.COMPARISONS:
            point, low, high = reporting3.boot_f1(mfc.NER[(model, base)], mfc.NER[(model, other)])
            rows.append({"모델": label, "비교": name, "차이(%p)": point, "2.5%": low, "97.5%": high,
                         "유의(0 미포함)": not (low <= 0 <= high)})
    new = pd.DataFrame(rows)
    old = pd.read_csv(ROOT / "results/task3_final_bootstrap.csv", encoding="utf-8-sig")
    assert new[["모델", "비교"]].equals(old[["모델", "비교"]]), "row order differs from task3_final_bootstrap.csv"
    for col in ("차이(%p)", "2.5%", "97.5%", "유의(0 미포함)"):
        new[f"기존 {col}"] = old[col]
    return new


def notes(commit: str) -> pd.DataFrame:
    """설명 sheet."""
    text = {
        "커밋": f"{commit} (scripts/rescore_format_v2.py, src/annotation_experiment/format_v2.py)",
        "대상": "test 1,250문항, 첫 출력만(재생성 없음). Gemma·Qwen 6조건, 5.6 Sol·6 Astra vanilla·vanilla + RAG. 출처 로그는 final_test_comparison과 같음(이전 기준에서 텍스트·통과 여부 일치를 assert)",
        "형식 실패 기준": "프롬프트의 출력 구조·태그 목록 위반 = 문장 전체 오답. 지배소·시작 어절 번호 오류 = 해당 단위 오답. 생성 토큰 수 ≥ 생성 한도(로컬 Task 1·2 768, Task 3 1,536; 5.6 Sol·6 Astra는 run의 max_output_tokens, 추론 토큰 포함) = 형식 실패",
        "Task 1 태그 목록": "프롬프트 '# 태그 세트'의 47개(정답에 쓰인 태그는 모두 이 47개 안). 토큰은 마지막 '/' 앞 형태가 비지 않고 뒤가 목록 안 태그여야 함. 원소가 비지 않은 문자열이 아니면 같은 유형(형태소·품사 형식 위배)",
        "Task 2": "원소 [정수, 목록 안 태그(63개)]가 아니면 형식 실패. 자기 지배·범위 밖 지배소는 그 어절 UAS·LAS 오답, LS는 태그대로. [] 출력은 어절 수 불일치",
        "Task 3": "원소 [정수, 비지 않은 문자열, 150개 목록 안 라벨]이 아니면 형식 실패. 범위 밖 시작 번호는 n_pred에 들고 어떤 정답과도 맞지 않음(invalid_start, unaligned와 따로 셈). invalid_label은 이제 항상 0",
        "유형 열": "truncated 생성 한도 초과 / json_error JSON 형식 오류(빈 출력·JSON 아님·최상위가 배열 아님) / length_mismatch 어절 수 불일치(Task 3 없음) / element_format Task 1 형태소·품사 형식 위배, Task 2·3 번호·태그 형식 위배. 한 문장이 여러 유형이면 모두 1. 잘려서 JSON이 깨진 경우 truncated만 1",
        "json_unreadable": "1 = 출력을 JSON 배열로 읽을 수 없어 다른 유형(어절 수, 원소)을 검사하지 못해 0으로 둔 문장",
        "부트스트랩": "final_test_comparison.xlsx 차이_부트스트랩 86행과 같은 비교·순서·시드(모델마다 random.Random(0) 이어 뽑기, Task 3은 비교마다 시드 0)·2,000회. task3_final_bootstrap.csv 10행도 같은 방식. '기존' 열은 이전 기준 값",
        "scores": "새 기준 점수와 old_* (이전 기준, 기존 표와 같은 값). %, 소수 둘째 자리",
    }
    return pd.DataFrame({"항목": list(text), "내용": list(text.values())})


def main() -> None:
    """Rescore every condition, write the CSVs and the workbook."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    jobs = [(t, m, c) for t in (1, 2, 3) for m in LOCAL for c in CONDITIONS]
    jobs += [(t, m, c) for t in (1, 2, 3) for m in FRONTIER for c in ("vanilla", "vanilla_rag")]
    verify_sources(jobs)
    install_new_rule()
    scores = pd.DataFrame([score_row(*job) for job in jobs])
    failures = pd.DataFrame([row for job in jobs for row in failure_rows(*job)])
    changes = pd.DataFrame([change_row(*job) for job in jobs])
    boot, boot3 = final_bootstrap(), task3_bootstrap()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = {"scores": scores, "bootstrap": boot, "task3_bootstrap": boot3, "format_failures": failures,
              "changes": changes}
    # CSV(엑셀용 BOM)와 한 통합 문서.
    for name, frame in frames.items():
        frame.to_csv(OUT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUT_DIR / "rescore_format_v2.xlsx") as writer:
        for name, frame in frames.items():
            frame.to_excel(writer, sheet_name=name, index=False)
        notes(commit).to_excel(writer, sheet_name="설명", index=False)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    print(changes.to_string(index=False))
    print(scores.to_string(index=False))
    print(boot.to_string(index=False))
    print(boot3.to_string(index=False))
    print("commit", commit, "->", OUT_DIR.relative_to(ROOT))


if __name__ == "__main__":
    main()

"""Build results/final_test_comparison.{xlsx,csv}: test scores of every condition and paired bootstrap CIs.

Sheets:
  요약             one row per metric, one column per model × condition (test, first attempt, %).
  차이_부트스트랩   paired bootstrap 95% CI: five within-model differences for Gemma and Qwen, vanilla + RAG − vanilla for 5.6 Sol and 6 Astra;
                  supplementary rows at the end (secondary metrics, SFT − vanilla), drawn after all earlier rows.
  설명             what each column means.
Also writes results/frontier_summary.{xlsx,csv}: 5.6 Sol and 6 Astra vanilla vs RAG next to the SFT of each model.
6 Astra runs with reasoning low because it cannot turn reasoning off; it is a reference column.

Bootstrap: resample the 1,250 test items with replacement 2,000 times (random.Random(0) per model),
weight Task 1 by gold eojeols and Task 2 (LAS, LS) by words, and recompute Task 3 (named entities) F1 from
summed entity counts. Gold is read here only for scoring.

    PYTHONPATH=src python scripts/make_final_comparison.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment import task2_evaluation as e2  # noqa: E402
from annotation_experiment import task3_engine as engine3  # noqa: E402
from annotation_experiment import task3_evaluation as e3  # noqa: E402
from annotation_experiment import task3_reporting as reporting3  # noqa: E402
from annotation_experiment.task3_data import DATA_DIR as DATA_DIR3  # noqa: E402
from annotation_experiment.task1_morphology_v2 import parse_analysis, score_words  # noqa: E402

MODELS = {"gemma4_12b": "Gemma", "qwen38_27b": "Qwen"}
ESFT = {1: "esftfix-v4-e3", 2: "esftfix-v3-e3"}
EXP = {1: "v4-minprompt", 2: "v2-minprompt"}  # vanilla 실행의 실험명
# 로컬 vanilla + RAG: SFT + RAG와 문항별로 같은 증거(Task 1 v4, Task 2 v3).
VRAG = {1: "task1-morphology-written-v4-minprompt-vrag-ev4", 2: "task2-dependency-written-v2-minprompt-vrag-ev3"}
VRAG_LOG = {1: ROOT / "runs/task1/2026-10-26" / VRAG[1] / "logs", 2: ROOT / "runs/task2/2026-10-26" / VRAG[2] / "logs"}
MAIN_LOG = {1: ROOT / "runs/task1/2026-09-28/task1-morphology-written-v4-minprompt/logs",
            2: ROOT / "runs/task2/2026-09-28/task2-dependency-written-v2-minprompt/logs"}
FRONTIER = "frontier-gpt-5.6-sol-none-t0-batch"
ASTRA = "frontier-gpt-6-astra-low-batch"  # Task 1 RAG도 v4 증거로 실행했다(-t1v4 폴더 없음)
METRICS = [(1, "어절 정확도 (형태+태그)", "word_full_accuracy"), (1, "어절 분할 정확도", "word_seg_accuracy"),
           (2, "UAS", "uas"), (2, "LS", "ls"), (2, "LAS", "las"), (3, "개체 F1 (범위+세분류)", "f1"), (3, "범위 F1", "span_f1")]
COMPARISONS = ["SFT + RAG − SFT", "RAFT + RAG − SFT", "RAFT + RAG − RAFT (No-RAG)"]
# vanilla 비교. 위 세 비교 뒤에 같은 rng로 이어 뽑아 위 구간이 바뀌지 않게 한다.
VANILLA_COMPARISONS = ["vanilla + RAG − vanilla", "SFT − vanilla + RAG"]
DATA = {1: ROOT / "data/task1/morphology-written-v3-json-eojeols", 2: ROOT / "data/task2/dependency-written-v1"}
TASK_DIR = {1: "task1", 2: "task2"}
RESULTS_CSV = {1: "results/task1_results.csv", 2: "results/task2_results.csv"}
CSV = {t: pd.read_csv(ROOT / RESULTS_CSV[t]) for t in (1, 2)}
# Task 3 (개체명) 조건 이름 → Task 1·2 표의 열 이름.
NER_COLUMNS = {"vanilla": "vanilla", "vanilla_rag": "vanilla + RAG", "sft": "SFT",
               "sft_rag": "SFT + RAG", "raft": "RAFT (No-RAG)", "raft_rag": "RAFT + RAG"}
NER_FRONTIER_DIR = engine3.RUN_DIR / "frontier" / "gpt-5.6-sol-none-t0" / "test"
NER_ASTRA_DIR = engine3.RUN_DIR / "frontier" / "gpt-6-astra-low" / "test"


def jsonl(path: Path) -> list[dict]:
    """Read one JSON object per line."""
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def from_csv(task: int, experiment: str, model: str, condition: str, column: str) -> float | None:
    """Latest matching row of results/task{N}_results.csv, in %; None when that run does not exist."""
    d = CSV[task]
    rows = d[d.experiment.str.contains(experiment, regex=False) & (d.model_key == model) & (d.condition == condition)]
    return round(float(rows[column].iloc[-1]) * 100, 1) if len(rows) else None


def summary(task: int, model: str) -> dict:
    """First-attempt test scores of the SFT/RAFT runs (the RAFT summary also holds the SFT rows)."""
    path = ROOT / f"runs/{TASK_DIR[task]}/evidence_sft/{ESFT[task]}/{model}/test/summary.json"
    return json.loads(path.read_text(encoding="utf-8"))["scores"]


def ner_counts() -> dict[tuple[str, str], dict[str, dict]]:
    """Task 3 (개체명) test: (model, condition) → item_id → entity counts; incomplete runs are skipped."""
    gold = engine3.load_gold("test")
    eojeols = reporting3.load_eojeols(DATA_DIR3, "test")
    events = {}
    # 로컬 모델은 1,250문항이 모두 끝난 조건만 쓴다.
    for model in MODELS:
        for condition in NER_COLUMNS:
            ev = engine3.condition_events(model, "test", condition)
            if ev and len(ev) == len(gold):
                events[(model, condition)] = ev
    # 5.6 Sol과 6 Astra는 Batch 결과 폴더에서 읽는다.
    for model, folder in (("gpt-5.6-sol", NER_FRONTIER_DIR), ("gpt-6-astra", NER_ASTRA_DIR)):
        for condition in ("vanilla", "vanilla_rag"):
            path = folder / condition / f"{condition}_events.jsonl"
            if path.exists():
                events[(model, condition)] = {e["item_id"]: e for e in jsonl(path)}
    return {key: reporting3.item_counts(ev, gold, eojeols) for key, ev in events.items()}


NER = ner_counts()
NER_SCORES = {key: e3.aggregate(list(c.values())) for key, c in NER.items()}


def ner_score(model: str, condition: str, col: str) -> float | None:
    """Task 3 test score in % (1 decimal); None when that run does not exist."""
    key = (model, condition)
    return round(NER_SCORES[key][col] * 100, 1) if key in NER_SCORES else None


def summary_table() -> pd.DataFrame:
    """요약 sheet: one row per metric."""
    rows = []
    # 지표마다 vanilla, 프론티어 모델, SFT·RAFT를 한 줄에 모은다.
    for task, name, col in METRICS:
        row = {"과업": f"Task {task}", "지표": name}
        if task == 3:
            # 개체명: 같은 열 이름에 NER 조건을 채운다.
            row.update({"5.6 Sol vanilla": ner_score("gpt-5.6-sol", "vanilla", col),
                        "5.6 Sol + RAG": ner_score("gpt-5.6-sol", "vanilla_rag", col),
                        "6 Astra vanilla": ner_score("gpt-6-astra", "vanilla", col),
                        "6 Astra + RAG": ner_score("gpt-6-astra", "vanilla_rag", col)})
            for key, label in MODELS.items():
                row.update({f"{label} {c}": ner_score(key, cond, col) for cond, c in NER_COLUMNS.items()})
            rows.append(row)
            continue
        # Task 1 RAG는 v4 증거 실행(별도 실험명 -t1v4가 있으면 그것)을 쓴다.
        sol_rag = from_csv(task, FRONTIER, "gpt-5.6-sol", "vanilla_rag", col)
        if task == 1 and from_csv(1, FRONTIER + "-t1v4", "gpt-5.6-sol", "vanilla_rag", col) is not None:
            sol_rag = from_csv(1, FRONTIER + "-t1v4", "gpt-5.6-sol", "vanilla_rag", col)
        row.update({"5.6 Sol vanilla": from_csv(task, FRONTIER, "gpt-5.6-sol", "vanilla", col), "5.6 Sol + RAG": sol_rag,
                    "6 Astra vanilla": from_csv(task, ASTRA, "gpt-6-astra", "vanilla", col),
                    "6 Astra + RAG": from_csv(task, ASTRA, "gpt-6-astra", "vanilla_rag", col)})
        # 모델마다 같은 열 묶음을 붙인다.
        for key, label in MODELS.items():
            s = summary(task, key)
            row.update({
                f"{label} vanilla": from_csv(task, EXP[task], key, "vanilla", col),
                f"{label} vanilla + RAG": from_csv(task, VRAG[task], key, "vanilla_rag", col),
                f"{label} SFT": round(s["sftfix[first]"][col] * 100, 1),
                f"{label} SFT + RAG": round(s["sftfix_rag[first]"][col] * 100, 1),
                f"{label} RAFT (No-RAG)": round(s["esft[first]"][col] * 100, 1),
                f"{label} RAFT + RAG": round(s["esft_rag[first]"][col] * 100, 1)})
        rows.append(row)
    return pd.DataFrame(rows)


def events(task: int, model: str, run: str, condition: str) -> dict[str, str | None]:
    """item_id → first-attempt answer (None on format failure)."""
    path = ROOT / f"runs/{TASK_DIR[task]}/evidence_sft/{run}/{model}/test/{condition}_events.jsonl"
    return {e["item_id"]: e.get("analysis_first") for e in jsonl(path)}


def four_runs(task: int, model: str) -> tuple:
    """SFT, SFT + guideline, RAFT without guideline, RAFT + guideline answers."""
    return (events(task, model, "sftfix-e3", "sft"), events(task, model, "sftfix-e3", "sft_rag"),
            events(task, model, ESFT[task], "esft"), events(task, model, ESFT[task], "esft_rag"))


# 문항별 점수에 필요한 어절 수와 정답. 부트스트랩 채점에서만 쓴다.
N1 = {r["item_id"]: len(r["input"]["eojeols"]) for r in jsonl(DATA[1] / "inputs_test.jsonl")}
G1 = {r["item_id"]: r["analyses"] for r in jsonl(DATA[1] / "gold_test.jsonl")}
G2 = {r["item_id"]: list(zip(r["heads"], r["labels"])) for r in jsonl(DATA[2] / "gold_test.jsonl")}
W2 = {i: len(v) for i, v in G2.items()}


def s1_scores(answers: dict, key: str = "word_full_accuracy") -> dict:
    """Task 1 item word accuracy (form + tag, or word_seg_accuracy for forms only); a format failure (None) scores 0."""
    return {i: (score_words(parse_analysis(json.dumps(G1[i], ensure_ascii=False), expected_words=N1[i]),
                            parse_analysis(a, expected_words=N1[i]))[key] if a else 0)
            for i, a in answers.items()}


def s2_scores(answers: dict, count: str) -> dict:
    """Task 2 item share of eojeols with a correct head / label / both (count = head_correct, label_correct, both_correct)."""
    return {i: e2.score_item(a or "", G2[i])[count] / W2[i] for i, a in answers.items()}


def vanilla_runs(task: int, model: str) -> tuple:
    """Vanilla and vanilla + RAG answers: item_id → answer (None on format failure)."""
    def load(path: Path) -> dict:
        return {e["item_id"]: e.get("analysis") for e in jsonl(path)}

    return (load(MAIN_LOG[task] / f"{model}_vanilla.jsonl"), load(VRAG_LOG[task] / f"{model}_vanilla_rag.jsonl"))


def boot_weighted(rng: random.Random, a: dict, b: dict, w: dict) -> tuple:
    """Paired bootstrap of the weighted-mean difference b − a: (point, 2.5%, 97.5%) in %p."""
    ids = list(a)
    n = len(ids)

    def diff(sample):
        total = sum(w[i] for i in sample)
        return sum(b[i] * w[i] for i in sample) / total - sum(a[i] * w[i] for i in sample) / total

    draws = sorted(diff([ids[rng.randrange(n)] for _ in range(n)]) for _ in range(2000))
    return round(diff(ids) * 100, 2), round(draws[50] * 100, 2), round(draws[1949] * 100, 2)


def boot_f1(rng: random.Random, a: dict, b: dict) -> tuple:
    """Paired bootstrap of the span-F1 difference b − a, F1 = 2·correct / (pred + gold) over the sample."""
    ids = list(a)

    def f1(m, sample):
        return 2 * sum(m[i]["span_correct"] for i in sample) / max(
            1, sum(m[i]["n_pred_spans"] + m[i]["n_gold_spans"] for i in sample))

    def diff(sample):
        return f1(b, sample) - f1(a, sample)

    draws = sorted(diff([ids[rng.randrange(len(ids))] for _ in ids]) for _ in range(2000))
    return round(diff(ids) * 100, 2), round(draws[50] * 100, 2), round(draws[1949] * 100, 2)


def bootstrap_rows(model: str, rng: random.Random) -> list[dict]:
    """Three comparisons per task for one model (order of the first Gemma table), then the two vanilla comparisons.

    rng is the model's fresh random.Random(0); supplementary_rows continues it afterwards.
    """
    out = []
    # Task 1: 문항별 어절 정확도, 어절 수 가중.
    s1, s2, n, w = s1_scores, s2_scores, N1, W2
    S, SR, N, R = map(s1, four_runs(1, model))
    out += [("Task 1 어절 정확도", c, boot_weighted(rng, x, y, n)) for c, (x, y) in zip(COMPARISONS, ((S, SR), (S, R), (N, R)))]
    # Task 2: 문항별 LAS, LS, UAS 순, 어절 수 가중. 나중에 넣은 지표를 뒤에 두어 기존 구간이 바뀌지 않게 한다(같은 rng).
    runs2 = four_runs(2, model)
    # 지표마다 네 조건의 문항 점수를 만들고 세 비교의 구간을 낸다.
    for label, count in (("Task 2 LAS", "both_correct"), ("Task 2 LS", "label_correct"), ("Task 2 UAS", "head_correct")):
        S, SR, N, R = (s2(a, count) for a in runs2)
        out += [(label, c, boot_weighted(rng, x, y, w)) for c, (x, y) in zip(COMPARISONS, ((S, SR), (S, R), (N, R)))]
    # Task 3 (개체명): 개체 개수 합으로 F1 재계산(비교마다 시드 0).
    S, SR, N, R = (NER[(model, c)] for c in ("sft", "sft_rag", "raft", "raft_rag"))
    out += [("Task 3 개체 F1", c, reporting3.boot_f1(x, y)) for c, (x, y) in zip(COMPARISONS, ((S, SR), (S, R), (N, R)))]
    # vanilla 비교: vanilla + RAG − vanilla, SFT − vanilla + RAG.
    # 위 비교를 모두 뽑은 뒤 같은 rng로 이어 뽑으므로 위의 구간 값은 바뀌지 않는다.
    V, VR = map(s1, vanilla_runs(1, model))
    S = s1(events(1, model, "sftfix-e3", "sft"))
    out += [("Task 1 어절 정확도", c, boot_weighted(rng, x, y, n)) for c, (x, y) in zip(VANILLA_COMPARISONS, ((V, VR), (VR, S)))]
    runs_v2 = vanilla_runs(2, model) + (events(2, model, "sftfix-e3", "sft"),)
    # Task 2는 UAS, LS, LAS 순서로 지표마다 두 비교.
    for label, count in (("Task 2 UAS", "head_correct"), ("Task 2 LS", "label_correct"), ("Task 2 LAS", "both_correct")):
        V, VR, S = (s2(a, count) for a in runs_v2)
        out += [(label, c, boot_weighted(rng, x, y, w)) for c, (x, y) in zip(VANILLA_COMPARISONS, ((V, VR), (VR, S)))]
    V, VR, S = (NER[(model, c)] for c in ("vanilla", "vanilla_rag", "sft"))
    out += [("Task 3 개체 F1", c, reporting3.boot_f1(x, y)) for c, (x, y) in zip(VANILLA_COMPARISONS, ((V, VR), (VR, S)))]
    return boot_table(MODELS[model], out)


def boot_table(label: str, out: list[tuple]) -> list[dict]:
    """(metric, comparison, (point, low, high)) tuples → rows of the 차이_부트스트랩 sheet."""
    return [{"모델": label, "지표": k, "비교": c, "차이(%p)": v[0], "95% 하한": v[1], "95% 상한": v[2],
             "유의(0 미포함)": "예" if v[1] > 0 or v[2] < 0 else "아니오"} for k, c, v in out]


def frontier_answers(folder: str, task: int, condition: str) -> dict[str, str | None]:
    """item_id → answer of one frontier Batch run (single attempt; None on format failure)."""
    path = ROOT / "runs/frontier_batch" / folder / f"task{task}_{condition}_events.jsonl"
    return {e["item_id"]: e["analysis"] if e["status"] == "parsed" else None for e in jsonl(path)}


def frontier_t1_rag(folder: str) -> str:
    """Task 1 RAG run folder: the v4-evidence run (5.6 Sol: test_t1v4; 6 Astra: test)."""
    return f"{folder}/test_t1v4" if (ROOT / "runs/frontier_batch" / folder / "test_t1v4").exists() else f"{folder}/test"


def frontier_bootstrap_rows(name: str, folder: str, ner_key: str, rng: random.Random) -> list[dict]:
    """vanilla + RAG − vanilla for one frontier model, same metrics as the local models.

    rng is the model's fresh random.Random(0); frontier_supplementary_rows continues it afterwards.
    """
    t1_rag = frontier_t1_rag(folder)
    out = [("Task 1 어절 정확도", VANILLA_COMPARISONS[0],
            boot_weighted(rng, s1_scores(frontier_answers(f"{folder}/test", 1, "vanilla")),
                          s1_scores(frontier_answers(t1_rag, 1, "rag")), N1))]
    v, r = frontier_answers(f"{folder}/test", 2, "vanilla"), frontier_answers(f"{folder}/test", 2, "rag")
    # Task 2는 로컬 vanilla 비교와 같은 UAS, LS, LAS 순서.
    for label, count in (("Task 2 UAS", "head_correct"), ("Task 2 LS", "label_correct"), ("Task 2 LAS", "both_correct")):
        out.append((label, VANILLA_COMPARISONS[0], boot_weighted(rng, s2_scores(v, count), s2_scores(r, count), W2)))
    out.append(("Task 3 개체 F1", VANILLA_COMPARISONS[0],
                reporting3.boot_f1(NER[(ner_key, "vanilla")], NER[(ner_key, "vanilla_rag")])))
    return boot_table(name, out)


# 보조 비교(보조 지표 + SFT − vanilla). 위 행을 모두 뽑은 뒤에 붙인다.
SUPP_COMPARISONS = ["vanilla + RAG − vanilla", "SFT + RAG − SFT", "SFT − vanilla + RAG"]
SFT_VS_VANILLA = "SFT − vanilla"


def supplementary_rows(model: str, rng: random.Random) -> list[dict]:
    """Supplementary rows for one local model; rng continues the model's random.Random(0) after bootstrap_rows.

    1) Task 1 word segmentation accuracy and Task 3 span F1 for vanilla + RAG − vanilla, SFT(fixed) + RAG − SFT(fixed),
       SFT(fixed) − vanilla + RAG. 2) SFT(fixed) − vanilla for Task 1 (full, segmentation) and Task 2 (UAS, LS, LAS).
    Task 3 uses reporting3.boot_f1 with its own seed 0 per comparison, as the existing Task 3 rows do.
    """
    out = []
    v1, vr1 = vanilla_runs(1, model)
    s1_sft, s1_rag = events(1, model, "sftfix-e3", "sft"), events(1, model, "sftfix-e3", "sft_rag")
    # Task 1 분할: 세 비교를 같은 rng로 차례로 뽑는다.
    V, VR, S, SR = (s1_scores(a, "word_seg_accuracy") for a in (v1, vr1, s1_sft, s1_rag))
    out += [("Task 1 어절 분할 정확도", c, boot_weighted(rng, x, y, N1))
            for c, (x, y) in zip(SUPP_COMPARISONS, ((V, VR), (S, SR), (VR, S)))]
    # Task 3 범위 F1: 비교마다 시드 0(기존 Task 3 행과 같은 방식).
    V, VR, S, SR = (NER[(model, c)] for c in ("vanilla", "vanilla_rag", "sft", "sft_rag"))
    out += [("Task 3 범위 F1", c, reporting3.boot_f1(x, y, correct_key="span_correct"))
            for c, (x, y) in zip(SUPP_COMPARISONS, ((V, VR), (S, SR), (VR, S)))]
    # SFT − vanilla: Task 1 두 지표, Task 2 세 지표(UAS, LS, LAS 순). Task 3은 여기서 계산하지 않는다.
    for label, key in (("Task 1 어절 정확도", "word_full_accuracy"), ("Task 1 어절 분할 정확도", "word_seg_accuracy")):
        out.append((label, SFT_VS_VANILLA, boot_weighted(rng, s1_scores(v1, key), s1_scores(s1_sft, key), N1)))
    v2, s2_sft = vanilla_runs(2, model)[0], events(2, model, "sftfix-e3", "sft")
    for label, count in (("Task 2 UAS", "head_correct"), ("Task 2 LS", "label_correct"), ("Task 2 LAS", "both_correct")):
        out.append((label, SFT_VS_VANILLA, boot_weighted(rng, s2_scores(v2, count), s2_scores(s2_sft, count), W2)))
    return boot_table(MODELS[model], out)


def frontier_supplementary_rows(name: str, folder: str, ner_key: str, rng: random.Random) -> list[dict]:
    """Supplementary rows for one frontier model: vanilla + RAG − vanilla on Task 1 segmentation and Task 3 span F1.

    rng continues the model's random.Random(0) after frontier_bootstrap_rows; Task 3 uses seed 0 as before.
    """
    out = [("Task 1 어절 분할 정확도", SUPP_COMPARISONS[0],
            boot_weighted(rng, s1_scores(frontier_answers(f"{folder}/test", 1, "vanilla"), "word_seg_accuracy"),
                          s1_scores(frontier_answers(frontier_t1_rag(folder), 1, "rag"), "word_seg_accuracy"), N1)),
           ("Task 3 범위 F1", SUPP_COMPARISONS[0],
            reporting3.boot_f1(NER[(ner_key, "vanilla")], NER[(ner_key, "vanilla_rag")], correct_key="span_correct"))]
    return boot_table(name, out)


NOTES = {
    "평가": "test 1,250문항씩, 재시도 전(첫 시도) 점수. 형식 실패는 0점",
    "RAG 증거": "지침 조항을 골라 입력 위에 붙인 것. Task 1은 v4(8,000자), Task 2는 규칙 기반 증거 v3, Task 3은 개체명 지침에서 고른 결정적 증거 v2(4,000자). RAG 조건(vanilla + RAG, SFT + RAG, RAFT + RAG, 5.6 Sol·6 Astra + RAG)은 과업마다 문항별로 같은 증거(해시 확인)",
    "vanilla 열": "학습 없음. 로컬 vanilla + RAG는 vanilla와 같은 프롬프트·디코딩(greedy, 재시도 없음, Qwen enable_thinking=False)에 SFT + RAG와 같은 증거, max_length만 6,912",
    "Task 3": "개체명 분석(NIKL EL 2022). 소수 둘째 자리 값은 results/task3_final_comparison.csv",
    "5.6 Sol": "gpt-5.6-sol, OpenAI Batch, 추론 none, temperature 0",
    "6 Astra": "gpt-6-astra, OpenAI Batch, 추론 low. 추론을 끌 수 없고(none은 HTTP 400) temperature도 받지 않아 API 기본값. 다른 모델과 달리 추론이 켜져 있어 참고 칸. 증거는 5.6 Sol과 같은 파일(Task 1 RAG v4)",
    "SFT·RAFT": "학습 시퀀스 = 추론 프롬프트 토큰 + 정답 토큰, 전 행 검증. 추론 모드 끔(Qwen enable_thinking=False). 3 epoch",
    "RAFT": "학습 데이터의 80% 자기 증거, 10% 다른 문장 증거, 10% 증거 없음. 프롬프트에 # 입력 문장 머리말",
    "Qwen 한자": "Task 1 test 4문항 정답에 호환 한자(U+F9xx)가 있어 Qwen 토크나이저가 표준 한자로 바꿈. Qwen만 어절 3~4개(≤0.02%p) 손해. 채점은 바꾸지 않음",
    "부트스트랩": "같은 문항끼리 짝지어 1,250문항을 2,000번 재추출. Task 1·2는 어절 수 가중(시드 0, 모델마다), Task 3은 개체 개수 합으로 F1 재계산(시드 0, 비교마다). vanilla 비교 두 가지(vanilla + RAG − vanilla, SFT − vanilla + RAG)는 본 비교 뒤에 같은 rng로 이어 뽑음. 5.6 Sol·6 Astra는 vanilla + RAG − vanilla만(모델마다 시드 0)",
    "보조 비교": "시트 끝 행들. 보조 지표 Task 1 어절 분할 정확도·Task 3 범위 F1의 vanilla + RAG − vanilla(4개 모델), SFT + RAG − SFT·SFT − vanilla + RAG(Gemma, Qwen), Task 1·2의 SFT − vanilla(Gemma, Qwen). Task 1·2는 모델별 rng(시드 0)를 본 행을 모두 뽑은 뒤 이어 뽑음. Task 3 범위 F1은 비교마다 시드 0, 개체 수 합으로 2·범위 일치/(예측+정답) 재계산",
}


def frontier_summary(table: pd.DataFrame) -> pd.DataFrame:
    """5.6 Sol and 6 Astra vanilla / RAG / difference beside each model's SFT."""
    out = table[["과업", "지표"]].copy()
    # 프론티어 모델마다 vanilla, RAG, 차이 세 열.
    for name in ("5.6 Sol", "6 Astra"):
        out[f"{name} vanilla"] = table[f"{name} vanilla"]
        out[f"{name} + RAG"] = table[f"{name} + RAG"]
        out[f"{name} 차이 (RAG − vanilla)"] = (table[f"{name} + RAG"] - table[f"{name} vanilla"]).round(1)
    # 학습 모델 기준선은 SFT.
    for label in MODELS.values():
        out[f"{label} SFT"] = table[f"{label} SFT"]
    return out


def main() -> None:
    """Write the workbook, the CSV mirror of 요약, and the frontier summary."""
    table = summary_table()
    # 모델마다 random.Random(0) 하나. 본 행을 먼저 모두 뽑고, 보조 행은 같은 rng로 이어 뽑아 시트 끝에 붙인다.
    local = {key: random.Random(0) for key in MODELS}
    fronts = {"5.6 Sol": ("gpt-5.6-sol-none-t0", "gpt-5.6-sol", random.Random(0)),
                "6 Astra (참고)": ("gpt-6-astra-low", "gpt-6-astra", random.Random(0))}
    rows = [r for key, rng in local.items() for r in bootstrap_rows(key, rng)]
    rows += [r for name, (folder, ner_key, rng) in fronts.items() for r in frontier_bootstrap_rows(name, folder, ner_key, rng)]
    rows += [r for key, rng in local.items() for r in supplementary_rows(key, rng)]
    rows += [r for name, (folder, ner_key, rng) in fronts.items()
             for r in frontier_supplementary_rows(name, folder, ner_key, rng)]
    boot = pd.DataFrame(rows)
    notes = pd.DataFrame({"항목": list(NOTES), "내용": list(NOTES.values())})
    out = ROOT / "results/final_test_comparison.xlsx"
    with pd.ExcelWriter(out) as writer:
        table.to_excel(writer, sheet_name="요약", index=False)
        boot.to_excel(writer, sheet_name="차이_부트스트랩", index=False)
        notes.to_excel(writer, sheet_name="설명", index=False)
    table.to_csv(ROOT / "results/final_test_comparison.csv", index=False, encoding="utf-8-sig")
    frontier = frontier_summary(table)
    frontier.to_excel(ROOT / "results/frontier_summary.xlsx", index=False)
    frontier.to_csv(ROOT / "results/frontier_summary.csv", index=False, encoding="utf-8-sig")
    print(frontier.to_string())
    pd.set_option("display.width", 300)
    print(table.to_string())
    print(boot.to_string())


if __name__ == "__main__":
    main()

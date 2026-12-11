#!/usr/bin/env python3
"""Re-scoring of the reported comparisons with Holm adjustment and document-level bootstrap. No generation.

Reads the same first outputs and the same format rule (format_v2) as the paper's tables,
through scripts/rescore_format_v2.py, and writes runs/additional/reanalysis/:

    item_scores.csv       per task x model x condition x item: counts behind every metric (the base of all below)
    point_check.csv       point estimates recomputed here vs results/rescore_format_v2/scores.csv
    comparisons.csv       every comparison of the paper's Table 8 (표8), Table A1 (표A1) and Table 17 (표17,
                          sentences where both conditions kept the format) (72) plus local SFT vs frontier
                          Vanilla + RAG (24): point difference, sentence-level paired bootstrap CI and two-sided
                          p (2,000 draws), document-level cluster bootstrap CI and p (2,000 draws), Holm-adjusted
                          p within each table family and across all 96 comparisons
    descriptives.csv      per task x split: documents, sentences, eojeols, entities
    tag_distribution.csv  per task: gold tag counts on the test split
    prompt_lengths.csv    per task x model x condition: prompt tokens of the first attempt (Table A3)
    notes.json            settings and provenance

The SFT columns here are the seed-22 runs; scripts/analysis/seed_mean.py averages the three training seeds.

Bootstrap notes. Sentence-level: resample the 1,250 test sentences; word-weighted ratios for Tasks 1-2,
F1 from summed entity counts for Task 3, one generator per comparison. Document-level: resample test
documents with replacement and take all their sentences.
p = (1 + 2 * min(#draws with diff <= 0, #draws with diff >= 0)) / (draws + 1), capped at 1.

    PYTHONPATH=src .venv/bin/python scripts/analysis/reanalysis.py
"""

from __future__ import annotations

import json
import math
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import rescore_format_v2 as rs  # noqa: E402  (also loads make_final_comparison)
from annotation_experiment import format_v2 as fv2  # noqa: E402

OUT = ROOT / "runs" / "additional" / "reanalysis"
DRAWS = 2000
LOCAL = ("gemma4_12b", "qwen38_27b")
FRONTIER = ("gpt-5.6-sol", "gpt-6-astra")
LABEL = {"gemma4_12b": "Gemma 4 12B", "qwen38_27b": "Qwen 3.8 27B", "gpt-5.6-sol": "GPT-5.6 Sol", "gpt-6-astra": "GPT-6 Astra"}
DATA = {1: ROOT / "data/task1/morphology-written-v3-json-eojeols", 2: ROOT / "data/task2/dependency-written-v1",
        3: ROOT / "data/task3/ner-written-v1"}
# 지표 -> (과업, 분자 키, 분모 종류). 분모 n_words: 어절 수, f1: 2*맞음/(예측+정답), p: 맞음/예측, r: 맞음/정답.
METRICS = {"분절": (1, "seg", "n_words"), "분절·태그": (1, "full", "n_words"), "UAS": (2, "head", "n_words"),
           "LAS": (2, "both", "n_words"), "F1": (3, "correct", "f1"), "범위 F1": (3, "span_correct", "f1"),
           "정밀도": (3, "correct", "p"), "재현율": (3, "correct", "r")}
SCORES_CSV_COLUMN = {"분절": "word_seg_accuracy", "분절·태그": "word_full_accuracy", "UAS": "uas", "LAS": "las",
                     "F1": "f1", "범위 F1": "span_f1", "정밀도": "precision", "재현율": "recall"}


def jsonl(path: Path) -> list[dict]:
    """All records of a JSONL file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# --- per-item counts ---------------------------------------------------------------------------------------

def item_counts(task: int, model: str, condition: str) -> dict[str, dict]:
    """item_id -> counts and format flag of one condition, under the paper's format rule."""
    items = rs.judged(task, rs.source(task, model, condition))
    out = {}
    # 문항마다 지표의 분자·분모가 되는 개수를 만든다.
    for item_id, item in items.items():
        if task == 1:
            n = rs.N1[item_id]
            s = fv2.score_task1(item["parsed"], rs.GOLD1[item_id])
            out[item_id] = {"n_words": n, "seg": round(s["word_seg_accuracy"] * n), "full": round(s["word_full_accuracy"] * n)}
        elif task == 2:
            s = fv2.score_task2(item["parsed"], rs.G2[item_id])
            out[item_id] = {"n_words": s["n_words"], "head": s["head_correct"], "both": s["both_correct"]}
        else:
            s = fv2.score_task3(item["parsed"], rs.GOLD3[item_id], rs.EOJEOLS3[item_id])
            out[item_id] = {k: int(s[k]) for k in ("n_pred", "n_gold", "correct", "span_correct")}
        out[item_id]["format_ok"] = item["new_ok"]
    return out


def metric(counts: dict[str, dict], ids: list[str], name: str) -> float:
    """One metric (%) over the given items (repeats allowed)."""
    _, key, kind = METRICS[name]
    num = sum(counts[i][key] for i in ids)
    if kind == "n_words":
        den = sum(counts[i]["n_words"] for i in ids)
        return 100 * num / den
    pred = sum(counts[i]["n_pred"] for i in ids)
    gold = sum(counts[i]["n_gold"] for i in ids)
    if kind == "p":
        return 100 * num / pred if pred else 0.0
    if kind == "r":
        return 100 * num / gold if gold else 0.0
    return 100 * 2 * num / (pred + gold) if pred + gold else 100.0


def bootstrap(a: dict, b: dict, ids: list[str], name: str, groups: dict[str, list[str]] | None, seed: int) -> tuple:
    """b - a: (point, low, high, p). groups=None resamples sentences; otherwise documents (cluster)."""
    point = metric(b, ids, name) - metric(a, ids, name)
    rng = random.Random(seed)
    units = list(groups) if groups else ids
    diffs = []
    # 재추출 단위(문장 또는 문서)를 복원 추출해 차이를 다시 계산한다.
    for _ in range(DRAWS):
        if groups:
            sample = [i for _ in units for i in groups[units[rng.randrange(len(units))]]]
        else:
            sample = [ids[rng.randrange(len(ids))] for _ in ids]
        diffs.append(metric(b, sample, name) - metric(a, sample, name))
    diffs.sort()
    low, high = diffs[int(0.025 * DRAWS)], diffs[int(0.975 * DRAWS) - 1]
    le, ge = sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)
    p = min(1.0, (1 + 2 * min(le, ge)) / (DRAWS + 1))
    return point, low, high, p


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in input order."""
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


# --- main --------------------------------------------------------------------------------------------------

def main() -> None:
    """Compute every output file listed in the module docstring."""
    OUT.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    conditions = {m: ("vanilla", "vanilla_rag", "sft", "sft_rag") for m in LOCAL}
    conditions.update({m: ("vanilla", "vanilla_rag") for m in FRONTIER})
    counts = {(t, m, c): item_counts(t, m, c) for t in (1, 2, 3) for m, cs in conditions.items() for c in cs}
    # 문항별 개수표.
    pd.DataFrame([{"task": t, "model": m, "condition": c, "item_id": i, **v}
                  for (t, m, c), items in counts.items() for i, v in items.items()]).to_csv(
        OUT / "item_scores.csv", index=False, encoding="utf-8-sig")
    ids = {t: sorted(next(v for (tt, _, _), v in counts.items() if tt == t)) for t in (1, 2, 3)}
    documents = {t: defaultdict(list) for t in (1, 2, 3)}
    for t in (1, 2, 3):
        for row in jsonl(DATA[t] / "inputs_test.jsonl"):
            documents[t][row["document_id"]].append(row["item_id"])

    # 1) 점추정이 기존 재채점 결과와 같은지 확인한다.
    reported = pd.read_csv(ROOT / "results/rescore_format_v2/scores.csv")
    names = {"gemma4_12b": "Gemma", "qwen38_27b": "Qwen", "gpt-5.6-sol": "5.6 Sol", "gpt-6-astra": "6 Astra"}
    cond_names = {"vanilla": "vanilla", "vanilla_rag": "vanilla + RAG", "sft": "SFT", "sft_rag": "SFT + RAG"}
    checks = []
    for (t, m, c), items in counts.items():
        row = reported[(reported.task == t) & (reported.model == names[m]) & (reported.condition == cond_names[c])].iloc[0]
        for name, (task, _, _) in METRICS.items():
            if task == t:
                mine = round(metric(items, ids[t], name), 2)
                checks.append({"task": t, "model": m, "condition": c, "metric": name, "here": mine,
                               "rescore_csv": row[SCORES_CSV_COLUMN[name]], "match": abs(mine - row[SCORES_CSV_COLUMN[name]]) < 0.006})
    checks = pd.DataFrame(checks)
    checks.to_csv(OUT / "point_check.csv", index=False, encoding="utf-8-sig")
    assert checks.match.all(), checks[~checks.match]

    # 2) 비교 목록: 표 8, 표 A1, 표 17, 로컬 SFT 대 프론티어 Vanilla + RAG.
    main_metrics = ("분절", "분절·태그", "UAS", "LAS", "F1", "범위 F1")
    plan = []
    for m in LOCAL:
        for name in main_metrics:
            plan += [("표8", m, ("vanilla", m), ("vanilla_rag", m), name, "all"),
                     ("표8", m, ("sft", m), ("sft_rag", m), name, "all"),
                     ("표8", m, ("vanilla_rag", m), ("sft", m), name, "all")]
        for name in ("정밀도", "재현율"):
            plan += [("표A1", m, ("vanilla", m), ("vanilla_rag", m), name, "all"),
                     ("표A1", m, ("sft", m), ("sft_rag", m), name, "all")]
        for name in main_metrics:
            plan.append(("표17", m, ("vanilla", m), ("vanilla_rag", m), name, "both_pass"))
    for m in FRONTIER:
        for name in main_metrics:
            plan.append(("표8", m, ("vanilla", m), ("vanilla_rag", m), name, "all"))
        for name in ("정밀도", "재현율"):
            plan.append(("표A1", m, ("vanilla", m), ("vanilla_rag", m), name, "all"))
    for local in LOCAL:
        for frontier in FRONTIER:
            for name in main_metrics:
                plan.append(("SFT대프론티어", f"{local} vs {frontier}", ("vanilla_rag", frontier), ("sft", local), name, "all"))
    rows = []
    # 비교마다 문장 단위·문서 단위 부트스트랩을 돈다. 시드는 비교 순번으로 고정한다.
    for index, (family, who, (ca, ma), (cb, mb), name, subset) in enumerate(plan):
        t = METRICS[name][0]
        a, b = counts[(t, ma, ca)], counts[(t, mb, cb)]
        use = ids[t] if subset == "all" else [i for i in ids[t] if a[i]["format_ok"] and b[i]["format_ok"]]
        groups = {d: [i for i in members if i in set(use)] for d, members in documents[t].items()}
        groups = {d: g for d, g in groups.items() if g}
        point, low, high, p = bootstrap(a, b, use, name, None, seed=index)
        _, clow, chigh, cp = bootstrap(a, b, use, name, groups, seed=100_000 + index)
        rows.append({"family": family, "task": t, "who": who, "comparison": f"{cb}({LABEL[mb]}) - {ca}({LABEL[ma]})",
                     "metric": name, "subset": subset, "n_items": len(use), "n_documents": len(groups),
                     "diff_pp": round(point, 2), "ci_low": round(low, 2), "ci_high": round(high, 2), "p": p,
                     "cluster_ci_low": round(clow, 2), "cluster_ci_high": round(chigh, 2), "cluster_p": cp})
        print(f"[{index + 1}/{len(plan)}] {family} {who} {name} {rows[-1]['comparison']}: {point:+.2f} "
              f"[{low:.2f}, {high:.2f}] p={p:.4f} | doc [{clow:.2f}, {chigh:.2f}] p={cp:.4f}", flush=True)
    frame = pd.DataFrame(rows)
    for column in ("p", "cluster_p"):
        frame[f"{column}_holm_family"] = 0.0
        for family, part in frame.groupby("family"):
            frame.loc[part.index, f"{column}_holm_family"] = holm(part[column].tolist())
        frame[f"{column}_holm_all"] = holm(frame[column].tolist())
    for column in ("p", "cluster_p"):
        frame[f"sig_{column}_holm_family"] = frame[f"{column}_holm_family"] < 0.05
    frame.to_csv(OUT / "comparisons.csv", index=False, encoding="utf-8-sig")

    # 3) 자료 기술 통계와 test 태그 분포.
    descriptives, tags = [], []
    for t in (1, 2, 3):
        for split in ("train", "dev", "test"):
            inputs = jsonl(DATA[t] / f"inputs_{split}.jsonl")
            gold = jsonl(DATA[t] / f"gold_{split}.jsonl")
            row = {"task": t, "split": split, "documents": len({r["document_id"] for r in inputs}),
                   "sentences": len(inputs), "eojeols": sum(len(r["input"]["eojeols"]) for r in inputs)}
            if t == 3:
                row["entities"] = sum(len(g["entities"]) for g in gold)
            descriptives.append(row)
        gold = jsonl(DATA[t] / "gold_test.jsonl")
        if t == 1:
            counter = Counter(m.rsplit("/", 1)[1] for g in gold for word in g["analyses"] for m in word.split(" "))
        elif t == 2:
            counter = Counter(label for g in gold for label in g["labels"])
        else:
            counter = Counter(e[2] for g in gold for e in g["entities"])
        tags += [{"task": t, "tag": k, "count": v} for k, v in counter.most_common()]
    pd.DataFrame(descriptives).to_csv(OUT / "descriptives.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tags).to_csv(OUT / "tag_distribution.csv", index=False, encoding="utf-8-sig")

    # 4) 첫 시도 프롬프트 토큰 수(로컬 모델: 로그의 usage.prompt_tokens).
    lengths = []
    for t in (1, 2, 3):
        for m in LOCAL:
            for c in ("vanilla", "vanilla_rag", "sft", "sft_rag"):
                path = rs.source(t, m, c)
                values = []
                for record in jsonl(path):
                    if "attempts" in record:
                        usage = record["attempts"][0].get("usage") or {}
                    elif str(record.get("attempt", "")) == "1" or str(record.get("attempt_index", "")) == "0":
                        usage = record.get("usage") or {}
                    else:
                        continue
                    if isinstance(usage, dict) and usage.get("prompt_tokens"):
                        values.append(int(usage["prompt_tokens"]))
                values.sort()
                if values:
                    q = statistics.quantiles(values, n=4)
                    lengths.append({"task": t, "model": m, "condition": c, "n": len(values),
                                    "mean": round(statistics.mean(values), 1), "sd": round(statistics.pstdev(values), 1),
                                    "min": values[0], "q1": q[0], "median": q[1], "q3": q[2], "max": values[-1],
                                    "source": str(path.relative_to(ROOT))})
    pd.DataFrame(lengths).to_csv(OUT / "prompt_lengths.csv", index=False, encoding="utf-8-sig")
    notes = {"git_commit": commit, "draws": DRAWS, "format_rule": "format_v2, first attempts",
             "comparisons": len(frame), "families": frame.family.value_counts().to_dict(),
             "seed": "sentence bootstrap: random.Random(index); document bootstrap: random.Random(100000 + index)"}
    (OUT / "notes.json").write_text(json.dumps(notes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(notes, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

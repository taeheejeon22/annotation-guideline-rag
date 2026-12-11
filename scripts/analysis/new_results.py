#!/usr/bin/env python3
"""Score every finished additional run (seeds, random clauses, small training sets, GPT-6 Astra rounds).

Re-runnable at any time: runs that are missing or incomplete are skipped and listed. No generation.
Uses the same first outputs, format rule (format_v2) and scorers as the paper's tables
(through scripts/rescore_format_v2.py and scripts/analysis/reanalysis.py).

Outputs runs/additional/new_results/:
    scores.csv        one row per run found: experiment, task, model, condition, variant, metrics, format failures
    comparisons.csv   paired sentence-level bootstrap (2,000 draws) of the planned comparisons, point, CI, p
    seeds.csv         per task x model: SFT, SFT+RAG and their difference over the available seeds (mean, sd, min, max)
    astra.csv         per task: GPT-6 Astra Vanilla, Vanilla+RAG and difference over the available rounds
    host_check.csv    container vs host re-run of SFT / SFT+RAG: identical first outputs, score difference
    missing.txt       planned runs not (yet) available

    PYTHONPATH=src .venv/bin/python scripts/analysis/new_results.py
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import rescore_format_v2 as rs  # noqa: E402
import reanalysis as ra  # noqa: E402
from annotation_experiment import format_v2 as fv2  # noqa: E402

OUT = ROOT / "runs" / "additional" / "new_results"
LOCAL = ("gemma4_12b", "qwen38_27b")
TASK_METRICS = {1: ("분절", "분절·태그"), 2: ("UAS", "LAS"), 3: ("F1", "범위 F1")}
T3 = ROOT / "runs/task3/task3-ner-written-v1"
VRAG_EXP = {1: "task1-morphology-written-v4-minprompt-vrag-ev4", 2: "task2-dependency-written-v2-minprompt-vrag-ev3"}
ESFT = {1: "v4", 2: "v3"}


def counts_from(task: int, path: Path) -> dict[str, dict] | None:
    """Per-item counts of one log under the paper's format rule, or None when the run is missing or incomplete."""
    if not path.exists():
        return None
    try:
        items = rs.judged(task, path)
    except AssertionError:
        return None
    out = {}
    # 문항마다 지표의 분자·분모 개수를 만든다(reanalysis.item_counts와 같은 정의).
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
        out[item_id]["text"] = item["text"]
    return out


def local_path(task: int, model: str, condition: str, variant: str) -> Path:
    """Log of one local run. variant: '' (reported), rand, host, n1000, n5000, s23, s24."""
    if variant == "":
        return rs.source(task, model, condition)
    if task == 3:
        folder = {"rand": "test-evrand"}.get(variant, f"test-{variant}")
        return T3 / model / folder / f"{condition}_attempts.jsonl"
    if condition == "vanilla_rag":
        assert variant == "rand"
        return ROOT / f"runs/task{task}/2026-11-15/{VRAG_EXP[task]}-evrand/logs/{model}_vanilla_rag.jsonl"
    run = "sftfix-e3" if variant in ("rand", "host") else f"sftfix-e3-{variant}"
    folder = {"rand": "test-evrand", "host": "test-host"}.get(variant, "test")
    return ROOT / f"runs/task{task}/evidence_sft/{run}/{model}/{folder}/{condition}_attempts.jsonl"


def astra_path(task: int, condition: str, round_: int) -> Path:
    """GPT-6 Astra log of one round (1 = the reported run)."""
    suffix = "" if round_ == 1 else f"_r{round_}"
    if task == 3:
        return T3 / "frontier/gpt-6-astra-low" / f"test{suffix}" / condition / f"{condition}_events.jsonl"
    return ROOT / "runs/frontier_batch/gpt-6-astra-low" / f"test{suffix}" / f"task{task}_{'vanilla' if condition == 'vanilla' else 'rag'}_events.jsonl"


def main() -> None:
    """Collect every available run, score, compare, and write the output files."""
    OUT.mkdir(parents=True, exist_ok=True)
    runs, missing = {}, []
    plan = []
    for task in (1, 2, 3):
        for model in LOCAL:
            plan += [(task, model, c, "") for c in ("vanilla", "vanilla_rag", "sft", "sft_rag")]
            plan += [(task, model, "vanilla_rag", "rand"), (task, model, "sft_rag", "rand")]
            plan += [(task, model, c, v) for v in ("n1000", "n5000", "s23", "s24") for c in ("sft", "sft_rag")]
            if task in (1, 2):
                plan += [(task, model, c, "host") for c in ("sft", "sft_rag")]
    # 계획한 run마다 로그를 찾아 채점한다. 없거나 덜 끝난 run은 missing에 남긴다.
    for key in plan:
        counts = counts_from(key[0], local_path(*key))
        (runs.__setitem__(key, counts) if counts else missing.append(key))
    for task in (1, 2, 3):
        for condition in ("vanilla", "vanilla_rag"):
            for round_ in (1, 2, 3):
                key = (task, "gpt-6-astra", condition, f"r{round_}")
                path = astra_path(task, condition, round_)
                counts = counts_from(task, path) if round_ > 1 else counts_from(task, rs.source(task, "gpt-6-astra", condition))
                (runs.__setitem__(key, counts) if counts else missing.append(key))
    ids = {t: sorted(next(v for k, v in runs.items() if k[0] == t)) for t in (1, 2, 3)}

    rows = []
    for (task, model, condition, variant), counts in runs.items():
        row = {"task": task, "model": model, "condition": condition, "variant": variant or "reported",
               "format_failures": sum(not c["format_ok"] for c in counts.values())}
        for name in TASK_METRICS[task]:
            row[name] = round(ra.metric(counts, ids[task], name), 2)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False, encoding="utf-8-sig")

    # 비교 목록: (묶음, 과제, 모델, a, b). b - a를 낸다.
    comparisons = []
    for task in (1, 2, 3):
        for model in LOCAL:
            r = lambda c, v="": (task, model, c, v)  # noqa: E731
            comparisons += [("무작위 조항", task, model, r("vanilla"), r("vanilla_rag", "rand")),
                            ("무작위 조항", task, model, r("vanilla_rag", "rand"), r("vanilla_rag")),
                            ("무작위 조항", task, model, r("sft"), r("sft_rag", "rand")),
                            ("무작위 조항", task, model, r("sft_rag", "rand"), r("sft_rag"))]
            for size in ("n1000", "n5000"):
                comparisons += [(f"소규모 SFT {size}", task, model, r("sft", size), r("sft_rag", size)),
                                (f"소규모 SFT {size}", task, model, r("vanilla_rag"), r("sft", size)),
                                (f"소규모 SFT {size}", task, model, r("sft", size), r("sft"))]
            for seed in ("s23", "s24"):
                comparisons.append((f"시드 {seed}", task, model, r("sft", seed), r("sft_rag", seed)))
            if task in (1, 2):
                comparisons += [("호스트 재실행", task, model, r("sft"), r("sft", "host")),
                                ("호스트 재실행", task, model, r("sft_rag"), r("sft_rag", "host")),
                                ("호스트 재실행", task, model, r("sft", "host"), r("sft_rag", "host")),
                                ("호스트 재실행", task, model, r("sft", "host"), r("sft_rag", "rand"))]
        for round_ in ("r2", "r3"):
            comparisons.append((f"Astra {round_}", task, "gpt-6-astra", (task, "gpt-6-astra", "vanilla", round_),
                                (task, "gpt-6-astra", "vanilla_rag", round_)))
    out = []
    # 두 run이 모두 있을 때만 대응 부트스트랩을 돈다. 시드는 비교 순번.
    for index, (family, task, model, a, b) in enumerate(comparisons):
        if a not in runs or b not in runs:
            continue
        for name in TASK_METRICS[task]:
            point, low, high, p = ra.bootstrap(runs[a], runs[b], ids[task], name, None, seed=index)
            out.append({"family": family, "task": task, "model": model, "b": f"{b[2]}[{b[3] or 'reported'}]",
                        "a": f"{a[2]}[{a[3] or 'reported'}]", "metric": name, "diff_pp": round(point, 2),
                        "ci_low": round(low, 2), "ci_high": round(high, 2), "p": p,
                        "significant": not (low <= 0 <= high)})
    pd.DataFrame(out).to_csv(OUT / "comparisons.csv", index=False, encoding="utf-8-sig")

    # 시드별 요약: 시드 22(보고된 run), 23, 24 가운데 있는 것.
    seeds = []
    for task in (1, 2, 3):
        for model in LOCAL:
            for name in TASK_METRICS[task]:
                values = {}
                for seed, variant in (("22", ""), ("23", "s23"), ("24", "s24")):
                    s, sr = runs.get((task, model, "sft", variant)), runs.get((task, model, "sft_rag", variant))
                    if s and sr:
                        values[seed] = (ra.metric(s, ids[task], name), ra.metric(sr, ids[task], name))
                if not values:
                    continue
                diffs = [b - a for a, b in values.values()]
                line = {"task": task, "model": model, "metric": name, "seeds": ",".join(values),
                        "sft_mean": round(statistics.mean(a for a, _ in values.values()), 2),
                        "sft_rag_mean": round(statistics.mean(b for _, b in values.values()), 2),
                        "diff_mean": round(statistics.mean(diffs), 2), "diff_min": round(min(diffs), 2),
                        "diff_max": round(max(diffs), 2), "same_sign": all(d < 0 for d in diffs) or all(d > 0 for d in diffs)}
                if len(values) > 1:
                    line["sft_sd"] = round(statistics.stdev(a for a, _ in values.values()), 2)
                    line["diff_sd"] = round(statistics.stdev(diffs), 2)
                seeds.append(line)
    pd.DataFrame(seeds).to_csv(OUT / "seeds.csv", index=False, encoding="utf-8-sig")

    astra = []
    for task in (1, 2, 3):
        for name in TASK_METRICS[task]:
            rounds = {r: (ra.metric(runs[(task, "gpt-6-astra", "vanilla", r)], ids[task], name),
                          ra.metric(runs[(task, "gpt-6-astra", "vanilla_rag", r)], ids[task], name))
                      for r in ("r1", "r2", "r3") if (task, "gpt-6-astra", "vanilla", r) in runs
                      and (task, "gpt-6-astra", "vanilla_rag", r) in runs}
            if not rounds:
                continue
            v = [a for a, _ in rounds.values()]
            vr = [b for _, b in rounds.values()]
            d = [b - a for a, b in rounds.values()]
            astra.append({"task": task, "metric": name, "rounds": ",".join(rounds),
                          **{f"V_{r}": round(a, 2) for r, (a, _) in rounds.items()},
                          **{f"VR_{r}": round(b, 2) for r, (_, b) in rounds.items()},
                          "V_mean": round(statistics.mean(v), 2), "VR_mean": round(statistics.mean(vr), 2),
                          "diff_mean": round(statistics.mean(d), 2),
                          "V_sd": round(statistics.stdev(v), 2) if len(v) > 1 else None,
                          "diff_sd": round(statistics.stdev(d), 2) if len(d) > 1 else None})
    pd.DataFrame(astra).to_csv(OUT / "astra.csv", index=False, encoding="utf-8-sig")

    host = []
    for task in (1, 2):
        for model in LOCAL:
            for condition in ("sft", "sft_rag"):
                a, b = runs.get((task, model, condition, "")), runs.get((task, model, condition, "host"))
                if not (a and b):
                    continue
                same = sum(a[i]["text"] == b[i]["text"] for i in ids[task])
                line = {"task": task, "model": model, "condition": condition, "items": len(ids[task]),
                        "identical_first_outputs": same}
                for name in TASK_METRICS[task]:
                    line[f"{name}_reported"] = round(ra.metric(a, ids[task], name), 2)
                    line[f"{name}_host"] = round(ra.metric(b, ids[task], name), 2)
                host.append(line)
    pd.DataFrame(host).to_csv(OUT / "host_check.csv", index=False, encoding="utf-8-sig")
    (OUT / "missing.txt").write_text("\n".join(" ".join(map(str, m)) for m in missing) + "\n", encoding="utf-8")
    print(f"runs scored {len(runs)}, missing {len(missing)}, comparisons {len(out)} -> {OUT}")


if __name__ == "__main__":
    main()

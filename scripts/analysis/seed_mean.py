#!/usr/bin/env python3
"""Table 8 (표8), Table A1 (표A1) and SFT vs frontier with SFT and SFT+RAG averaged over training seeds 22, 23, 24.

The tables report S and SR as the mean of the three training seeds, with the difference and its CI from a
paired bootstrap that resamples sentences (or documents) once per draw and averages the metric of the three
seed runs on that sample. GPT-6 Astra V and VR are averaged over its three rounds in the same way. Vanilla,
Vanilla+RAG (local) and GPT-5.6 Sol are single deterministic runs. Holm adjustment within each table family.
No generation; same first outputs, format rule (format_v2) and scorers as the paper
(through new_results.counts_from and reanalysis.METRICS). Per-seed values are Table A4.

Outputs runs/additional/seed_mean/:
    scores.csv       per task x model x condition x metric: mean over runs, sd, the run values
    comparisons.csv  per comparison: point, sentence-level CI and p, document-level CI and p, Holm within family
    notes.json       settings

    PYTHONPATH=src .venv/bin/python scripts/analysis/seed_mean.py
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import new_results as nr  # noqa: E402
import reanalysis as ra  # noqa: E402
import rescore_format_v2 as rs  # noqa: E402

OUT = ROOT / "runs" / "additional" / "seed_mean"
DRAWS = ra.DRAWS
LOCAL = ("gemma4_12b", "qwen38_27b")
MAIN = ("분절", "분절·태그", "UAS", "LAS", "F1", "범위 F1")
PR = ("정밀도", "재현율")


def load_runs() -> dict:
    """(task, model, condition) -> list of per-item count dicts (one per seed or round)."""
    runs = {}
    for t in (1, 2, 3):
        for m in LOCAL:
            for c in ("vanilla", "vanilla_rag"):
                runs[(t, m, c)] = [nr.counts_from(t, nr.local_path(t, m, c, ""))]
            for c in ("sft", "sft_rag"):
                runs[(t, m, c)] = [nr.counts_from(t, nr.local_path(t, m, c, v)) for v in ("", "s23", "s24")]
        for c in ("vanilla", "vanilla_rag"):
            runs[(t, "gpt-5.6-sol", c)] = [nr.counts_from(t, rs.source(t, "gpt-5.6-sol", c))]
            runs[(t, "gpt-6-astra", c)] = [nr.counts_from(t, rs.source(t, "gpt-6-astra", c))] + \
                [nr.counts_from(t, nr.astra_path(t, c, r)) for r in (2, 3)]
    bad = [k for k, v in runs.items() if any(x is None for x in v)]
    assert not bad, f"missing runs: {bad}"
    return runs


def arrays(counts: dict, ids: list[str], name: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Numerator and denominator per item for one metric, aligned to ids."""
    _, key, kind = ra.METRICS[name]
    num = np.array([counts[i][key] for i in ids], dtype=float)
    if kind == "n_words":
        den = np.array([counts[i]["n_words"] for i in ids], dtype=float)
    elif kind == "p":
        den = np.array([counts[i]["n_pred"] for i in ids], dtype=float)
    elif kind == "r":
        den = np.array([counts[i]["n_gold"] for i in ids], dtype=float)
    else:  # f1: 2 * correct / (pred + gold)
        num = 2 * num
        den = np.array([counts[i]["n_pred"] + counts[i]["n_gold"] for i in ids], dtype=float)
    return num, den, kind


def value(num: np.ndarray, den: np.ndarray, kind: str, idx: np.ndarray | None = None) -> float:
    """Metric (%) over all items or over a resample given as an index array (repeats allowed)."""
    n, d = (num.sum(), den.sum()) if idx is None else (num[idx].sum(), den[idx].sum())
    if d == 0:
        return 100.0 if kind == "f1" else 0.0
    return 100 * n / d


def mean_metric(series: list[tuple], idx: np.ndarray | None = None) -> float:
    """Mean over runs (seeds or rounds) of the metric on the same items."""
    return float(np.mean([value(n, d, k, idx) for n, d, k in series]))


def boot(a: list[tuple], b: list[tuple], n_items: int, groups: list[np.ndarray] | None, seed: int) -> tuple:
    """mean(b) - mean(a): (low, high, p). Each draw resamples once and scores every run on the same sample."""
    rng = np.random.default_rng(seed)
    diffs = np.empty(DRAWS)
    for k in range(DRAWS):
        if groups is None:
            idx = rng.integers(0, n_items, n_items)
        else:
            pick = rng.integers(0, len(groups), len(groups))
            idx = np.concatenate([groups[g] for g in pick])
        diffs[k] = mean_metric(b, idx) - mean_metric(a, idx)
    diffs.sort()
    low, high = diffs[int(0.025 * DRAWS)], diffs[int(0.975 * DRAWS) - 1]
    le, ge = int((diffs <= 0).sum()), int((diffs >= 0).sum())
    p = min(1.0, (1 + 2 * min(le, ge)) / (DRAWS + 1))
    return float(low), float(high), p


def main() -> None:
    """Score, compare, adjust, write."""
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    ids = {t: sorted(runs[(t, "gemma4_12b", "vanilla")][0]) for t in (1, 2, 3)}
    for key, series in runs.items():
        assert all(sorted(s) == ids[key[0]] for s in series), key
    documents = {t: defaultdict(list) for t in (1, 2, 3)}
    for t in (1, 2, 3):
        position = {i: n for n, i in enumerate(ids[t])}
        for row in ra.jsonl(ra.DATA[t] / "inputs_test.jsonl"):
            if row["item_id"] in position:
                documents[t][row["document_id"]].append(position[row["item_id"]])
    groups = {t: [np.array(v) for v in documents[t].values()] for t in (1, 2, 3)}

    def series(t: int, m: str, c: str, name: str) -> list[tuple]:
        return [arrays(counts, ids[t], name) for counts in runs[(t, m, c)]]

    # 점수표: 평균, 표준편차, 회차별 값.
    rows = []
    for (t, m, c), _ in runs.items():
        for name in MAIN + (PR if t == 3 else ()):
            if ra.METRICS[name][0] != t:
                continue
            vals = [value(*s) for s in series(t, m, c, name)]
            rows.append({"task": t, "model": m, "condition": c, "metric": name, "runs": len(vals),
                         "mean": round(statistics.mean(vals), 2),
                         "sd": round(statistics.stdev(vals), 2) if len(vals) > 1 else None,
                         "values": " / ".join(f"{v:.2f}" for v in vals)})
    pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False, encoding="utf-8-sig")

    # 비교 목록. (묶음, 과제, 누구, (a 모델, a 조건), (b 모델, b 조건), 지표). b - a.
    plan = []
    for m in LOCAL:
        for name in MAIN:
            t = ra.METRICS[name][0]
            plan += [("표8", t, m, (m, "vanilla"), (m, "vanilla_rag"), name),
                     ("표8", t, m, (m, "sft"), (m, "sft_rag"), name),
                     ("표8", t, m, (m, "vanilla_rag"), (m, "sft"), name)]
        for name in PR:
            plan += [("표A1", 3, m, (m, "vanilla"), (m, "vanilla_rag"), name),
                     ("표A1", 3, m, (m, "sft"), (m, "sft_rag"), name)]
    for f in ("gpt-5.6-sol", "gpt-6-astra"):
        for name in MAIN:
            plan.append(("표8", ra.METRICS[name][0], f, (f, "vanilla"), (f, "vanilla_rag"), name))
        for name in PR:
            plan.append(("표A1", 3, f, (f, "vanilla"), (f, "vanilla_rag"), name))
    for m in LOCAL:
        for f in ("gpt-5.6-sol", "gpt-6-astra"):
            for name in MAIN:
                plan.append(("SFT대프론티어", ra.METRICS[name][0], f"{m} vs {f}", (f, "vanilla_rag"), (m, "sft"), name))

    out = []
    for index, (family, t, who, (ma, ca), (mb, cb), name) in enumerate(plan):
        a, b = series(t, ma, ca, name), series(t, mb, cb, name)
        point = mean_metric(b) - mean_metric(a)
        lo, hi, p = boot(a, b, len(ids[t]), None, seed=index)
        dlo, dhi, dp = boot(a, b, len(ids[t]), groups[t], seed=10_000 + index)
        out.append({"family": family, "task": t, "who": who, "comparison": f"{mb}:{cb} - {ma}:{ca}", "metric": name,
                    "runs_a": len(a), "runs_b": len(b), "diff_pp": round(point, 2), "ci_low": round(lo, 2),
                    "ci_high": round(hi, 2), "p": p, "doc_ci_low": round(dlo, 2), "doc_ci_high": round(dhi, 2), "doc_p": dp})
        print(f"[{index + 1}/{len(plan)}] {family} {who} {name} {cb}-{ca}: {point:+.2f} [{lo:.2f}, {hi:.2f}] p={p:.4f}", flush=True)
    frame = pd.DataFrame(out)
    for column in ("p", "doc_p"):
        frame[f"{column}_holm"] = 0.0
        for _, part in frame.groupby("family"):
            frame.loc[part.index, f"{column}_holm"] = ra.holm(part[column].tolist())
        frame[f"sig_{column}"] = frame[column] < 0.05
        frame[f"sig_{column}_holm"] = frame[f"{column}_holm"] < 0.05
    frame.to_csv(OUT / "comparisons.csv", index=False, encoding="utf-8-sig")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (OUT / "notes.json").write_text(json.dumps({
        "commit": commit, "draws": DRAWS, "seeds_sft": [22, 23, 24], "astra_rounds": [1, 2, 3],
        "rng": "numpy default_rng(comparison index); document level index + 10000",
        "families": frame.family.value_counts().to_dict()}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", len(frame), "comparisons ->", OUT)
    print(frame.groupby("family")[["sig_p", "sig_p_holm", "sig_doc_p_holm"]].sum().to_string())


if __name__ == "__main__":
    main()

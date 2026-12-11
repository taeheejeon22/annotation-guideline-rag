#!/usr/bin/env python3
"""Table 9: Kiwi baseline vs SFT as the mean of training seeds 22/23/24.

Scoring rules are imported from kiwi_baseline.py unchanged (MM merge, NF/NV exclusion, normalization
levels). Kiwi analyses are the frozen kiwi_tokens_test.jsonl (kiwipiepy 0.23.2).

Bootstrap: resample the 1,250 test items (or the documents) once per draw, score Kiwi and each seed run on
that sample with eojeol weighting, average the three seed runs, take SFT - Kiwi. 2,000 draws, numpy
default_rng(60000 + index) (sentence) / 70000 + index (document). Two-sided p as in reanalysis.py.
Holm within each normalization level (4 comparisons: 2 models x 2 metrics).

Outputs runs/additional/kiwi_baseline/seed_mean.json

    cd scripts/analysis && PYTHONPATH=../../src ../../.venv/bin/python kiwi_seedmean.py
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

import kiwi_baseline as kb
from annotation_experiment.task1_morphology_v2 import parse_analysis

SEEDS = {"22": "sftfix-e3", "23": "sftfix-e3-s23", "24": "sftfix-e3-s24"}
MODELS = ("gemma4_12b", "qwen38_27b")
DRAWS = 2000


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, prev = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = prev
    return adj


def main() -> None:
    rows = kb.read_jsonl(kb.DATA / "inputs_test.jsonl")
    order = [r["item_id"] for r in rows]
    inputs = {r["item_id"]: r["input"]["eojeols"] for r in rows}
    doc_of = {r["item_id"]: r["document_id"] for r in rows}
    gold = {r["item_id"]: parse_analysis(json.dumps(r["analyses"], ensure_ascii=False), expected_words=len(inputs[r["item_id"]]))
            for r in kb.read_jsonl(kb.DATA / "gold_test.jsonl")}
    keep = {i: [k for k, w in enumerate(gold[i]) if not any(t in kb.EXCLUDE_GOLD_TAGS for _, t in w)] for i in order}
    kiwi = {r["item_id"]: r for r in kb.read_jsonl(kb.OUT / "kiwi_tokens_test.jsonl")}
    preds = {"kiwi": [{i: kb.kiwi_words(kiwi[i], inputs[i])[0] for i in order}]}
    failures = {}
    for m in MODELS:
        preds[m] = []
        for seed, run in SEEDS.items():
            path = kb.ROOT / f"runs/task1/evidence_sft/{run}/{m}/test/sft_events.jsonl"
            events = {e["item_id"]: e for e in kb.read_jsonl(path)}
            one, bad = {}, 0
            for i in order:
                try:
                    one[i] = parse_analysis(events[i].get("analysis_first") or "", expected_words=len(inputs[i]))
                except ValueError:
                    one[i], bad = None, bad + 1
            preds[m].append(one)
            failures[f"{m} seed {seed}"] = bad
    n_words = np.array([len(keep[i]) for i in order], dtype=float)
    docs = defaultdict(list)
    for n, i in enumerate(order):
        docs[doc_of[i]].append(n)
    groups = [np.array(v) for v in docs.values()]
    result = {"items": len(order), "scored_eojeols": int(n_words.sum()), "sft_format_failures": failures,
              "seeds": list(SEEDS), "draws": DRAWS, "levels": {}}
    index = 0
    for level in kb.LEVELS:
        counts = {}  # system -> list over runs of (seg array, full array)
        for name, runs in preds.items():
            counts[name] = []
            for run in runs:
                seg, full = [], []
                for i in order:
                    s = f = 0
                    p = run[i]
                    if p is not None:
                        for k in keep[i]:
                            g, q = kb.normalize(gold[i][k], level), kb.normalize(p[k], level)
                            s += [x for x, _ in g] == [x for x, _ in q]
                            f += g == q
                    seg.append(s)
                    full.append(f)
                counts[name].append((np.array(seg, float), np.array(full, float)))
        line = {"scores": {}, "comparisons": []}
        for name, runs in counts.items():
            line["scores"][name] = {"seg": [round(r[0].sum() / n_words.sum() * 100, 4) for r in runs],
                                    "full": [round(r[1].sum() / n_words.sum() * 100, 4) for r in runs]}
        comps = []
        for m in MODELS:
            for slot, metric in ((0, "분절"), (1, "분절·태그")):
                def diff(idx):
                    w = n_words[idx].sum()
                    sft = np.mean([r[slot][idx].sum() / w for r in counts[m]])
                    return (sft - counts["kiwi"][0][slot][idx].sum() / w) * 100
                point = diff(np.arange(len(order)))
                out = {"model": m, "metric": metric, "diff_pp": round(float(point), 4)}
                for unit, base in (("sentence", 60000), ("document", 70000)):
                    rng = np.random.default_rng(base + index)
                    draws = []
                    for _ in range(DRAWS):
                        if unit == "sentence":
                            idx = rng.integers(0, len(order), len(order))
                        else:
                            idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
                        draws.append(diff(idx))
                    draws = np.sort(np.array(draws))
                    lo, hi = draws[int(0.025 * DRAWS)], draws[int(0.975 * DRAWS) - 1]
                    p = (1 + 2 * min((draws <= 0).sum(), (draws >= 0).sum())) / (DRAWS + 1)
                    out[unit] = {"ci95": [round(float(lo), 2), round(float(hi), 2)], "p": float(p)}
                comps.append(out)
                index += 1
        for unit in ("sentence", "document"):
            adj = holm([c[unit]["p"] for c in comps])
            for c, a in zip(comps, adj):
                c[unit]["p_holm"] = a
                c[unit]["significant_holm"] = a < 0.05
        line["comparisons"] = comps
        result["levels"][level] = line
    (kb.OUT / "seed_mean.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

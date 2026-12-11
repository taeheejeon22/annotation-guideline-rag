#!/usr/bin/env python3
"""Document-level (cluster) bootstrap for Table 10 / A5 (random clauses) and Table 12 / A6 (smaller training sets).

The other tables get it from reanalysis.py, seed_mean.py and raft_table.py. This adds the two remaining
tables with the same scorers, format rule (format_v2) and bootstrap as seed_mean.py / raft_table.py.
No generation.

    표10      48 comparisons (one family): VR[rand]-V, VR-VR[rand], SR[rand]-S, SR-SR[rand]; all seed-22 runs,
              as in new_results.py.
    표12 n    36 comparisons per size (n1000, n5000; one family each): SR(size)-S(size), S(size)-VR,
              S(10,000)-S(size). S(10,000) is the mean of training seeds 22/23/24.

Outputs runs/additional/cluster_extra/{comparisons.csv, notes.json}

    cd scripts/analysis && PYTHONPATH=../../src ../../.venv/bin/python cluster_extra.py
"""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict

import numpy as np
import pandas as pd

import seed_mean as sm
from seed_mean import nr, ra

OUT = sm.ROOT / "runs" / "additional" / "cluster_extra"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    need = set()
    plan = []  # (family, task, model, a_key, b_key, metric); difference is b - a
    for m in sm.LOCAL:
        for name in sm.MAIN:
            t = ra.METRICS[name][0]
            k = lambda c, v="": (t, m, c, v)  # noqa: E731
            plan += [("표10", t, m, k("vanilla"), k("vanilla_rag", "rand"), name),
                     ("표10", t, m, k("vanilla_rag", "rand"), k("vanilla_rag"), name),
                     ("표10", t, m, k("sft"), k("sft_rag", "rand"), name),
                     ("표10", t, m, k("sft_rag", "rand"), k("sft_rag"), name)]
            for size in ("n1000", "n5000"):
                plan += [(f"표12 {size}", t, m, k("sft", size), k("sft_rag", size), name),
                         (f"표12 {size}", t, m, k("vanilla_rag"), k("sft", size), name),
                         (f"표12 {size}", t, m, k("sft", size), k("sft", "mean3"), name)]
    for _, _, _, a, b, _ in plan:
        need |= {a, b}
    runs = {}
    for (t, m, c, v) in sorted(need):
        variants = ("", "s23", "s24") if v == "mean3" else (v,)
        runs[(t, m, c, v)] = [nr.counts_from(t, nr.local_path(t, m, c, x)) for x in variants]
    missing = [k for k, s in runs.items() if any(x is None for x in s)]
    assert not missing, missing
    ids = {t: sorted(runs[(t, "gemma4_12b", "vanilla", "")][0]) for t in (1, 2, 3)}
    for key, series in runs.items():
        assert all(sorted(s) == ids[key[0]] for s in series), key
    documents = {t: defaultdict(list) for t in (1, 2, 3)}
    for t in (1, 2, 3):
        position = {i: n for n, i in enumerate(ids[t])}
        for row in ra.jsonl(ra.DATA[t] / "inputs_test.jsonl"):
            if row["item_id"] in position:
                documents[t][row["document_id"]].append(position[row["item_id"]])
    groups = {t: [np.array(v) for v in documents[t].values()] for t in (1, 2, 3)}

    out = []
    for index, (family, t, m, ka, kb, name) in enumerate(plan):
        a = [sm.arrays(c, ids[t], name) for c in runs[ka]]
        b = [sm.arrays(c, ids[t], name) for c in runs[kb]]
        point = sm.mean_metric(b) - sm.mean_metric(a)
        lo, hi, p = sm.boot(a, b, len(ids[t]), None, seed=40_000 + index)
        dlo, dhi, dp = sm.boot(a, b, len(ids[t]), groups[t], seed=50_000 + index)
        label = lambda key: f"{key[2]}[{key[3] or 'reported'}]"  # noqa: E731
        out.append({"family": family, "task": t, "model": m, "b": label(kb), "a": label(ka), "metric": name,
                    "runs_a": len(a), "runs_b": len(b), "diff_pp": round(point, 4), "ci_low": round(lo, 2),
                    "ci_high": round(hi, 2), "p": p, "doc_ci_low": round(dlo, 2), "doc_ci_high": round(dhi, 2),
                    "doc_p": dp})
        print(f"[{index + 1}/{len(plan)}] {family} {m} {name} {label(kb)}-{label(ka)}: {point:+.2f} "
              f"[{lo:.2f}, {hi:.2f}] doc [{dlo:.2f}, {dhi:.2f}]", flush=True)
    frame = pd.DataFrame(out)
    parts = []
    for family, part in frame.groupby("family", sort=False):
        part = part.copy()
        for column in ("p", "doc_p"):
            part[f"{column}_holm"] = ra.holm(part[column].tolist())
            part[f"sig_{column}"] = part[column] < 0.05
            part[f"sig_{column}_holm"] = part[f"{column}_holm"] < 0.05
        parts.append(part)
    frame = pd.concat(parts)
    frame.to_csv(OUT / "comparisons.csv", index=False, encoding="utf-8-sig")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=sm.ROOT, capture_output=True, text=True).stdout.strip()
    (OUT / "notes.json").write_text(json.dumps({
        "commit": commit, "draws": sm.DRAWS, "families": "표10 (48), 표12 n1000 (36), 표12 n5000 (36); Holm within each",
        "rng": "numpy default_rng(40000 + index); document level 50000 + index",
        "sft_10000": "mean of training seeds 22/23/24", "other_runs": "single run, seed 22"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", len(frame), "->", OUT)
    print(frame.groupby("family", sort=False)[["sig_p", "sig_p_holm", "sig_doc_p", "sig_doc_p_holm"]].sum().to_string())


if __name__ == "__main__":
    main()

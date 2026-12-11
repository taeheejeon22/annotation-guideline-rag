#!/usr/bin/env python3
"""Table 11 (RAFT) on all six metrics, with SFT as the mean of training seeds 22/23/24.

RAFT and RAFT+RAG are single runs (seed 22). Comparisons: RAFT+RAG - RAFT, RAFT+RAG - SFT(seed mean),
RAFT - SFT(seed mean). Same scorers, format rule (format_v2) and bootstrap as seed_mean.py (resample once
per draw, average the seed runs on that sample). Holm within this table (one family).

Outputs runs/additional/raft_table/{scores.csv, comparisons.csv, notes.json}

    PYTHONPATH=src .venv/bin/python scripts/analysis/raft_table.py
"""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict

import numpy as np
import pandas as pd

import seed_mean as sm
from seed_mean import nr, ra, rs

OUT = sm.ROOT / "runs" / "additional" / "raft_table"


def main() -> None:
    """Score, compare, adjust, write."""
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {}
    for t in (1, 2, 3):
        for m in sm.LOCAL:
            runs[(t, m, "sft")] = [nr.counts_from(t, nr.local_path(t, m, "sft", v)) for v in ("", "s23", "s24")]
            for c in ("raft", "raft_rag"):
                runs[(t, m, c)] = [nr.counts_from(t, rs.source(t, m, c))]
    assert not [k for k, v in runs.items() if any(x is None for x in v)]
    ids = {t: sorted(runs[(t, "gemma4_12b", "sft")][0]) for t in (1, 2, 3)}
    for key, series in runs.items():
        assert all(sorted(s) == ids[key[0]] for s in series), key
    documents = {t: defaultdict(list) for t in (1, 2, 3)}
    for t in (1, 2, 3):
        position = {i: n for n, i in enumerate(ids[t])}
        for row in ra.jsonl(ra.DATA[t] / "inputs_test.jsonl"):
            if row["item_id"] in position:
                documents[t][row["document_id"]].append(position[row["item_id"]])
    groups = {t: [np.array(v) for v in documents[t].values()] for t in (1, 2, 3)}

    def series(t, m, c, name):
        return [sm.arrays(counts, ids[t], name) for counts in runs[(t, m, c)]]

    rows, out = [], []
    plan = []
    for m in sm.LOCAL:
        for name in sm.MAIN:
            t = ra.METRICS[name][0]
            for c in ("sft", "raft", "raft_rag"):
                vals = [sm.value(*s) for s in series(t, m, c, name)]
                rows.append({"task": t, "model": m, "condition": c, "metric": name, "runs": len(vals),
                             "mean": round(float(np.mean(vals)), 4), "values": " / ".join(f"{v:.4f}" for v in vals)})
            plan += [(t, m, "raft", "raft_rag", name), (t, m, "sft", "raft_rag", name), (t, m, "sft", "raft", name)]
    pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False, encoding="utf-8-sig")
    for index, (t, m, ca, cb, name) in enumerate(plan):
        a, b = series(t, m, ca, name), series(t, m, cb, name)
        point = sm.mean_metric(b) - sm.mean_metric(a)
        lo, hi, p = sm.boot(a, b, len(ids[t]), None, seed=20_000 + index)
        dlo, dhi, dp = sm.boot(a, b, len(ids[t]), groups[t], seed=30_000 + index)
        out.append({"task": t, "model": m, "comparison": f"{cb} - {ca}", "metric": name, "runs_a": len(a),
                    "runs_b": len(b), "diff_pp": round(point, 4), "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                    "p": p, "doc_ci_low": round(dlo, 2), "doc_ci_high": round(dhi, 2), "doc_p": dp})
        print(f"[{index + 1}/{len(plan)}] {m} {name} {cb}-{ca}: {point:+.2f} [{lo:.2f}, {hi:.2f}] p={p:.4f}", flush=True)
    frame = pd.DataFrame(out)
    for column in ("p", "doc_p"):
        frame[f"{column}_holm"] = ra.holm(frame[column].tolist())
        frame[f"sig_{column}"] = frame[column] < 0.05
        frame[f"sig_{column}_holm"] = frame[f"{column}_holm"] < 0.05
    frame.to_csv(OUT / "comparisons.csv", index=False, encoding="utf-8-sig")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=sm.ROOT, capture_output=True, text=True).stdout.strip()
    (OUT / "notes.json").write_text(json.dumps({
        "commit": commit, "draws": sm.DRAWS, "seeds_sft": [22, 23, 24], "raft": "single run, seed 22",
        "rng": "numpy default_rng(20000 + index); document level 30000 + index", "family": "whole table (Holm)",
        "n_comparisons": len(frame)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", len(frame), "->", OUT)
    print(frame.groupby("comparison")[["sig_p", "sig_p_holm", "sig_doc_p_holm"]].sum().to_string())


if __name__ == "__main__":
    main()

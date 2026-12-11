#!/usr/bin/env python3
"""Build lists/ids_*.tsv and lists/clauses_*.tsv from a checkout holding the frozen data and evidence.

Reads <repo_root> only. Writes only to <out_dir>. No corpus text and no guideline
text is written: only IDs, clause numbers, modes, character counts and SHA-256 hashes.

Usage: python3 build_id_clause_lists.py <repo_root> <out_dir>
"""
import ast
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

from clause_heads import presented_sections

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

SUBSET_SEED = 20261115  # src/annotation_experiment/variants.py
SUBSET_SIZES = (1000, 5000)

TASKS = {
    "morphology": {
        "data": ROOT / "data/task1/morphology-written-v3-json-eojeols",
        "evidence": ROOT / "runs/task1/evidence_sft/v4",
    },
    "dependency": {
        "data": ROOT / "data/task2/dependency-written-v1",
        "evidence": ROOT / "runs/task2/evidence_sft/v3",
    },
    "ner": {
        "data": ROOT / "data/task3/ner-written-v1",
        "evidence": ROOT / "data/task3/ner-written-v1/evidence/v2",
    },
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return list(ast.literal_eval(value))
    return list(value)


def subset_ids(rows, n):
    """Same as variants.nested_subset: first n of one fixed permutation."""
    order = list(range(len(rows)))
    random.Random(SUBSET_SEED).shuffle(order)
    return {rows[i]["item_id"] for i in order[:n]}


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


report = {"subset_seed": SUBSET_SEED, "tasks": {}}

for task, cfg in TASKS.items():
    info = {"source_files": {}}
    # 1. ID list
    sft_train = read_jsonl(cfg["data"] / "sft_train.jsonl")
    subsets = {n: subset_ids(sft_train, n) for n in SUBSET_SIZES}
    assert all(len(s) == n for n, s in subsets.items())
    assert subsets[1000] <= subsets[5000]
    id_rows = []
    for split in ("train", "dev", "test"):
        src = cfg["data"] / f"inputs_{split}.jsonl"
        info["source_files"][str(src.relative_to(ROOT))] = sha256_file(src)
        for row in read_jsonl(src):
            sids = row.get("sentence_ids") or [row["sentence_id"]]
            if split == "train":
                smallest = 1000 if row["item_id"] in subsets[1000] else 5000 if row["item_id"] in subsets[5000] else 10000
            else:
                smallest = ""
            id_rows.append({
                "split": split,
                "item_id": row["item_id"],
                "document_id": row["document_id"],
                "sentence_ids": ";".join(sids),
                "n_sentences": len(sids),
                "smallest_train_subset": smallest,
            })
    train_ids = {r["item_id"] for r in id_rows if r["split"] == "train"}
    assert {r["item_id"] for r in sft_train} == train_ids, "sft_train and inputs_train differ"
    with open(OUT / f"ids_{task}.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(id_rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(id_rows)
    info["ids"] = {s: sum(r["split"] == s for r in id_rows) for s in ("train", "dev", "test")}
    info["multi_sentence_items"] = {s: sum(r["split"] == s and r["n_sentences"] > 1 for r in id_rows) for s in ("train", "dev", "test")}
    info["documents"] = {s: len({r["document_id"] for r in id_rows if r["split"] == s}) for s in ("train", "dev", "test")}

    # 2. clause lists
    split_ids = {s: {r["item_id"] for r in id_rows if r["split"] == s} for s in ("train", "dev", "test")}
    files = [("train", "selected", cfg["evidence"] / "evidence_train.jsonl"),
             ("dev", "selected", cfg["evidence"] / "evidence_dev.jsonl"),
             ("test", "selected", cfg["evidence"] / "evidence_test.jsonl"),
             ("test", "random", cfg["evidence"] / "variants/rand/evidence_test.jsonl")]
    clause_rows = []
    info["clause_counts"] = {}
    for split, condition, path in files:
        if not path.is_file():
            info["clause_counts"][f"{split}/{condition}"] = "missing"
            continue
        info["source_files"][str(path.relative_to(ROOT))] = sha256_file(path)
        recs = read_jsonl(path)
        got = {r["item_id"] for r in recs}
        assert got == split_ids[split], (task, split, condition, len(got), len(split_ids[split]))
        for r in recs:
            text = r.get("evidence_text") or ""
            if text and r.get("evidence_sha256"):
                assert hashlib.sha256(text.encode("utf-8")).hexdigest() == r["evidence_sha256"], (task, r["item_id"])
            logged = [str(x) for x in as_list(r.get("sections"))]
            blocks, shown = presented_sections(text) if text else ([], [])
            if task == "ner" and condition == "random":
                # 무작위 조건의 로그 sections는 뽑은 단위 번호다. 글에는 그 단위의 하위 조항도 들어간다.
                assert set(logged) <= set(blocks), (task, r["item_id"])
                units = logged
            else:
                # 로그 sections는 조항 블록 번호다(과제 1의 하위 조항은 블록 안에 들어가 로그에 없다).
                assert set(logged) == set(blocks), (task, split, condition, r["item_id"])
                units = [str(x) for x in as_list(r.get("units"))]
            clause_rows.append({
                "split": split,
                "condition": condition,
                "item_id": r["item_id"],
                "mode": r.get("mode", ""),
                "units": ";".join(units),
                "sections": ";".join(shown),
                "evidence_chars": r.get("evidence_chars", len(text)),
                "evidence_sha256": r.get("evidence_sha256", ""),
            })
        info["clause_counts"][f"{split}/{condition}"] = len(recs)
    fields = ["split", "condition", "item_id", "mode", "units", "sections", "evidence_chars", "evidence_sha256"]
    if task != "ner":
        fields.remove("units")
        for r in clause_rows:
            r.pop("units")
    with open(OUT / f"clauses_{task}.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(clause_rows)
    modes = {}
    for r in clause_rows:
        k = f'{r["split"]}/{r["condition"]}/{r["mode"]}'
        modes[k] = modes.get(k, 0) + 1
    info["modes"] = modes
    report["tasks"][task] = info

(OUT / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))

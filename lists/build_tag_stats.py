#!/usr/bin/env python3
"""Count tags per split from gold files (counts only, no corpus text).

Usage: python3 build_tag_stats.py <repo_root> <out_dir>
Writes tags_{task}.tsv (tag, train, dev, test counts) and size_stats.json.
"""
import ast
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
DATA = {
    "morphology": ROOT / "data/task1/morphology-written-v3-json-eojeols",
    "dependency": ROOT / "data/task2/dependency-written-v1",
    "ner": ROOT / "data/task3/ner-written-v1",
}
SPLITS = ("train", "dev", "test")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


sizes = {}
for task, d in DATA.items():
    tag_counts = {s: Counter() for s in SPLITS}
    sizes[task] = {}
    for split in SPLITS:
        gold = read_jsonl(d / f"gold_{split}.jsonl")
        inputs = {r["item_id"]: r for r in read_jsonl(d / f"inputs_{split}.jsonl")}
        n_eojeol = n_morph = n_entity = 0
        for g in gold:
            if task == "morphology":
                analyses = g["analyses"]
                n_eojeol += len(analyses)
                for eojeol in analyses:
                    for morph in eojeol.split(" "):
                        tag = morph.rsplit("/", 1)[1]
                        tag_counts[split][tag] += 1
                        n_morph += 1
            elif task == "dependency":
                labels = g["labels"]
                n_eojeol += len(labels)
                tag_counts[split].update(labels)
            else:
                ents = g["entities"]
                n_entity += len(ents)
                tag_counts[split].update(e[2] for e in ents)
                inp = inputs[g["item_id"]]["input"]
                if isinstance(inp, str):
                    try:
                        inp = json.loads(inp)
                    except ValueError:
                        inp = ast.literal_eval(inp)
                n_eojeol += len(inp["eojeols"])
        sizes[task][split] = {"items": len(gold), "eojeols": n_eojeol,
                              "morphemes": n_morph or None, "entities": n_entity or None,
                              "distinct_tags": len(tag_counts[split])}
    tags = sorted(set().union(*tag_counts.values()), key=lambda t: (-tag_counts["train"][t], t))
    with open(OUT / f"tags_{task}.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["tag", "train", "dev", "test"])
        for t in tags:
            w.writerow([t] + [tag_counts[s][t] for s in SPLITS])

(OUT / "size_stats.json").write_text(json.dumps(sizes, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(sizes, ensure_ascii=False, indent=2))

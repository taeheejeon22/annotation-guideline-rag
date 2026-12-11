#!/usr/bin/env python3
"""Check rebuilt evidence (presented guideline clauses) against the released lists/clauses_*.tsv.

All four evidence files of <evidence_dir> are required (evidence_{train,dev,test}.jsonl and
variants/rand/evidence_test.jsonl); --only limits the check to some of them and the output names
the files checked. Each file must hold every item of the list once, and each item's presented text
must give the same clause numbers (in order), the same mode and the same SHA-256 as the released
list. Prints one line per file and exits with status 1 on any missing file, missing or repeated
item, or difference. Reads only; writes nothing.

    python lists/check_evidence.py morphology runs/task1/evidence_sft/v4
    python lists/check_evidence.py dependency runs/task2/evidence_sft/v3
    python lists/check_evidence.py ner data/task3/ner-written-v1/evidence/v2
    python lists/check_evidence.py morphology runs/task1/evidence_sft/v4 --only test/selected test/random
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

from clause_heads import presented_sections

LISTS = Path(__file__).resolve().parent
FILES = (("train", "selected", "evidence_train.jsonl"), ("dev", "selected", "evidence_dev.jsonl"),
         ("test", "selected", "evidence_test.jsonl"), ("test", "random", "variants/rand/evidence_test.jsonl"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("task", choices=("morphology", "dependency", "ner"))
    parser.add_argument("evidence_dir", type=Path)
    parser.add_argument("--only", nargs="+", metavar="SPLIT/CONDITION",
                        choices=[f"{s}/{c}" for s, c, _ in FILES], help="check only these files")
    args = parser.parse_args()
    files = [f for f in FILES if args.only is None or f"{f[0]}/{f[1]}" in args.only]
    print("checking:", ", ".join(f"{s}/{c}" for s, c, _ in files), "(all four)" if args.only is None else "(--only)")
    with open(LISTS / f"clauses_{args.task}.tsv", encoding="utf-8", newline="") as f:
        released = {(r["split"], r["condition"], r["item_id"]): r for r in csv.DictReader(f, delimiter="\t")}
    failed = False
    for split, condition, name in files:
        path = args.evidence_dir / name
        if not path.is_file():
            print(f"{split}/{condition}: {path} not found -> DIFFERENT")
            failed = True
            continue
        expected = {k: r for k, r in released.items() if k[:2] == (split, condition)}
        seen, bad = set(), []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = (split, condition, rec["item_id"])
                if key in seen:
                    bad.append((rec["item_id"], "repeated in the file"))
                    continue
                seen.add(key)
                row = expected.get(key)
                text = rec.get("evidence_text") or ""
                sha = hashlib.sha256(text.encode("utf-8")).hexdigest() if text else ""
                got = {"sections": ";".join(presented_sections(text)[1]) if text else "", "mode": rec.get("mode", ""),
                       "evidence_sha256": sha}
                if row is None:
                    bad.append((rec["item_id"], "not in the list"))
                    continue
                diff = [k for k, v in got.items() if not (v == row[k] or (k == "evidence_sha256" and not text and row[k] == ""))]
                if diff:
                    bad.append((rec["item_id"], ",".join(diff)))
        missing = sorted(k[2] for k in set(expected) - seen)
        status = "ok" if not bad and not missing else "DIFFERENT"
        print(f"{split}/{condition}: {len(seen)} items, {len(bad)} differ, {len(missing)} missing -> {status}")
        for item_id, what in bad[:5]:
            print(f"    {item_id}: {what}")
        for item_id in missing[:5]:
            print(f"    {item_id}: missing from {path}")
        failed |= bool(bad or missing)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

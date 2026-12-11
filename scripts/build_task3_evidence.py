#!/usr/bin/env python3
"""Freeze Task 3 guideline evidence for train/dev/test once, offline (no GPU, no gold).

Every RAG condition (Vanilla + RAG, SFT + RAG, RAFT + RAG, frontier + RAG) reads these
files; the train file also carries the RAFT mix (own / distractor / none).

    PYTHONPATH=src python scripts/build_task3_evidence.py

Output: data/task3/ner-written-v1/evidence/<EVIDENCE_VERSION>/
    evidence_{train,dev,test}.jsonl   one record per item (sections, query terms, text, sha256)
    manifest.json                     settings, kiwipiepy version, input/chunk/output hashes
    prompt_examples.md                one full prompt per mode, for a human check
Refuses to overwrite an existing version.
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment import task3_rag as rag  # noqa: E402
from annotation_experiment.task1_engine_v2 import git_commit, utc_now  # noqa: E402
from annotation_experiment.task1_morphology_v2 import read_jsonl, sha256_file, write_jsonl_once, write_once  # noqa: E402
from annotation_experiment.task3_data import DATA_DIR, validate_ready_dataset  # noqa: E402
from annotation_experiment.task3_prompt import make_messages, make_training_messages  # noqa: E402

OUT_DIR = DATA_DIR / "evidence" / rag.EVIDENCE_VERSION


def write_examples(splits: dict[str, list[dict]], records: dict[str, list[dict]]) -> None:
    """One short train item per RAFT mode plus one dev item, as the exact model prompt."""
    sft = {row["item_id"]: row for row in read_jsonl(DATA_DIR / "sft_train.jsonl")}
    lines = ["# Task 3 증거 프롬프트 예시", "", "코드 블록 안의 내용만 모델에 들어간다.", ""]
    # 모드마다 어절 8개 안팎의 문장 하나씩.
    for mode in ("own", "distractor", "none"):
        pool = [r for r in records["train"] if r["mode"] == mode]
        if not pool:
            continue
        record = min(pool, key=lambda r: abs(len(sft[r["item_id"]]["eojeols"]) - 8))
        prompt, completion = make_training_messages(sft[record["item_id"]], record["evidence_text"])
        lines += [f"## train · {mode} · {record['item_id']} · 조항 {record['sections']}", "",
                  "### system", "```", prompt[0]["content"], "```", "", "### user", "```", prompt[1]["content"],
                  "```", "", "### assistant", "```", completion[0]["content"], "```", ""]
    dev = {row["item_id"]: row for row in splits["dev"]}
    record = min(records["dev"], key=lambda r: abs(len(dev[r["item_id"]]["input"]["eojeols"]) - 8))
    prompt = make_messages(dev[record["item_id"]]["input"]["eojeols"], record["evidence_text"])
    lines += [f"## dev · own · {record['item_id']} · 조항 {record['sections']}", "", "### user", "```",
              prompt[1]["content"], "```", ""]
    write_once(OUT_DIR / "prompt_examples.md", "\n".join(lines))


def main() -> int:
    """Build, freeze and summarize the evidence of all three splits."""
    validate_ready_dataset()
    if (OUT_DIR / "manifest.json").exists():
        raise SystemExit(f"evidence {rag.EVIDENCE_VERSION} is already frozen: {OUT_DIR}")
    started = time.perf_counter()
    sections = rag.load_sections()
    retriever = rag.Retriever(sections)
    # 정답 없는 입력 파일만 읽는다.
    splits = {split: read_jsonl(DATA_DIR / f"inputs_{split}.jsonl") for split in ("train", "dev", "test")}
    records = rag.build_records(retriever, splits)
    stats = {}
    # split마다 동결 파일을 쓰고 모드·길이·조항 수를 요약한다.
    for split, rows in records.items():
        write_jsonl_once(OUT_DIR / f"evidence_{split}.jsonl", rows)
        chars = sorted(r["evidence_chars"] for r in rows if r["evidence_chars"])
        stats[split] = {"items": len(rows),
                        "modes": {m: sum(r["mode"] == m for r in rows) for m in ("own", "distractor", "none")},
                        "fallback_items": sum("fallback" in r["reasons"].values() for r in rows),
                        "example_routed_items": sum(bool(r["example_forms"]) for r in rows),
                        "units_median": sorted(len(r["units"]) for r in rows)[len(rows) // 2],
                        "chars_median": chars[len(chars) // 2], "chars_max": chars[-1],
                        "sections_median": sorted(len(r["sections"]) for r in rows)[len(rows) // 2]}
    manifest = {"version": rag.EVIDENCE_VERSION, "created_at": utc_now(), "git_commit": git_commit(),
                "retrieval": {"order": ["number rules", "guideline example labels", "kiwi BM25 over units"], "query_tags": sorted(rag.QUERY_TAGS),
                              "index": "BM25Okapi", "budget_chars": rag.BUDGET, "top_k": rag.TOP_K,
                              "unit_cap_chars": rag.UNIT_CAP, "subsection_priority": rag.SUBSECTION_PRIORITY,
                              "number_units": rag.NUMBER_UNITS, "excluded_zones": sorted(rag.EXCLUDED_ZONES),
                              "min_example_chars": rag.MIN_EXAMPLE_CHARS, "fallback": rag.FALLBACK,
                              "units": len(retriever.units), "example_forms": len(retriever.example_units)},
                "raft": {"seed": rag.SEED, "mix": rag.MIX},
                "kiwipiepy_version": version("kiwipiepy"), "rank_bm25_version": version("rank-bm25"),
                "chunk_file": rag.CHUNK_FILE.relative_to(ROOT).as_posix(),
                "chunk_file_sha256": sha256_file(rag.CHUNK_FILE),
                "dataset_manifest_sha256": sha256_file(DATA_DIR / "dataset_manifest.json"),
                "rules_sha256": sha256_file(Path(rag.__file__)),
                "evidence_sha256": {f"evidence_{s}.jsonl": sha256_file(OUT_DIR / f"evidence_{s}.jsonl") for s in records},
                "stats": stats, "seconds": round(time.perf_counter() - started, 1)}
    write_once(OUT_DIR / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    write_examples(splits, records)
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print("frozen ->", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Random-clause control (Table 10): evidence made of clauses NOT selected for the item.

Tests whether the gain from guideline RAG comes from clauses relevant to the sentence
or from guideline text in general (format, conventions, input length). For every test item this
script builds an evidence text about as long as its real evidence, made of clauses (Task 3: tag
units) drawn at random from those that were not selected for that item.

Why not simply give each item another item's evidence: measured, a random pairing
left 3.3 of about 7 clauses shared with the item's own evidence in Task 1 (1,224 of 1,250 items
shared at least one), and in Task 2 many items carry the very same evidence text. Such a control
would still contain relevant clauses. Excluding the item's own clauses removes that overlap.

Clause texts are taken from the frozen evidence files themselves (each block '[번호] 제목 ...'),
so the wording and per-clause truncation are exactly those of the real RAG condition. No gold is read.

Output (never overwrites): <evidence dir>/variants/rand/evidence_test.jsonl + manifest.json
    Task 1: runs/task1/evidence_sft/v4      Task 2: runs/task2/evidence_sft/v3
    Task 3: data/task3/ner-written-v1/evidence/v2

    python scripts/analysis/build_random_evidence.py            # CPU only
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
import hashlib
import json
import random
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VARIANT = "rand"
SEED = 20261115
HEADER = "# 참고 지침\n"
# 과업 -> (동결 증거 폴더, test 입력 파일, 문항당 글자 상한). 상한은 실제 RAG 조건의 값이다.
TASKS = {
    "1": (ROOT / "runs/task1/evidence_sft/v4",
          ROOT / "data/task1/morphology-written-v3-json-eojeols/inputs_test.jsonl", 8000),
    "2": (ROOT / "runs/task2/evidence_sft/v3", ROOT / "data/task2/dependency-written-v1/inputs_test.jsonl", 8000),
    "3": (ROOT / "data/task3/ner-written-v1/evidence/v2", ROOT / "data/task3/ner-written-v1/inputs_test.jsonl", 4000),
}


def read_jsonl(path: Path) -> list[dict]:
    """All records of a JSONL file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def as_list(value) -> list[str]:
    """A list field that may have been stored as the string form of a list."""
    return ast.literal_eval(value) if isinstance(value, str) else list(value or [])


def split_blocks(record: dict) -> list[tuple[str, str]]:
    """(clause number, block text) pairs of one evidence text, checked against its 'sections' field."""
    text = record["evidence_text"]
    assert text.startswith(HEADER), f"{record['item_id']}: unexpected evidence header"
    sections = as_list(record["sections"])
    body, blocks = text[len(HEADER):], []
    # 조항마다 '[번호]' 머리의 위치를 찾는다. 머리는 본문 맨 앞이거나 빈 줄 뒤에 온다(본문 속 대괄호와 구별).
    # 기록된 조항 순서와 본문 순서가 다를 수 있으므로(Task 2) 위치로 정렬해 자른다.
    starts = []
    for section in sections:
        marker = f"[{section}]"
        position = body.find(marker)
        while position > 0 and body[position - 2:position] != "\n\n":
            position = body.find(marker, position + 1)
        assert position >= 0, f"{record['item_id']}: clause {section} not found in evidence text"
        starts.append((position, section))
    starts.sort()
    assert starts[0][0] == 0, f"{record['item_id']}: evidence does not start with a clause header"
    for index, (position, section) in enumerate(starts):
        end = starts[index + 1][0] if index + 1 < len(starts) else len(body)
        blocks.append((section, body[position:end].rstrip("\n")))
    return blocks


def unit_of(section: str, units: list[str]) -> str:
    """Selection unit of a clause: itself (Tasks 1-2) or the tag unit it belongs to (Task 3)."""
    for unit in sorted(units, key=len, reverse=True):
        if section == unit or section.startswith(unit + "."):
            return unit
    return section


def build(task: str) -> None:
    """Write the random-clause evidence file and its manifest for one task."""
    evidence_dir, inputs_path, budget = TASKS[task]
    out_dir = evidence_dir / "variants" / VARIANT
    out_path = out_dir / "evidence_test.jsonl"
    if out_path.exists():
        print(f"task{task}: exists, kept: {out_path}")
        return
    ids = [row["item_id"] for row in read_jsonl(inputs_path)]
    evidence = {row["item_id"]: row for row in read_jsonl(evidence_dir / "evidence_test.jsonl")}
    assert set(ids) == set(evidence) and len(ids) == len(evidence), f"task{task}: evidence does not cover test"
    # 1) 모든 문항의 증거를 선별 단위(조항 또는 태그 단위)별 본문으로 나눈다.
    own_units: dict[str, list[str]] = {}
    renderings: dict[str, Counter] = defaultdict(Counter)
    for item_id in ids:
        record = evidence[item_id]
        units = as_list(record["units"]) if "units" in record else as_list(record["sections"])
        grouped: dict[str, list[str]] = defaultdict(list)
        for section, block in split_blocks(record):
            grouped[unit_of(section, units)].append(block)
        own_units[item_id] = list(grouped)
        for unit, blocks in grouped.items():
            renderings[unit]["\n\n".join(blocks)] += 1
    # 2) 단위마다 가장 자주 쓰인 본문을 대표 본문으로 삼는다(문항 상한에 걸려 잘린 변이형을 피한다).
    pool = {unit: counter.most_common(1)[0][0] for unit, counter in renderings.items()}
    rng = random.Random(SEED + int(task))
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"own_chars": 0, "rand_chars": 0, "own_units": 0, "rand_units": 0, "short": 0}
    with out_path.open("w", encoding="utf-8") as handle:
        # 3) 문항마다 자기 단위를 뺀 나머지에서 무작위로 뽑아 실제 증거와 비슷한 길이로 채운다. 상한을 넘기는 단위는 건너뛴다.
        for item_id in ids:
            own = set(own_units[item_id])
            candidates = sorted(unit for unit in pool if unit not in own)
            rng.shuffle(candidates)
            chosen, total = [], len(HEADER)
            target = len(evidence[item_id]["evidence_text"])
            for unit in candidates:
                # 입력 길이가 교란 요인이므로 개수가 아니라 글자 수를 실제 증거에 맞춘다.
                if total >= target:
                    break
                added = len(pool[unit]) + (2 if chosen else 0)
                if total + added > budget:
                    continue
                chosen.append(unit)
                total += added
            text = HEADER + "\n\n".join(pool[unit] for unit in chosen)
            record = {"item_id": item_id, "mode": "random", "sections": chosen, "evidence_text": text,
                      "evidence_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                      "evidence_chars": len(text), "own_units": sorted(own), "shared_with_own": 0}
            assert not own & set(chosen)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats["own_chars"] += len(evidence[item_id]["evidence_text"])
            stats["rand_chars"] += len(text)
            stats["own_units"] += len(own)
            stats["rand_units"] += len(chosen)
            stats["short"] += len(chosen) < len(own)
    # Task 1 채점 코드는 증거 폴더의 build_stats.json에서 검색 설정 ID를 읽는다.
    if (evidence_dir / "build_stats.json").exists():
        shutil.copy(evidence_dir / "build_stats.json", out_dir / "build_stats.json")
    n = len(ids)
    manifest = {"variant": VARIANT, "task": task, "seed": SEED + int(task), "items": n,
                "rule": "units not selected for the item, added at random until the text is as long as its own evidence",
                "source": str((evidence_dir / "evidence_test.jsonl").relative_to(ROOT)),
                "source_sha256": hashlib.sha256((evidence_dir / "evidence_test.jsonl").read_bytes()).hexdigest(),
                "file_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(), "pool_units": len(pool),
                "mean_chars_own": round(stats["own_chars"] / n, 1), "mean_chars_random": round(stats["rand_chars"] / n, 1),
                "mean_units_own": round(stats["own_units"] / n, 2), "mean_units_random": round(stats["rand_units"] / n, 2),
                "items_with_fewer_units_than_own": stats["short"],
                "created_at": datetime.now(timezone.utc).isoformat()}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"task{task}: {manifest}")


if __name__ == "__main__":
    for task_key in TASKS:
        build(task_key)

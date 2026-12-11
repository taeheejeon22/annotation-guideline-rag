"""Task 1 RAG evidence (v4) for every RAG condition and RAFT training: chatbot retrieval, RAFT mixing.

Retrieval of task1_retrieval_v3 (template A per eojeol, Kiwi morph route, morph-rank ordering)
with two budgets raised, in this process only:

    max_evidence_chars    2,400 -> 8,000   (at 2,400 only 3.8 of 9.5 candidate clauses fit)
    max_chars_per_clause    700 -> 1,500   (70% of loaded clauses were cut at 700)

Train items are mixed like Tasks 2-3 (own 80% / distractor 10% / none 10%, same seed);
dev/test always get their own evidence. A distractor shares at most half of the
item's clauses (Task 1 clauses for endings/particles appear in almost every sentence). Runs the chatbot in parallel worker processes.

    PYTHONPATH=src python scripts/build_task1_evidence_sft.py --workers 12
"""

from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment import task1_retrieval_v3 as retrieval  # noqa: E402
from annotation_experiment.task1_data_v3 import DATA_DIR  # noqa: E402
from annotation_experiment.task1_engine_v2 import format_hms, utc_now  # noqa: E402
from annotation_experiment.task1_morphology_v2 import append_jsonl, read_jsonl, write_jsonl_once  # noqa: E402

# v3은 '조항이 하나도 겹치지 않는 문장'을 distractor로 요구해, 어미·조사 조항이 거의 모든 문장에
# 들어가는 Task 1에서는 distractor 4% / none 16%가 됐다. v4는 '겹침이 절반 이하'로 완화했다.
VERSION = "v4"
OUT_DIR = ROOT / "runs" / "task1" / "evidence_sft" / VERSION
SEED = 20261009
MIX = (("own", 0.8), ("distractor", 0.1), ("none", 0.1))
BUDGETS = {"max_evidence_chars": 8000, "max_chars_per_clause": 1500}

# 이 프로세스 안에서만 예산을 바꾼다. task1_retrieval_v3 파일은 건드리지 않는다.
retrieval.RETRIEVAL = {**retrieval.RETRIEVAL, **BUDGETS}
retrieval.RETRIEVAL_CONFIG_ID = f"{retrieval.RETRIEVAL_CONFIG_ID}-esft8k1500"
retrieval.RETRIEVAL_SHA256 = hashlib.sha256(
    json.dumps(retrieval.RETRIEVAL, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

_BOT = _RANKS = _BUNDLE = None


def _init_worker() -> None:
    """Load the chatbot once per worker process."""
    global _BOT, _RANKS, _BUNDLE
    _BOT = retrieval.load_chatbot()
    _RANKS = retrieval.section_ranks(_BOT.morph_router.routes)
    _BUNDLE = retrieval.bundle_sha256()


def _build(row: dict) -> dict:
    """Own evidence of one item (gold-free: eojeols only)."""
    started = time.perf_counter()
    record = retrieval.build_record(_BOT, row["item_id"], row["input"]["eojeols"], _RANKS, _BUNDLE)
    return {"item_id": row["item_id"], "sections": [h["section_no"] for h in record["hits"]],
            "evidence_text": record["evidence_text"], "seconds": round(time.perf_counter() - started, 3)}


def main() -> None:
    """Build own evidence for every split in parallel, then mix train and freeze."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = OUT_DIR / "build_log.jsonl"
    rng = random.Random(SEED)
    # split마다 병렬로 자기 증거를 만들고, 진행 줄을 일정 간격으로 찍는다.
    for split in ("dev", "test", "train"):
        if (OUT_DIR / f"evidence_{split}.jsonl").exists():
            print(f"{split} already frozen", flush=True)
            continue
        rows = read_jsonl(DATA_DIR / f"inputs_{split}.jsonl")
        own: dict[str, dict] = {}
        started = time.perf_counter()
        with Pool(args.workers, initializer=_init_worker) as pool:
            for position, result in enumerate(pool.imap(_build, rows, chunksize=4), start=1):
                own[result["item_id"]] = result
                append_jsonl(log, {"split": split, "item_id": result["item_id"], "item_seconds": result["seconds"],
                                   "created_at": utc_now()})
                if position % 250 == 0 or position == len(rows):
                    elapsed = time.perf_counter() - started
                    print(f"[{utc_now()}] task1 evidence {split} {position}/{len(rows)} "
                          f"elapsed {format_hms(elapsed)} eta {format_hms(elapsed / position * (len(rows) - position))}",
                          flush=True)
        ordered = [own[row["item_id"]] for row in rows]
        records = []
        # train만 RAFT 방식으로 섞는다. 다른 문장 증거는 조항이 겹치지 않는 것을 고른다.
        for record in ordered:
            mode, sections, text = "own", record["sections"], record["evidence_text"]
            if split == "train":
                draw = rng.random()
                mode = "own" if draw < MIX[0][1] else "distractor" if draw < MIX[0][1] + MIX[1][1] else "none"
                if mode == "distractor":
                    for _ in range(50):
                        other = ordered[rng.randrange(len(ordered))]
                        overlap = set(other["sections"]) & set(sections)
                        if other["sections"] != sections and len(overlap) <= len(sections) / 2:
                            sections, text = other["sections"], other["evidence_text"]
                            break
                    else:
                        mode = "none"
                if mode == "none":
                    sections, text = [], None
            records.append({"item_id": record["item_id"], "mode": mode, "sections": sections, "evidence_text": text,
                            "evidence_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None,
                            "evidence_chars": len(text) if text else 0})
        write_jsonl_once(OUT_DIR / f"evidence_{split}.jsonl", records)
    stats = {}
    # 분량과 섞기 비율을 요약해 남긴다.
    for split in ("train", "dev", "test"):
        records = read_jsonl(OUT_DIR / f"evidence_{split}.jsonl")
        chars = sorted(r["evidence_chars"] for r in records if r["evidence_chars"])
        stats[split] = {"items": len(records), "modes": {m: sum(r["mode"] == m for r in records)
                                                          for m in ("own", "distractor", "none")},
                        "chars_median": chars[len(chars) // 2], "chars_max": chars[-1]}
    (OUT_DIR / "build_stats.json").write_text(json.dumps({"retrieval_config_id": retrieval.RETRIEVAL_CONFIG_ID,
                                                          "budgets": BUDGETS, "seed": SEED, "mix": MIX, **stats},
                                                         ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

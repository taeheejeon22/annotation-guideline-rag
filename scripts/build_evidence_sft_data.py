"""Build compact guideline evidence for evidence-aware SFT (Task 2/3) and dump prompt examples.

Train items get RAFT-style mixing so the model learns to use evidence without trusting
it blindly; dev/test items always get their own evidence:

    own         this sentence's compact evidence                 (80% of train)
    distractor  another train sentence's compact evidence        (10%)
    none        no evidence                                       (10%)

Compact evidence = non-core sections triggered by the MP-gold rules, rarest first, whole
clauses, at most BUDGET[task] characters. Rarity is counted on the train split.
Nothing here reads the task's own gold except the completions in the example dump.

    PYTHONPATH=src python scripts/build_evidence_sft_data.py --task 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = {"2": "task2"}
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment import guideline_rag as grag  # noqa: E402
from annotation_experiment.task1_morphology_v2 import read_jsonl, write_jsonl_once  # noqa: E402

MP_FILE = ROOT / "data" / "1_NIKL_MP" / "written" / "NXMP1902008040.json"
# 문항당 증거 상한(글자). 4,000에서는 dev 정답 기반 검증에서 조항 재현율이 0.60까지 떨어져
# (관형절·명사절 조항이 길어 밀려남) 8,000으로 올렸다.
BUDGET = {"2": 8000}
VERSION = "v3"
SEED = 20261009
MIX = (("own", 0.8), ("distractor", 0.1), ("none", 0.1))
# 규칙이 고유 조항을 하나도 켜지 못한 단순 문장에 줄 기본 조항(홑문장).
FALLBACK = {"dp": "3.1"}


def parse_args() -> argparse.Namespace:
    """Task to build."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=("2",), default="2")
    return parser.parse_args()


def main() -> None:
    """Build evidence for train/dev/test, freeze it, and write prompt examples."""
    args = parse_args()
    from annotation_experiment import task2_prompt as prompt
    from annotation_experiment.task2_data import DATA_DIR
    kind = "dp"
    out_dir = ROOT / "runs" / TASK_DIR[args.task] / "evidence_sft" / VERSION
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {split: read_jsonl(DATA_DIR / f"inputs_{split}.jsonl") for split in ("train", "dev", "test")}
    wanted = {row["sentence_id"] for rows in splits.values() for row in rows}
    mp = {}
    # MP 원천에서 세 split 문장의 형태 정답(하위 층)만 꺼낸다.
    for document in json.loads(MP_FILE.read_text(encoding="utf-8"))["document"]:
        for sentence in document["sentence"]:
            if sentence["id"] in wanted:
                mp[sentence["id"]] = grag.words_from_mp(sentence)
    missing = wanted - set(mp)
    assert not missing, f"{len(missing)} sentences lack MP gold, e.g. {sorted(missing)[:3]}"
    sections = grag.load_sections(kind)
    triggered = {split: [grag.RULES[kind](mp[row["sentence_id"]]) for row in rows] for split, rows in splits.items()}
    frequency = grag.section_frequency(triggered["train"])
    (out_dir / "section_frequency_train.json").write_text(json.dumps(frequency, ensure_ascii=False, indent=1),
                                                          encoding="utf-8")

    def compact(hit: set[str]) -> list[str]:
        chosen = grag.compact_sections(kind, hit, frequency, sections, BUDGET[args.task])
        return chosen or [FALLBACK[kind]]

    own = {split: [compact(hit) for hit in hits] for split, hits in triggered.items()}
    rng = random.Random(SEED)
    stats = {}
    # split마다 문항별 증거를 정한다. train만 섞고 dev/test는 늘 자기 증거다.
    for split, rows in splits.items():
        records = []
        for index, row in enumerate(rows):
            mode = "own"
            chosen = own[split][index]
            if split == "train":
                draw, mode = rng.random(), None
                for name, share in MIX:
                    draw -= share
                    if draw < 0:
                        mode = name
                        break
                mode = mode or "own"
                if mode == "distractor":
                    # 조항 집합이 겹치지 않는 다른 문장의 증거를 빌려 온다.
                    for _ in range(50):
                        other = own["train"][rng.randrange(len(rows))]
                        if not set(other) & set(chosen):
                            chosen = other
                            break
                    else:
                        mode, chosen = "none", []
                elif mode == "none":
                    chosen = []
            text = grag.render(sections, set(chosen)) if chosen else None
            records.append({"item_id": row["item_id"], "sentence_id": row["sentence_id"], "mode": mode,
                            "sections": chosen, "evidence_text": text,
                            "evidence_sha256": grag.sha256(text) if text else None,
                            "evidence_chars": len(text) if text else 0})
        write_jsonl_once(out_dir / f"evidence_{split}.jsonl", records)
        chars = sorted(record["evidence_chars"] for record in records if record["evidence_chars"])
        stats[split] = {"items": len(records),
                        "modes": {m: sum(r["mode"] == m for r in records) for m in ("own", "distractor", "none")},
                        "chars_median": chars[len(chars) // 2], "chars_max": chars[-1]}
    (out_dir / "build_stats.json").write_text(json.dumps({"budget_chars": BUDGET[args.task], "version": VERSION, "seed": SEED, "mix": MIX,
                                                          **stats}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    write_examples(prompt, out_dir, splits)


def write_examples(prompt, out_dir: Path, splits: dict) -> None:
    """Dump full prompts (system, user, completion) for one train item per mode and one dev item."""
    sft_rows = {row["item_id"]: row for row in read_jsonl(next(ROOT.glob(
        f"data/{TASK_DIR['2' if prompt.__name__.endswith('task2_prompt') else '3']}/*/sft_train.jsonl")))}
    train_evidence = read_jsonl(out_dir / "evidence_train.jsonl")
    dev_evidence = read_jsonl(out_dir / "evidence_dev.jsonl")
    picks = []
    # 모드마다 짧은 문장 하나씩 고른다(읽기 쉽게).
    for mode in ("own", "distractor", "none"):
        pool = [r for r in train_evidence if r["mode"] == mode and r["item_id"] in sft_rows]
        picks.append(("train", mode, min(pool, key=lambda r: abs(len(sft_rows[r["item_id"]]["eojeols"]) - 10))))
    dev_rows = {row["item_id"]: row for row in splits["dev"]}
    picks.append(("dev", "own", min(dev_evidence, key=lambda r: abs(len(dev_rows[r["item_id"]]["input"]["eojeols"]) - 10))))
    lines = ["# 증거 학습용 프롬프트 예시", ""]
    for split, mode, record in picks:
        if split == "train":
            messages, completion = prompt.make_training_messages(sft_rows[record["item_id"]])
            # 학습 프롬프트에 증거를 얹는다(make_messages와 같은 자리: 입력 배열 위).
            if record["evidence_text"]:
                messages[1]["content"] = f"{record['evidence_text']}\n\n{messages[1]['content']}"
            answer = completion[0]["content"]
        else:
            messages = prompt.make_messages(dev_rows[record["item_id"]]["input"]["eojeols"], record["evidence_text"])
            answer = "(평가: 모델이 생성)"
        lines += [f"## {split} · {mode} · {record['item_id']} · 조항 {record['sections']}", "",
                  "### system", "```", messages[0]["content"], "```", "",
                  "### user", "```", messages[1]["content"], "```", "",
                  "### assistant", "```", answer, "```", ""]
    (out_dir / "prompt_examples.md").write_text("\n".join(lines), encoding="utf-8")
    print("examples ->", out_dir / "prompt_examples.md")


if __name__ == "__main__":
    main()

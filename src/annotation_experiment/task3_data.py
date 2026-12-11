"""Prepare the frozen Task 3 named-entity dataset independently of model runs.

Source: NIKL Named Entity Linking 2022 (v1.1), newspaper file NLEL2202211219.json
(12,162 articles, 162,316 sentences). Only the NE layer (span + label) is used; the
entity-linking fields (kid, wikiid, URL) are dropped.

One sentence is one item. The model input is the corpus eojeols (`word` forms); gold
spans are re-based from the original sentence string onto " ".join(eojeols), because a
few sentence strings carry irregular spacing the eojeol list does not. A sentence is
skipped (and counted in the manifest) when:
    offset_mismatch   an NE form differs from the sentence text at its offsets (27)
    span_outside_word an NE starts or ends on whitespace between eojeols
    ambiguous_mention the gold cannot round-trip through the [start, text, label] format
                      (the same text occurs earlier inside the start eojeol)
Documents are split 80/10/10 with the same helper, seed and caps as Tasks 1-2.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from annotation_experiment.task1_morphology_v2 import (
    sha256_file,
    split_rows,
    write_jsonl_once,
    write_once,
)
from annotation_experiment.task2_data import drop_conflicting_duplicates
from annotation_experiment.task3_prompt import LABELS, eojeol_offsets, serialize_mentions

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/3_NIKL_EL_2022/NLEL2202211219.json"
DATASET_NAME = "ner-written-v1"
DATA_DIR = ROOT / "data" / "task3" / DATASET_NAME
SEED = 22
# 실험에 쓴 문장 수. ANNOTATION_SPLIT_LIMITS(JSON)는 표본 자료로 동작을 확인할 때만 쓴다(scripts/smoke_test.sh).
LIMITS = json.loads(os.environ.get("ANNOTATION_SPLIT_LIMITS") or "null") or {"train": 10_000, "dev": 1_250, "test": 1_250}


class Skip(Exception):
    """A sentence that cannot become an item; the message is the skip reason."""


def git_commit() -> str:
    """Return the source revision that generated the frozen dataset."""
    try:
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={ROOT}", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (not a git checkout)"


def rebase_spans(sentence: dict[str, Any], eojeols: list[str]) -> list[tuple[int, int, str]]:
    """Map each NE's [begin, end) in the corpus string onto " ".join(eojeols)."""
    text = str(sentence["form"])
    words = sorted(sentence["word"], key=lambda word: int(word["id"]))
    new_offsets = eojeol_offsets(eojeols)

    def locate(position: int) -> int:
        """New offset of one original character position that lies inside an eojeol."""
        # 원래 글자 위치가 든 어절을 찾고, 그 어절 안의 상대 위치를 새 위치로 옮긴다.
        for word, (new_begin, _) in zip(words, new_offsets):
            begin, end = int(word["begin"]), int(word["end"])
            if begin <= position < end:
                return new_begin + position - begin
        raise Skip("span_outside_word")

    spans = []
    # 개체마다 원문 대조 -> 시작·끝 글자 재배치 -> 새 문자열 대조.
    for entity in sentence.get("NE") or []:
        begin, end, label = int(entity["begin"]), int(entity["end"]), str(entity["label"])
        if label not in LABELS:
            raise ValueError(f"{sentence['id']}: unknown label {label}")
        if end <= begin or text[begin:end] != entity["form"]:
            raise Skip("offset_mismatch")
        new_begin, new_end = locate(begin), locate(end - 1) + 1
        joined = " ".join(eojeols)
        if " ".join(joined[new_begin:new_end].split()) != " ".join(str(entity["form"]).split()):
            raise Skip("span_outside_word")
        spans.append((new_begin, new_end, label))
    return sorted(spans)


def sentence_to_row(document_id: str, sentence: dict[str, Any]) -> dict[str, Any]:
    """Validate one NE sentence and flatten it; raises Skip for a sentence that cannot be an item."""
    sentence_id = str(sentence["id"])
    words = sorted(sentence["word"], key=lambda word: int(word["id"]))
    eojeols = [str(word["form"]) for word in words]
    if not eojeols or any(not form or " " in form for form in eojeols):
        raise ValueError(f"{sentence_id}: eojeols must be nonempty strings without spaces")
    for word in words:
        if str(sentence["form"])[int(word["begin"]):int(word["end"])] != word["form"]:
            raise ValueError(f"{sentence_id}: word offsets disagree with the sentence")
    spans = rebase_spans(sentence, eojeols)
    try:
        completion = serialize_mentions(eojeols, spans)
    except ValueError as exc:
        raise Skip("ambiguous_mention") from exc
    return {
        "item_id": hashlib.sha256(sentence_id.encode("utf-8")).hexdigest()[:20],
        "document_id": document_id,
        "sentence_id": sentence_id,
        "sentence": " ".join(eojeols),
        "eojeols": eojeols,
        "entities": [list(span) for span in spans],
        # split_rows compares this string to reject duplicate sentences with conflicting gold.
        "gold_analysis": completion,
    }


def iter_rows(source: Path, skipped: Counter) -> Iterator[dict[str, Any]]:
    """Stream the 1 GB corpus one sentence at a time, counting skipped sentences by reason."""
    try:
        import ijson
    except ImportError as exc:
        raise RuntimeError("Install ijson to stream the NE source corpus") from exc
    with source.open("rb") as handle:
        # One document at a time keeps memory flat; every valid sentence becomes one item.
        for document in ijson.items(handle, "document.item"):
            for sentence in document.get("sentence", []):
                try:
                    yield sentence_to_row(str(document["id"]), sentence)
                except Skip as reason:
                    skipped[str(reason)] += 1


def make_input_record(row: dict[str, Any]) -> dict[str, Any]:
    """Build one gold-free inference record."""
    return {"item_id": row["item_id"], "task": "ner",
            "input": {"eojeols": row["eojeols"]},
            "document_id": row["document_id"], "sentence_id": row["sentence_id"]}


def make_gold_record(row: dict[str, Any]) -> dict[str, Any]:
    """Build one evaluation-only gold record: [[begin, end, label], ...] over " ".join(eojeols)."""
    return {"item_id": row["item_id"], "entities": row["entities"]}


def make_sft_record(row: dict[str, Any]) -> dict[str, Any]:
    """Build one prompt-independent SFT record."""
    return {"item_id": row["item_id"], "eojeols": row["eojeols"], "entities": row["entities"]}


def validate_ready_dataset() -> dict[str, Any]:
    """Validate that every required frozen artifact exists with declared counts."""
    manifest_path = DATA_DIR / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frozen Task 3 data is missing: {manifest_path}. "
            "Run scripts/prepare_task3_data.py once before any experiment.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["limits_after_split"] != LIMITS or manifest["counts"] != LIMITS:
        raise ValueError(f"Unexpected Task 3 dataset manifest: {manifest_path}")
    # Every split needs inputs and gold; only train and dev need SFT rows.
    required = [f"{prefix}_{name}.jsonl" for name in ("train", "dev", "test") for prefix in ("inputs", "gold")]
    required += ["sft_train.jsonl", "sft_dev.jsonl"]
    for filename in required:
        if not (DATA_DIR / filename).is_file():
            raise FileNotFoundError(DATA_DIR / filename)
    return manifest


def prepare_dataset() -> dict[str, Any]:
    """Generate and freeze Task 3 data under ``data/``; never run a model."""
    manifest_path = DATA_DIR / "dataset_manifest.json"
    if manifest_path.exists():
        return validate_ready_dataset()
    source_sha = sha256_file(SOURCE)
    skipped: Counter = Counter()
    rows = list(iter_rows(SOURCE, skipped))
    kept, conflicting = drop_conflicting_duplicates(rows)
    splits, counts = split_rows(kept, SEED, LIMITS)
    artifact_paths: list[Path] = []
    # Write inputs and gold for every split, plus SFT rows for train and dev.
    for split_name, selected in splits.items():
        for prefix, maker in (("inputs", make_input_record), ("gold", make_gold_record)):
            path = DATA_DIR / f"{prefix}_{split_name}.jsonl"
            write_jsonl_once(path, [maker(row) for row in selected])
            artifact_paths.append(path)
        if split_name != "test":
            sft_rows = [make_sft_record(row) for row in selected]
            path = DATA_DIR / f"sft_{split_name}.jsonl"
            write_jsonl_once(path, sft_rows)
            artifact_paths.append(path)
            if split_name == "train":
                sample_path = DATA_DIR / "samples" / "sft_train.sample.jsonl"
                write_jsonl_once(sample_path, sft_rows[:5])
                artifact_paths.append(sample_path)
    # 분할별 개체 수·개체 없는 문장 수를 함께 남긴다(라벨 분포 점검용).
    split_stats = {name: {"entities": sum(len(row["entities"]) for row in selected),
                          "sentences_without_entities": sum(not row["entities"] for row in selected),
                          "labels_seen": len({span[2] for row in selected for span in row["entities"]})}
                   for name, selected in splits.items()}
    manifest = {
        "schema_version": 1,
        "corpus": "NIKL EL 2022 v1.1 (NLEL2202211219) newspaper, NE layer only",
        "source_sha256": source_sha,
        "source_sentences": len(rows) + sum(skipped.values()),
        "skipped_sentences": dict(skipped),
        "item_unit": "sentence",
        "split_unit": "document_id",
        "span_basis": "character offsets over ' '.join(eojeols)",
        "seed": SEED,
        "limits_after_split": LIMITS,
        "counts": {name: len(selected) for name, selected in splits.items()},
        "split_stats": split_stats,
        **counts,
        "conflicting_duplicate_sentences_dropped": len(conflicting),
        "conflicting_duplicate_rows_dropped": len(rows) - len(kept),
        "artifacts_sha256": {path.name: sha256_file(path) for path in sorted(artifact_paths)},
        "generator_git_commit": git_commit(),
    }
    write_once(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest

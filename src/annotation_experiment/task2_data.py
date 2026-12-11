"""Prepare the frozen Task 2 dependency-parsing dataset independently of model runs.

One NIKL DP sentence is one item. The corpus has no morphology layer, so an input
record holds only the eojeols; gold holds heads (-1 = root) and labels verbatim.
`dependent` is the inverse of `head` and is checked here, then dropped.
Documents are split 80/10/10 with the same helper and seed as Task 1.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Iterator

from annotation_experiment.task1_morphology_v2 import (
    sha256_file,
    split_rows,
    write_jsonl_once,
    write_once,
)
from annotation_experiment.task2_prompt import LABELS, serialize_parse

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/2_NIKL_DP/NXDP1902103231.json"
DATASET_NAME = "dependency-written-v1"
DATA_DIR = ROOT / "data" / "task2" / DATASET_NAME
SEED = 22
# 실험에 쓴 문장 수. ANNOTATION_SPLIT_LIMITS(JSON)는 표본 자료로 동작을 확인할 때만 쓴다(scripts/smoke_test.sh).
LIMITS = json.loads(os.environ.get("ANNOTATION_SPLIT_LIMITS") or "null") or {"train": 10_000, "dev": 1_250, "test": 1_250}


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


def sentence_to_row(document_id: str, sentence: dict[str, Any]) -> dict[str, Any]:
    """Validate one DP sentence as a projective head-final tree and flatten it."""
    sentence_id = str(sentence["id"])
    dp = sorted(sentence["DP"], key=lambda word: int(word["word_id"]))
    size = len(dp)
    if not size or [int(word["word_id"]) for word in dp] != list(range(1, size + 1)):
        raise ValueError(f"{sentence_id}: word_ids must be 1..n")
    forms = [str(word["word_form"]) for word in dp]
    heads = [int(word["head"]) for word in dp]
    labels = [str(word["label"]) for word in dp]
    # Each eojeol: known label, head to its right (or root), dependent = inverse of head.
    for index, (head, label, word) in enumerate(zip(heads, labels, dp), 1):
        if label not in LABELS:
            raise ValueError(f"{sentence_id} word {index}: unknown label {label}")
        if not (head == -1 or index < head <= size):
            raise ValueError(f"{sentence_id} word {index}: head {head} is not to the right")
        inverse = [child for child, parent in enumerate(heads, 1) if parent == index]
        if sorted(int(value) for value in word["dependent"]) != inverse:
            raise ValueError(f"{sentence_id} word {index}: dependent disagrees with head")
    if heads.count(-1) != 1 or heads[-1] != -1:
        raise ValueError(f"{sentence_id}: the single root must be the last eojeol")
    return {
        "item_id": hashlib.sha256(sentence_id.encode("utf-8")).hexdigest()[:20],
        "document_id": document_id,
        "sentence_id": sentence_id,
        "sentence": str(sentence["form"]),
        "eojeols": forms,
        "heads": heads,
        "labels": labels,
        # split_rows compares this string to reject duplicate sentences with conflicting gold.
        "gold_analysis": serialize_parse(list(zip(heads, labels))),
    }


def iter_rows(source: Path) -> Iterator[dict[str, Any]]:
    """Stream the 1.1 GB corpus one sentence at a time."""
    try:
        import ijson
    except ImportError as exc:
        raise RuntimeError("Install ijson to stream the DP source corpus") from exc
    with source.open("rb") as handle:
        # One document at a time keeps memory flat; every sentence becomes one item.
        for document in ijson.items(handle, "document.item"):
            for sentence in document.get("sentence", []):
                yield sentence_to_row(str(document["id"]), sentence)


def drop_conflicting_duplicates(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], set[str]]:
    """Drop every copy of a sentence whose duplicates carry different gold parses.

    The corpus repeats some sentences with disagreeing annotations (28 sentences,
    59 rows in NXDP1902103231), so neither copy can serve as gold. Duplicates with
    identical gold are left for split_rows to deduplicate.
    """
    golds: dict[str, set[str]] = {}
    # Collect every distinct gold string seen for each sentence text.
    for row in rows:
        golds.setdefault(row["sentence"], set()).add(row["gold_analysis"])
    conflicting = {sentence for sentence, values in golds.items() if len(values) > 1}
    return [row for row in rows if row["sentence"] not in conflicting], conflicting


def make_input_record(row: dict[str, Any]) -> dict[str, Any]:
    """Build one gold-free inference record."""
    return {"item_id": row["item_id"], "task": "dependency",
            "input": {"eojeols": row["eojeols"]},
            "document_id": row["document_id"], "sentence_id": row["sentence_id"]}


def make_gold_record(row: dict[str, Any]) -> dict[str, Any]:
    """Build one evaluation-only gold record."""
    return {"item_id": row["item_id"], "heads": row["heads"], "labels": row["labels"]}


def make_sft_record(row: dict[str, Any]) -> dict[str, Any]:
    """Build one prompt-independent SFT record."""
    return {"item_id": row["item_id"], "eojeols": row["eojeols"],
            "heads": row["heads"], "labels": row["labels"]}


def validate_ready_dataset() -> dict[str, Any]:
    """Validate that every required frozen artifact exists with declared counts."""
    manifest_path = DATA_DIR / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frozen Task 2 data is missing: {manifest_path}. "
            "Run scripts/prepare_task2_data.py once before any experiment.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["limits_after_split"] != LIMITS or manifest["counts"] != LIMITS:
        raise ValueError(f"Unexpected Task 2 dataset manifest: {manifest_path}")
    # Every split needs inputs and gold; only train and dev need SFT rows.
    required = [f"{prefix}_{name}.jsonl" for name in ("train", "dev", "test") for prefix in ("inputs", "gold")]
    required += ["sft_train.jsonl", "sft_dev.jsonl"]
    for filename in required:
        if not (DATA_DIR / filename).is_file():
            raise FileNotFoundError(DATA_DIR / filename)
    return manifest


def prepare_dataset() -> dict[str, Any]:
    """Generate and freeze Task 2 data under ``data/``; never run a model."""
    manifest_path = DATA_DIR / "dataset_manifest.json"
    if manifest_path.exists():
        return validate_ready_dataset()
    source_sha = sha256_file(SOURCE)
    rows = list(iter_rows(SOURCE))
    kept, conflicting = drop_conflicting_duplicates(rows)
    splits, counts = split_rows(kept, SEED, LIMITS)
    counts = {**counts, "conflicting_duplicate_sentences_dropped": len(conflicting),
              "conflicting_duplicate_rows_dropped": len(rows) - len(kept)}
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
    manifest = {
        "schema_version": 1,
        "corpus": "NIKL DP (NXDP1902103231) written newspaper",
        "source_sha256": source_sha,
        "source_sentences": len(rows),
        "item_unit": "sentence",
        "split_unit": "document_id",
        "seed": SEED,
        "limits_after_split": LIMITS,
        "counts": {name: len(selected) for name, selected in splits.items()},
        **counts,
        "artifacts_sha256": {path.name: sha256_file(path) for path in sorted(artifact_paths)},
        "generator_git_commit": git_commit(),
    }
    write_once(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest

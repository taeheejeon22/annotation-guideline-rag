"""Prepare the frozen Task 1 morphology dataset independently of model runs.

The on-disk format keeps eojeols and analyses as native JSON arrays. Chat prompt
strings are rendered later by ``task1_engine_v2`` so stored data does not contain
nested JSON escapes and does not depend on one prompt revision.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from annotation_experiment.task1_morphology_v2 import (
    iter_written_rows,
    parse_analysis,
    sha256_file,
    split_rows,
    write_jsonl_once,
    write_once,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/1_NIKL_MP/written/NXMP1902008040.json"
DATASET_NAME = "morphology-written-v3-json-eojeols"
DATA_DIR = ROOT / "data" / "task1" / DATASET_NAME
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


def analysis_strings(row: dict[str, Any]) -> list[str]:
    """Return validated, position-aligned analysis strings for one corpus row."""
    analyses = json.loads(str(row["gold_analysis"]))
    if not isinstance(analyses, list) or not all(isinstance(value, str) for value in analyses):
        raise ValueError(f"Invalid gold analysis array: {row['item_id']}")
    parse_analysis(str(row["gold_analysis"]), expected_words=len(row["word_forms"]))
    return analyses


def make_input_record(row: dict[str, Any]) -> dict[str, Any]:
    """Build one gold-free inference record from a corpus row."""
    return {
        "item_id": row["item_id"],
        "task": "morphology",
        "input": {"eojeols": row["word_forms"]},
        "document_id": row["document_id"],
        "sentence_ids": row["sentence_ids"],
    }


def make_gold_record(row: dict[str, Any]) -> dict[str, Any]:
    """Build one evaluation-only gold record with a native JSON array."""
    return {"item_id": row["item_id"], "analyses": analysis_strings(row)}


def make_sft_record(row: dict[str, Any]) -> dict[str, Any]:
    """Build one prompt-independent SFT record using native JSON arrays."""
    return {
        "item_id": row["item_id"],
        "eojeols": row["word_forms"],
        "analyses": analysis_strings(row),
    }


def validate_ready_dataset() -> dict[str, Any]:
    """Validate that every required frozen artifact exists with declared counts."""
    manifest_path = DATA_DIR / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frozen Task 1 data is missing: {manifest_path}. "
            "Run scripts/prepare_task1_data_v3.py once before any experiment."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["limits_after_split"] != LIMITS or manifest["counts"] != LIMITS:
        raise ValueError(f"Unexpected Task 1 dataset manifest: {manifest_path}")
    for split_name in ("train", "dev", "test"):
        for prefix in ("inputs", "gold"):
            path = DATA_DIR / f"{prefix}_{split_name}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(path)
    for split_name in ("train", "dev"):
        path = DATA_DIR / f"sft_{split_name}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
    return manifest


def prepare_dataset() -> dict[str, Any]:
    """Generate and freeze Task 1 data under ``data/``; never run a model."""
    manifest_path = DATA_DIR / "dataset_manifest.json"
    if manifest_path.exists():
        return validate_ready_dataset()

    source_sha = sha256_file(SOURCE)
    rows = list(iter_written_rows(SOURCE))
    for row in rows:
        analysis_strings(row)
    splits, counts = split_rows(rows, SEED, LIMITS)

    artifact_paths: list[Path] = []
    for split_name, selected in splits.items():
        inputs_path = DATA_DIR / f"inputs_{split_name}.jsonl"
        gold_path = DATA_DIR / f"gold_{split_name}.jsonl"
        write_jsonl_once(inputs_path, [make_input_record(row) for row in selected])
        write_jsonl_once(gold_path, [make_gold_record(row) for row in selected])
        artifact_paths.extend((inputs_path, gold_path))
        if split_name != "test":
            sft_rows = [make_sft_record(row) for row in selected]
            sft_path = DATA_DIR / f"sft_{split_name}.jsonl"
            write_jsonl_once(sft_path, sft_rows)
            artifact_paths.append(sft_path)
            if split_name == "train":
                sample_path = DATA_DIR / "samples" / "sft_train.sample.jsonl"
                write_jsonl_once(sample_path, sft_rows[:5])
                artifact_paths.append(sample_path)

    manifest = {
        "schema_version": 3,
        "corpus": "NIKL morphology v1.1 written",
        "source_sha256": source_sha,
        "split_unit": "document_id",
        "seed": SEED,
        "limits_after_split": LIMITS,
        "counts": {name: len(selected) for name, selected in splits.items()},
        **counts,
        "artifacts_sha256": {
            path.name: sha256_file(path) for path in sorted(artifact_paths)
        },
        "generator_git_commit": git_commit(),
    }
    write_once(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest

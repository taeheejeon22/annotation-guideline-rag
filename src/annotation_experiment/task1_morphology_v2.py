"""Task 1 written morphology preparation and paired-condition scoring (v2).

이 모듈은 모델 의존성이 없다. gold는 데이터 준비와 채점에서만 읽는다.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator


TOKEN = re.compile(r"^\S+/[A-Z]{1,3}$")


def sha256_file(path: Path) -> str:
    """Hash a large licensed source without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_analysis(text: str, expected_words: int | None = None) -> list[list[tuple[str, str]]]:
    """Parse a JSON analysis array and optionally enforce its eojeol count."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty JSON array")
    try:
        groups = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON analysis: {exc.msg}") from exc
    if not isinstance(groups, list) or not groups:
        raise ValueError("Expected a nonempty JSON array")
    parsed: list[list[tuple[str, str]]] = []
    for group in groups:
        if not isinstance(group, str) or not group.strip():
            raise ValueError("Each eojeol analysis must be a nonempty string")
        tokens = group.split()
        word: list[tuple[str, str]] = []
        for token in tokens:
            if not TOKEN.fullmatch(token):
                raise ValueError(f"Invalid morphology token: {token[:60]}")
            form, tag = token.rsplit("/", 1)
            word.append((form, tag))
        parsed.append(word)
    if expected_words is not None and len(parsed) != expected_words:
        raise ValueError(f"Expected {expected_words} eojeol analyses, found {len(parsed)}")
    return parsed


def format_analysis(words: list[list[tuple[str, str]]]) -> str:
    """Serialize gold as a JSON string array aligned with the input eojeols."""
    groups = [" ".join(f"{form}/{tag}" for form, tag in word) for word in words]
    if not groups or any(not group for group in groups):
        raise ValueError("Cannot serialize empty eojeol analyses")
    return json.dumps(groups, ensure_ascii=False)


def lcs_length(left: list[Any], right: list[Any]) -> int:
    """Return LCS length using one row of dynamic programming memory."""
    previous = [0] * (len(right) + 1)
    for value in left:
        current = [0]
        for index, other in enumerate(right, 1):
            current.append(previous[index - 1] + 1 if value == other else max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def score_words(gold: list[list[tuple[str, str]]], pred: list[list[tuple[str, str]]]) -> dict[str, float]:
    """Score intra-eojeol morphology, sentence strict matches, and LCS degrees.

    ``word_seg_accuracy`` compares the complete morpheme-form sequence inside
    each already aligned source eojeol. It does not measure eojeol boundaries.
    """
    if not gold or any(not word for word in gold):
        raise ValueError("Gold must contain nonempty eojeols")
    gold_flat = [pair for word in gold for pair in word]
    pred_flat = [pair for word in pred for pair in word]
    gold_forms = [form for form, _ in gold_flat]
    pred_forms = [form for form, _ in pred_flat]
    aligned = len(gold) == len(pred)
    word_seg = sum([form for form, _ in g] == [form for form, _ in p] for g, p in zip(gold, pred)) if aligned else 0
    word_full = sum(g == p for g, p in zip(gold, pred)) if aligned else 0
    return {
        "word_seg_accuracy": word_seg / len(gold),
        "word_full_accuracy": word_full / len(gold),
        "seg_strict": float(gold_forms == pred_forms),
        "full_strict": float(gold_flat == pred_flat),
        "seg_degree": lcs_length(gold_forms, pred_forms) / len(gold_flat),
        "full_degree": lcs_length(gold_flat, pred_flat) / len(gold_flat),
    }


def _group_to_row(document_id: str, sentences: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert adjacent source sentences to one item, retaining original word IDs."""
    forms: list[str] = []
    annotations: list[list[tuple[str, str]]] = []
    sentence_ids: list[str] = []
    for sentence in sentences:
        sentence_ids.append(str(sentence["id"]))
        by_word: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for morpheme in sentence.get("morpheme", []):
            by_word[int(morpheme["word_id"])].append(morpheme)
        for word in sentence.get("word", []):
            word_id = int(word["id"])
            morphs = sorted(by_word.pop(word_id, []), key=lambda item: int(item["position"]))
            if not morphs:
                raise ValueError(f"No morphology for {sentence['id']} word {word_id}")
            forms.append(str(word["form"]))
            annotations.append([(str(m["form"]), str(m["label"])) for m in morphs])
        if by_word:
            raise ValueError(f"Unmatched word IDs in {sentence['id']}: {list(by_word)}")
    if not forms:
        raise ValueError(f"Empty document group {document_id}")
    item_key = "|".join(sentence_ids)
    item_id = hashlib.sha256(item_key.encode("utf-8")).hexdigest()[:20]
    return {
        "item_id": item_id,
        "document_id": document_id,
        "sentence_ids": sentence_ids,
        "sentence": " ".join(forms),
        "word_forms": forms,
        "gold_analysis": format_analysis(annotations),
    }


def iter_written_rows(source: Path) -> Iterator[dict[str, Any]]:
    """Stream v1.1 JSON documents and group adjacent sentences through final SF."""
    try:
        import ijson
    except ImportError as exc:
        raise RuntimeError("Install ijson to stream the 1.7 GB source corpus") from exc
    with source.open("rb") as handle:
        for document in ijson.items(handle, "document.item"):
            pending: list[dict[str, Any]] = []
            document_id = str(document["id"])
            for sentence in document.get("sentence", []):
                pending.append(sentence)
                morphs = sentence.get("morpheme", [])
                if morphs and max(morphs, key=lambda item: int(item["id"]))["label"] == "SF":
                    yield _group_to_row(document_id, pending)
                    pending = []
            if pending:
                yield _group_to_row(document_id, pending)


def split_rows(rows: list[dict[str, Any]], seed: int, limits: dict[str, int | None]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Deduplicate sentences and split documents 80/10/10 before sample caps."""
    unique: dict[str, dict[str, Any]] = {}
    duplicates = 0
    for row in rows:
        sentence = row["sentence"]
        if sentence in unique:
            if unique[sentence]["gold_analysis"] != row["gold_analysis"]:
                raise ValueError(f"Conflicting gold for duplicate sentence: {sentence[:80]}")
            duplicates += 1
            continue
        unique[sentence] = row
    documents = sorted({row["document_id"] for row in unique.values()})
    random.Random(seed).shuffle(documents)
    train_end = int(len(documents) * 0.8)
    dev_end = int(len(documents) * 0.9)
    groups = {
        "train": set(documents[:train_end]),
        "dev": set(documents[train_end:dev_end]),
        "test": set(documents[dev_end:]),
    }
    split = {name: [] for name in groups}
    for row in unique.values():
        for name, document_ids in groups.items():
            if row["document_id"] in document_ids:
                split[name].append(row)
                break
    for name, selected in split.items():
        random.Random(f"{seed}:{name}").shuffle(selected)
        cap = limits.get(name)
        if cap is not None:
            if len(selected) < cap:
                raise ValueError(f"Insufficient {name} rows: need {cap}, found {len(selected)}")
            split[name] = selected[:cap]
        if not split[name]:
            raise ValueError(f"Empty {name} split; inspect corpus and limits")
    return split, {"duplicate_sentences_removed": duplicates, "unique_documents": len(documents)}


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Append one immutable run event."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a small manifest or run log."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_once(path: Path, content: str) -> None:
    """Freeze a manifest, refusing a conflicting rewrite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Frozen artifact differs: {path}")
        return
    path.write_text(content, encoding="utf-8")


def write_jsonl_once(path: Path, rows: list[dict[str, Any]]) -> None:
    """Freeze a JSONL manifest."""
    write_once(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))

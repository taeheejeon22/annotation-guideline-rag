#!/usr/bin/env python3
"""Judged-clause injection: does the clause the annotators named fix the SFT error? (sections 4.2 and 5.2)

Checks the error type ① ("the model could answer correctly if it read the guideline clause") by
giving that clause to the SFT model directly. Two annotators judged a sample of Gemma 4 12B SFT
errors (seed 22). The targets are the errors both judged as type ① with one agreed clause
(lists/judged_clause/targets.csv: 31 rows; the agreed clause is filled in for one annotator column).
For each target the SFT model is run three ways on the same sentence:

    none       no guideline (the SFT condition itself, re-run here in the same environment)
    judged     the agreed clause, full text, no per-clause cap
    unrelated  clauses of about the same length from other parts of the same guideline (control)

The prompt layout is that of the SFT + RAG condition, so only the evidence text differs. One attempt
per prompt (greedy, no retry), as the first-attempt scores of the main tables.

Stages:
    build   CPU: resolve clause numbers, render evidence, write prompts.jsonl (no model, no gold)
    run     GPU: generate every prompt once, resumable -> events.jsonl
    score   CPU: target fixed / collateral damage per prompt -> items.csv, summary.json (reads gold)

    PYTHONPATH=src .venv/bin/python scripts/analysis/judged_clause.py --task 1 --stage build
    PYTHONPATH=src .venv/bin/python scripts/analysis/judged_clause.py --task 1 --stage run --gpu 0

Targets: lists/judged_clause/targets.csv (item_id, eojeol position, clause numbers; no corpus text).
NER target spans: lists/judged_clause/ner_spans.json (character offsets and labels of the sampled errors).
Tasks 1-2 sample errors come from the dev split, NER from the test split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time


def parse_args() -> argparse.Namespace:
    """Task, model, adapter kind, GPU and stage; parsed before torch is imported."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=("1", "2", "3"), required=True)
    parser.add_argument("--model", choices=("gemma4_12b",), default="gemma4_12b",
                        help="the sampled errors are Gemma 4 12B SFT errors")
    parser.add_argument("--adapter", choices=("sft", "raft"), default="sft")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--stage", choices=("build", "run", "score"), required=True)
    return parser.parse_args()


ARGS = parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.gpu
HF_HOME = Path(os.environ.get("HF_MODEL_HOME", Path.home() / "llm-models" / "huggingface"))
os.environ["HF_HOME"] = str(HF_HOME)
os.environ["HF_HUB_CACHE"] = str(HF_HOME / "hub")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment import task1_engine_v2 as engine1  # noqa: E402
from annotation_experiment.variants import host_adapter_dir  # noqa: E402
from annotation_experiment.task1_morphology_v2 import append_jsonl, read_jsonl  # noqa: E402

TASK_NAME = {"1": "형태", "2": "구문", "3": "개체명"}[ARGS.task]
# 출력 폴더. JUDGED_DIR로 이름을 바꿀 수 있다.
BASE = ROOT / "runs" / "additional" / os.environ.get("JUDGED_DIR", "judged_clause_consensus")
TARGETS = ROOT / "lists" / "judged_clause" / "targets.csv"
NER_SPANS = ROOT / "lists" / "judged_clause" / "ner_spans.json"
OUT = BASE / f"task{ARGS.task}" / ARGS.model / ARGS.adapter
HEADER = "# 참고 지침"
SEED = 20261115
HANGUL_ZONE = "가나다라마바사아자차"
JUDGES = ("판정자1", "판정자2")


# --- Task-specific pieces ----------------------------------------------------------

if ARGS.task == "1":
    from annotation_experiment.task1_data_v3 import DATA_DIR
    from annotation_experiment.task1_morphology_v2 import parse_analysis
    from annotation_experiment.task1_retrieval_v3 import CHUNK_FILE, to_output_notation
    make_messages = engine1.make_messages
    DECODING = engine1.decoding_for(ARGS.model, "sft")
    SPLIT = "dev"
elif ARGS.task == "2":
    from annotation_experiment import guideline_rag as grag
    from annotation_experiment import task2_engine as engine2
    from annotation_experiment import task2_prompt as prompt2
    from annotation_experiment.task2_data import DATA_DIR
    make_messages = prompt2.make_messages
    DECODING = engine2.DECODING[ARGS.model]
    SPLIT = "dev"
else:
    from annotation_experiment import task3_engine as engine3
    from annotation_experiment import task3_rag as rag
    from annotation_experiment.task3_evaluation import predicted_spans
    from annotation_experiment.task3_data import DATA_DIR
    make_messages = engine3.make_messages
    DECODING = engine3.DECODING[ARGS.model]
    SPLIT = "test"
EVIDENCE_VERSION = {"1": "v4", "2": "v3"}.get(ARGS.task)


def adapter_dir() -> Path:
    """Saved adapter of the run that produced the sampled errors (sft) or its RAFT sibling."""
    if ARGS.task == "3":
        return engine3.adapter_dir(ARGS.model, ARGS.adapter)
    name = "sftfix-e3" if ARGS.adapter == "sft" else f"esftfix-{EVIDENCE_VERSION}-e3"
    return ROOT / "models" / "evidence_sft" / f"task{ARGS.task}" / name / ARGS.model / "adapter"


def build_messages(eojeols: list[str], evidence: str | None) -> list[dict[str, str]]:
    """SFT + RAG layout; RAFT adapters of Tasks 1-2 were trained with an extra '# 입력 문장' header."""
    if ARGS.task in ("1", "2") and ARGS.adapter == "raft":
        messages = make_messages(eojeols)
        body = f"# 입력 문장\n{messages[1]['content']}"
        messages[1]["content"] = f"{evidence}\n\n{body}" if evidence else body
        return messages
    return make_messages(eojeols, evidence)


# --- Guideline clauses ---------------------------------------------------------------

def load_clauses() -> list[tuple[str, str, str]]:
    """[(number, title, text)] of the task's indexed guideline in document order (split chunks joined)."""
    if ARGS.task == "1":
        sections: dict[str, list] = {}
        # 같은 조항이 여러 토막이면 순서대로 잇는다. 예시 표기는 RAG 조건과 같이 출력 표기로 바꾼다.
        for line in CHUNK_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                chunk = json.loads(line)
                entry = sections.setdefault(str(chunk["section_no"]), [str(chunk["title"]), []])
                entry[1].append(str(chunk["text"]).strip())
        return [(n, t, to_output_notation("\n".join(p for p in parts if p))) for n, (t, parts) in sections.items()]
    if ARGS.task == "2":
        return grag.load_sections("dp")
    return rag.load_sections()


CLAUSES = load_clauses()
BY_NUMBER = {number: (number, title, text) for number, title, text in CLAUSES}
ORDER = {number: index for index, (number, _, _) in enumerate(CLAUSES)}


def normalize_reference(raw: str) -> str | None:
    """One annotator reference -> a dotted clause number ('바. 7.5.1' -> '6.7.5.1', '3.2.4. 인용절' -> '3.2.4')."""
    raw = raw.strip()
    match = re.match(rf"^([{HANGUL_ZONE}])\.?\s*(\d+(?:\.\d+)*)?", raw)
    if match:
        zone = str(HANGUL_ZONE.index(match.group(1)) + 1)
        return zone + (f".{match.group(2)}" if match.group(2) else "")
    match = re.match(r"^(\d+(?:\.\d+)*)", raw)
    return match.group(1) if match else None


def resolve(number: str) -> list[str]:
    """Indexed clauses for one reference.

    - The reference is itself an indexed clause: that clause and its indexed sub-clauses
      (NER: the whole selection unit it belongs to, tag clause + sub-clauses, as in its RAG).
    - It is deeper than the index (e.g. 3.1.1.2.5.2 when only 3.1.1.2.5 is indexed): the deepest
      indexed prefix alone, without that prefix's other sub-clauses.
    - It names a whole top-level chapter ('가', '3'), or only a chapter prefix is indexed: not
      injected (too broad to be "the clause"); reported as unresolved.
    """
    parts = number.split(".")
    if len(parts) == 1:
        return []
    if number in BY_NUMBER:
        head, with_children = number, True
    else:
        head = next((".".join(parts[:k]) for k in range(len(parts) - 1, 1, -1) if ".".join(parts[:k]) in BY_NUMBER), None)
        if head is None:
            return []
        with_children = False
    if ARGS.task == "3":
        titles = {n: t for n, t, _ in CLAUSES}
        unit = rag.unit_of(head, titles) or head
        return sorted((n for n, _, _ in CLAUSES if n == unit or n.startswith(unit + ".")), key=ORDER.get)
    if not with_children:
        return [head]
    return sorted((n for n, _, _ in CLAUSES if n == head or n.startswith(head + ".")), key=ORDER.get)


def render(numbers: list[str]) -> str:
    """Evidence text in the RAG format: header, then '[number] title\\ntext' blocks in document order."""
    blocks = []
    for number in sorted(set(numbers), key=ORDER.get):
        _, title, text = BY_NUMBER[number]
        blocks.append(f"[{number}] {title}" + (f"\n{text}" if text else ""))
    return HEADER + "\n" + "\n\n".join(blocks)


def unrelated(numbers: list[str], target_chars: int, rng: random.Random) -> list[str]:
    """Clauses from other top-level sections of the same guideline, added until about target_chars long."""
    banned = {".".join(n.split(".")[:2]) for n in numbers}
    pool = [n for n, _, text in CLAUSES
            if text and ".".join(n.split(".")[:2]) not in banned and n.split(".")[0] not in ("1", "7")]
    rng.shuffle(pool)
    cost = {n: len(render([n])) - len(HEADER) + 1 for n in pool}
    chosen, total = [], len(HEADER) + 1
    # 판정 조항과 비슷한 길이(0.9~1.25배)가 되도록 무작위로 더한다. 넘치는 조항은 건너뛴다.
    for number in pool:
        if total >= 0.9 * target_chars:
            break
        if total + cost[number] > 1.25 * target_chars:
            continue
        chosen.append(number)
        total += cost[number]
    if not chosen:
        # 판정 조항이 아주 짧으면 가장 짧은 조항 하나를 쓴다.
        chosen = [min(pool, key=cost.get)]
    return chosen


# --- Targets -------------------------------------------------------------------------

def load_targets() -> list[dict]:
    """Target rows of this task with each annotator's resolved clauses."""
    rows = [r for r in csv.DictReader(open(TARGETS, encoding="utf-8-sig")) if r["과제"] == TASK_NAME]
    targets = []
    for row in rows:
        refs = {judge: row[f"조항_{judge}"] if row[f"판정_{judge}"] == "a" else "" for judge in JUDGES}
        judged = {}
        # 판정자마다 적은 조항 번호를 색인 조항으로 바꾼다. 찾지 못한 번호는 기록만 한다.
        for judge, text in refs.items():
            if not text:
                continue
            numbers, unresolved = [], []
            for piece in re.split(r"[;\n,]", text):
                if not piece.strip():
                    continue
                number = normalize_reference(piece)
                found = resolve(number) if number else []
                (numbers.extend(found) if found else unresolved.append(piece.strip()))
            judged[judge] = {"reference": text, "clauses": sorted(set(numbers), key=ORDER.get),
                             "unresolved": unresolved}
        targets.append({"sample_no": int(row["표본번호"]), "item_id": row["item_id"], "target": row["대상"],
                        "error_type": row["유형"], "judged": judged})
    return targets


def ner_sample_spans() -> dict[int, dict]:
    """NER sample number -> target spans (gold and SFT prediction as [start, end, label]) and error kind."""
    data = json.loads(NER_SPANS.read_text(encoding="utf-8"))
    return {int(n): row for n, row in data.items()}


# --- Stages --------------------------------------------------------------------------

def build() -> None:
    """Write prompts.jsonl: one record per (target, condition, annotator)."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "prompts.jsonl"
    if path.exists():
        print("prompts exist, kept:", path)
        return
    inputs = {r["item_id"]: r["input"]["eojeols"] for r in read_jsonl(DATA_DIR / f"inputs_{SPLIT}.jsonl")}
    rng = random.Random(SEED + int(ARGS.task))
    records, report = [], []
    # 대상마다 조항 없음 1개, 판정자별 판정 조항·무관 조항을 만든다. 두 판정자의 조항이 같으면 한 번만 만든다.
    for target in load_targets():
        eojeols = inputs[target["item_id"]]
        base = {"task": ARGS.task, "sample_no": target["sample_no"], "item_id": target["item_id"],
                "target": target["target"], "error_type": target["error_type"]}
        records.append({**base, "record_id": f"{target['sample_no']}-none", "condition": "none", "judges": [],
                        "clauses": [], "evidence_text": None})
        seen: dict[tuple, dict] = {}
        for judge in JUDGES:
            info = target["judged"].get(judge)
            if info is None:
                continue
            report.append({**base, "judge": judge, **info})
            if not info["clauses"]:
                continue
            key = tuple(info["clauses"])
            if key in seen:
                seen[key]["judges"].append(judge)
                continue
            evidence = render(info["clauses"])
            judged_record = {**base, "record_id": f"{target['sample_no']}-judged-{judge}", "condition": "judged",
                             "judges": [judge], "clauses": info["clauses"], "evidence_text": evidence}
            control = unrelated(info["clauses"], len(evidence), rng)
            control_record = {**base, "record_id": f"{target['sample_no']}-unrelated-{judge}",
                              "condition": "unrelated", "judges": [judge], "clauses": control,
                              "evidence_text": render(control)}
            seen[key] = judged_record
            control_record["judges"] = judged_record["judges"]  # 같은 목록 객체: 판정자 병합이 함께 반영된다
            records += [judged_record, control_record]
    for record in records:
        record["eojeols"] = inputs[record["item_id"]]
        record["evidence_chars"] = len(record["evidence_text"]) if record["evidence_text"] else 0
        record["evidence_sha256"] = (hashlib.sha256(record["evidence_text"].encode("utf-8")).hexdigest()
                                     if record["evidence_text"] else None)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (OUT / "clause_resolution.jsonl").open("w", encoding="utf-8") as handle:
        for row in report:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {c: sum(r["condition"] == c for r in records) for c in ("none", "judged", "unrelated")}
    unresolved = [(r["sample_no"], r["judge"], r["unresolved"]) for r in report if r["unresolved"]]
    print(f"task{ARGS.task}: {len(records)} prompts {counts}; unresolved references: {unresolved}")


def run() -> None:
    """Generate each prompt once (greedy, no retry), resumable; prompt length checked before loading."""
    import torch
    records = read_jsonl(OUT / "prompts.jsonl")
    events_path = OUT / "events.jsonl"
    done = {e["record_id"] for e in read_jsonl(events_path)} if events_path.exists() else set()
    spec = engine1.MODELS[ARGS.model]
    source = adapter_dir()
    load_dir = host_adapter_dir(source, ROOT / "runs" / "additional" / "adapter_mirror", HF_HOME)
    # 가장 긴 프롬프트 + 생성 한도가 들어가도록 최대 길이를 잡는다(판정 조항은 글자 상한이 없다).
    from transformers import AutoProcessor, AutoTokenizer
    snapshot, _ = engine1.resolve_snapshot(spec)
    try:
        # 길이 측정은 기본 모델의 processor로 한다(adapter 폴더에는 이미지 전처리 설정이 없을 수 있다).
        processor = AutoProcessor.from_pretrained(snapshot)
    except Exception:  # 글자 전용 모델은 processor가 없을 수 있다
        processor = AutoTokenizer.from_pretrained(snapshot)
    lengths = {r["record_id"]: engine1.chat_token_count(processor, build_messages(r["eojeols"], r["evidence_text"]), True)
               for r in records}
    max_new = int(DECODING["max_new_tokens"])
    max_length = max(lengths.values()) + max_new + 64
    print(f"[{engine1.utc_now()}] task{ARGS.task} {ARGS.adapter}: {len(records)} prompts, longest {max(lengths.values())} "
          f"tokens, max_length {max_length}, adapter {source} -> {load_dir}", flush=True)
    model, tokenizer = engine1.load_fast_model(str(load_dir), spec, max_length)
    model.eval()
    specials = engine1.model_special_tokens(tokenizer)
    started = time.perf_counter()
    # 프롬프트마다 새 대화로 한 번만 생성한다.
    for position, record in enumerate(records, 1):
        if record["record_id"] in done:
            continue
        messages = build_messages(record["eojeols"], record["evidence_text"])
        item_started_at, item_started = engine1.utc_now(), time.perf_counter()
        raw = answer = error = None
        try:
            raw, usage = engine1.generate_once(model, tokenizer, messages,
                                               reasoning_strength=DECODING.get("reasoning_strength"),
                                               max_new_tokens=max_new, template_extras=DECODING["template_extras"])
            answer = engine1.extract_final_channel(raw, specials)
        except (ValueError, OSError, TimeoutError, RuntimeError) as exc:
            usage, error = {}, f"{type(exc).__name__}: {exc}"
        append_jsonl(events_path, {"record_id": record["record_id"], "condition": record["condition"],
                                   "prompt_tokens": lengths[record["record_id"]], "request": messages,
                                   "raw_response": raw, "answer": answer, "usage": usage, "error": error,
                                   "adapter": str(source), "max_length": max_length, "max_new_tokens": max_new,
                                   "started_at": item_started_at, "item_seconds": round(time.perf_counter() - item_started, 3),
                                   "created_at": engine1.utc_now()})
        print(f"[{engine1.utc_now()}] task{ARGS.task} {position}/{len(records)} {record['record_id']} "
              f"{'error' if error else 'ok'} {time.perf_counter() - item_started:.1f}s "
              f"elapsed {engine1.format_hms(time.perf_counter() - started)}", flush=True)
    del model, tokenizer
    torch.cuda.empty_cache()


def unit_results(record: dict, answer: str | None, gold_row: dict, ner: dict | None) -> tuple[str, dict]:
    """(target status, per-unit correctness) of one output; status is fixed | wrong | format_failure."""
    eojeols = record["eojeols"]
    if ARGS.task == "1":
        gold = parse_analysis(json.dumps(gold_row["analyses"], ensure_ascii=False), expected_words=len(eojeols))
        try:
            pred = parse_analysis(answer or "", expected_words=len(eojeols))
        except ValueError:
            return "format_failure", {}
        units = {k: pred[k] == gold[k] for k in range(len(eojeols))}
        index = int(record["target"].split()[1]) - 1
        return ("fixed" if units[index] else "wrong"), units
    if ARGS.task == "2":
        gold = list(zip(gold_row["heads"], gold_row["labels"]))
        try:
            pred = prompt2.parse_parse(answer or "", expected_words=len(eojeols))
        except ValueError:
            return "format_failure", {}
        units = {k: tuple(pred[k]) == tuple(gold[k]) for k in range(len(eojeols))}
        index = int(record["target"].split()[1]) - 1
        return ("fixed" if units[index] else "wrong"), units
    spans, error = predicted_spans(answer or "", eojeols)
    if error is not None:
        return "format_failure", {}
    predicted = {tuple(s) for s in spans if s is not None}
    units = {tuple(s): tuple(s) in predicted for s in gold_row["entities"]}
    # 과잉 오답은 SFT가 만든 개체가 사라져야 고쳐진 것이다. 그 밖의 유형은 정답 개체가 나와야 한다.
    if ner["kind"] == "과잉":
        fixed = tuple(ner["sft_span"]) not in predicted
    else:
        fixed = tuple(ner["gold_span"]) in predicted
    return ("fixed" if fixed else "wrong"), units


def score() -> None:
    """Per prompt: target fixed or not, and collateral damage against the re-run none condition."""
    records = {r["record_id"]: r for r in read_jsonl(OUT / "prompts.jsonl")}
    events = {e["record_id"]: e for e in read_jsonl(OUT / "events.jsonl")}
    gold = {r["item_id"]: r for r in read_jsonl(DATA_DIR / f"gold_{SPLIT}.jsonl")}
    ner = ner_sample_spans() if ARGS.task == "3" else {}
    results = {}
    for record_id, record in records.items():
        event = events.get(record_id)
        if event is None:
            continue
        status, units = unit_results(record, event["answer"], gold[record["item_id"]], ner.get(record["sample_no"]))
        results[record_id] = (status, units)
    rows = []
    # 대상마다 조항 없음(재실행) 결과를 기준으로 부수 변화를 센다.
    for record_id, record in records.items():
        if record_id not in results:
            continue
        status, units = results[record_id]
        none_status, none_units = results.get(f"{record['sample_no']}-none", (None, {}))
        target_key = None
        if ARGS.task in ("1", "2"):
            target_key = int(record["target"].split()[1]) - 1
        elif ner.get(record["sample_no"], {}).get("gold_span"):
            target_key = tuple(ner[record["sample_no"]]["gold_span"])
        broken = sum(1 for k, ok in none_units.items() if ok and k != target_key and units and not units.get(k, False))
        rows.append({"task": ARGS.task, "adapter": ARGS.adapter, "sample_no": record["sample_no"],
                     "item_id": record["item_id"], "error_type": record["error_type"], "record_id": record_id,
                     "condition": record["condition"], "judges": ";".join(record["judges"]),
                     "clauses": ";".join(record["clauses"]), "evidence_chars": record["evidence_chars"],
                     "prompt_tokens": events[record_id]["prompt_tokens"], "status": status,
                     "none_status": none_status, "collateral_broken": broken if units else None})
    with (OUT / "items.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"task": ARGS.task, "adapter": ARGS.adapter, "model": ARGS.model, "split": SPLIT,
               "created_at": engine1.utc_now(), "conditions": {}}
    # 조건별·판정자별로 고쳐진 대상 수를 센다. 판정자 일치(두 사람 모두 a) 여부로도 나눈다.
    targets = {t["sample_no"]: t for t in load_targets()}
    for condition in ("none", "judged", "unrelated"):
        subset = [r for r in rows if r["condition"] == condition]
        line = {"prompts": len(subset), "fixed": sum(r["status"] == "fixed" for r in subset),
                "format_failure": sum(r["status"] == "format_failure" for r in subset),
                "collateral_broken_total": sum(r["collateral_broken"] or 0 for r in subset)}
        for judge in JUDGES:
            mine = [r for r in subset if judge in r["judges"].split(";")]
            line[f"fixed_{judge}"] = f"{sum(r['status'] == 'fixed' for r in mine)}/{len(mine)}"
        both = [r for r in subset if len(targets[r["sample_no"]]["judged"]) == 2]
        line["fixed_both_judged_a"] = f"{sum(r['status'] == 'fixed' for r in both)}/{len(both)}"
        summary["conditions"][condition] = line
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    {"build": build, "run": run, "score": score}[ARGS.stage]()

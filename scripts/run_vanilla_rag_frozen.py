#!/usr/bin/env python3
"""Vanilla + RAG (test) for Tasks 1-2 on the same frozen evidence as the SFT + RAG run (sftfix-e3).

This script runs the base model with
    prompt    the frozen v2-minimal prompt of the vanilla run, evidence above the input
              (task*_engine make_messages(eojeols, evidence) — the same builder sftfix-e3 sft_rag used)
    evidence  Task 1 runs/task1/evidence_sft/v4/evidence_test.jsonl, Task 2 runs/task2/evidence_sft/v3/...
    decoding  greedy, format_retries 0, max_new_tokens 768, Qwen enable_thinking=False (as the vanilla run);
              only max_length grows to 6912 (= sftfix eval: 6144 + 768) so no prompt is cut.
Before any generation it checks, per item, that sha256(evidence_text) equals the evidence_sha256 the
sftfix-e3 sft_rag run of the same model logged, and writes that check to evidence_check.json.
It writes under its own experiment name (…-vrag-ev4 / …-vrag-ev3).

    PYTHONPATH=src python scripts/run_vanilla_rag_frozen.py --stage check --tasks 1 2 --models gemma4_12b qwen38_27b
    PYTHONPATH=src setsid nohup python scripts/run_vanilla_rag_frozen.py --gpu 0 --tasks 1 2 --models gemma4_12b \
        > runs/vanilla_rag_frozen_gemma.log 2>&1 &
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def parse_args() -> argparse.Namespace:
    """GPU, tasks, models and stage; parsed before torch is imported."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--tasks", nargs="+", choices=("1", "2"), default=["1", "2"])
    parser.add_argument("--models", nargs="+", choices=("gemma4_12b", "qwen38_27b"), required=True)
    # check: CPU only (evidence hashes + token lengths). run: check, generate, then score. score: score only.
    parser.add_argument("--stage", choices=("check", "run", "score"), default="run")
    return parser.parse_args()


ARGS = parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.gpu
os.environ.setdefault("HF_HOME", str(Path.home() / "llm-models" / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment import task1_engine_v2 as engine1  # noqa: E402
from annotation_experiment import task1_reporting_v2 as reporting1  # noqa: E402
from annotation_experiment import task2_engine as engine2  # noqa: E402
from annotation_experiment import task2_reporting as reporting2  # noqa: E402
from annotation_experiment import task2_prompt as prompt2  # noqa: E402
from annotation_experiment.task1_data_v3 import DATA_DIR as DATA_DIR1  # noqa: E402
from annotation_experiment.task1_morphology_v2 import append_jsonl, parse_analysis, read_jsonl  # noqa: E402
from annotation_experiment.task2_data import DATA_DIR as DATA_DIR2  # noqa: E402

CONDITION = "vanilla_rag"
RUN_DATE = "2026-10-26"
MAX_LENGTH = 6144 + 768  # sftfix-e3 평가와 같은 값. 실측 최장 프롬프트 5,232토큰 + 768.
# 과업별로 다른 것: 엔진(프롬프트·디코딩), 데이터, 증거판, 형식 검사, 채점·결과표.
TASKS = {
    "1": {"engine": engine1, "reporting": reporting1, "data": DATA_DIR1, "evidence_version": "v4",
          "experiment": "task1-morphology-written-v4-minprompt-vrag-ev4",
          "check": lambda answer, n: parse_analysis(answer, expected_words=n),
          "format_error": "이전 응답은 출력 형식 오류다. 입력과 길이 및 순서가 같은 JSON 문자열 배열만 출력하라."},
    "2": {"engine": engine2, "reporting": reporting2, "data": DATA_DIR2, "evidence_version": "v3",
          "experiment": "task2-dependency-written-v2-minprompt-vrag-ev3",
          "check": lambda answer, n: prompt2.parse_parse(answer, expected_words=n),
          "format_error": engine2.FORMAT_ERROR_MESSAGE},
}


# 무작위 조항 조건: VRAG_EVIDENCE_VARIANT=rand 이면 선별되지 않은 조항으로 만든 증거(variants/rand)를 쓴다.
# 실험 이름과 날짜 폴더를 바꿔 기본 Vanilla + RAG 로그·결과표 행과 섞이지 않게 한다.
EVIDENCE_VARIANT = os.environ.get("VRAG_EVIDENCE_VARIANT", "")
if EVIDENCE_VARIANT:
    RUN_DATE = "2026-11-15"
    for _spec in TASKS.values():
        _spec["experiment"] += f"-ev{EVIDENCE_VARIANT}"


def evidence_dir(task: str) -> Path:
    """Frozen evidence folder of a task, or its variant folder when a variant is requested."""
    base = ROOT / "runs" / f"task{task}" / "evidence_sft" / TASKS[task]["evidence_version"]
    return base / "variants" / EVIDENCE_VARIANT if EVIDENCE_VARIANT else base


def task_paths(task: str, model_key: str) -> dict[str, Path]:
    """Evidence file, the sftfix-e3 sft_rag events to compare against, and this run's log paths."""
    spec = TASKS[task]
    run_dir = ROOT / "runs" / f"task{task}" / RUN_DATE / spec["experiment"]
    return {"evidence": evidence_dir(task) / "evidence_test.jsonl",
            "sft_rag": ROOT / "runs" / f"task{task}" / "evidence_sft" / "sftfix-e3" / model_key / "test" / "sft_rag_events.jsonl",
            "run_dir": run_dir, "log": run_dir / "logs" / f"{model_key}_{CONDITION}.jsonl",
            "check": run_dir / f"evidence_check_{model_key}.json"}


def decoding(task: str, model_key: str) -> dict:
    """Vanilla decoding of this task and model; only max_length grows."""
    return {**TASKS[task]["engine"].DECODING[model_key], "max_length": MAX_LENGTH}


def check_evidence(task: str, model_key: str) -> dict[str, dict]:
    """Load the frozen evidence and prove it is item-for-item what sftfix-e3 sft_rag used.

    Returns evidence records by item_id. Raises before any GPU work on a missing item or a hash mismatch.
    """
    paths = task_paths(task, model_key)
    test_ids = [row["item_id"] for row in read_jsonl(TASKS[task]["data"] / "inputs_test.jsonl")]
    evidence = {row["item_id"]: row for row in read_jsonl(paths["evidence"])}
    sft_rag = {row["item_id"]: row["evidence_sha256"] for row in read_jsonl(paths["sft_rag"])}
    mismatched, recomputed_bad = [], []
    # 문항마다 (1) 증거 본문의 해시가 기록값과 같은지, (2) sft_rag가 기록한 해시와 같은지 본다.
    for item_id in test_ids:
        record = evidence[item_id]
        if hashlib.sha256(record["evidence_text"].encode("utf-8")).hexdigest() != record["evidence_sha256"]:
            recomputed_bad.append(item_id)
        # 변형 증거는 sft_rag의 증거와 일부러 다르므로 이 대조를 건너뛴다(본문 해시 검사는 그대로).
        if not EVIDENCE_VARIANT and sft_rag.get(item_id) != record["evidence_sha256"]:
            mismatched.append(item_id)
    report = {"task": task, "model_key": model_key, "evidence_file": str(paths["evidence"].relative_to(ROOT)),
              "evidence_file_sha256": hashlib.sha256(paths["evidence"].read_bytes()).hexdigest(),
              "compared_with": str(paths["sft_rag"].relative_to(ROOT)), "items": len(test_ids),
              "identical_to_sft_rag": len(test_ids) - len(mismatched), "mismatched": mismatched[:20],
              "text_hash_errors": recomputed_bad[:20], "created_at": engine1.utc_now()}
    paths["check"].parent.mkdir(parents=True, exist_ok=True)
    paths["check"].write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[{engine1.utc_now()}] task{task} {model_key} evidence identical to sft_rag: "
          f"{report['identical_to_sft_rag']}/{len(test_ids)}, text hash errors {len(recomputed_bad)}", flush=True)
    if mismatched or recomputed_bad or len(evidence) != len(test_ids):
        raise ValueError(f"evidence check failed: {paths['check']}")
    return evidence


def audit_lengths(task: str, model_key: str, tokenizer, evidence: dict[str, dict]) -> int:
    """Longest prompt in tokens; abort if prompt + max_new_tokens would not fit max_length."""
    engine, dec = TASKS[task]["engine"], decoding(task, model_key)
    longest, overlong = 0, []
    # 모든 test 문항의 프롬프트를 실제 chat template으로 세어 본다.
    for row in read_jsonl(TASKS[task]["data"] / "inputs_test.jsonl"):
        messages = engine.make_messages(row["input"]["eojeols"], evidence[row["item_id"]]["evidence_text"])
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                return_dict=True, **(dec["template_extras"] or {}))
        ids = encoded["input_ids"]
        count = len(ids[0] if ids and isinstance(ids[0], list) else ids)
        longest = max(longest, count)
        if count + int(dec["max_new_tokens"]) > dec["max_length"]:
            overlong.append((row["item_id"], count))
    print(f"[{engine1.utc_now()}] task{task} {model_key} longest prompt {longest} tokens; "
          f"over budget {len(overlong)}", flush=True)
    if overlong:
        raise ValueError(f"{len(overlong)} prompts exceed max_length {dec['max_length']}: {overlong[:5]}")
    return longest


def run_task(model, tokenizer, task: str, model_key: str, revision: str, evidence: dict[str, dict]) -> None:
    """One fresh conversation per test item, no retry, resumable; same event schema as the main engines."""
    spec, engine, dec = TASKS[task], TASKS[task]["engine"], decoding(task, model_key)
    paths = task_paths(task, model_key)
    rows = read_jsonl(spec["data"] / "inputs_test.jsonl")
    expected_decoding = {"do_sample": False, "format_retries": engine1.FORMAT_RETRIES, **dec}
    previous = {r["item_id"]: r for r in read_jsonl(paths["log"])} if paths["log"].exists() else {}
    # 이어 돌리기는 같은 디코딩·증거로 쓴 기록에만 허용한다.
    for item_id, old in previous.items():
        assert old["decoding"] == expected_decoding and old["revision"] == revision, f"{item_id}: different settings"
        assert old["evidence_sha256"] == evidence[item_id]["evidence_sha256"], f"{item_id}: different evidence"
    sidecar = engine1.logprob_path(paths["run_dir"], model_key, CONDITION)
    scoring, specials = engine1.logprob_fields(), engine1.model_special_tokens(tokenizer)
    total, to_run, ran, started = len(rows), len(rows) - len(previous), 0, time.perf_counter()
    print(f"[{engine1.utc_now()}] task{task} {model_key} {CONDITION} start: {len(previous)}/{total} logged, "
          f"{to_run} to run, decoding={dec}", flush=True)
    # 문항 순회: 증거 붙인 프롬프트 -> 생성 1회 -> 형식 확인 -> 종결 이벤트 -> 진행 줄.
    for position, row in enumerate(rows, start=1):
        item_id = row["item_id"]
        if item_id in previous:
            continue
        eojeols, record = row["input"]["eojeols"], evidence[item_id]
        messages = engine.make_messages(eojeols, record["evidence_text"])
        item_started_at, item_started = engine1.utc_now(), time.perf_counter()
        attempts, parsed, answer = [], None, None
        # FORMAT_RETRIES는 0이라 한 번만 돈다. 전송 오류만 기록하고, 오답은 재시도하지 않는다.
        for attempt_index in range(engine1.FORMAT_RETRIES + 1):
            attempt_started_at = engine1.utc_now()
            try:
                raw, usage, logprobs = engine1.generate_scored(
                    model, tokenizer, messages, max_new_tokens=dec["max_new_tokens"],
                    template_extras=dec["template_extras"])
                engine1.append_logprobs(sidecar, item_id, model_key, CONDITION, attempt_index, logprobs)
                answer = engine1.extract_final_channel(raw, specials)
                try:
                    parsed = spec["check"](answer, len(eojeols))
                    error = None
                except ValueError as exc:
                    error = f"{type(exc).__name__}: {exc}"
                attempts.append({"attempt_index": attempt_index, "request": messages, "raw_response": raw,
                                 "answer": answer, "usage": usage, "error": error,
                                 "started_at": attempt_started_at, "ended_at": engine1.utc_now()})
                if parsed is not None:
                    break
                messages = messages + [{"role": "assistant", "content": answer},
                                       {"role": "user", "content": spec["format_error"]}]
            except (OSError, TimeoutError, RuntimeError) as exc:
                attempts.append({"attempt_index": attempt_index, "request": messages, "raw_response": None,
                                 "error": f"{type(exc).__name__}: {exc}",
                                 "started_at": attempt_started_at, "ended_at": engine1.utc_now()})
                if isinstance(exc, RuntimeError):
                    break  # 모델/GPU 오류는 재시도 대상이 아니다.
        event = {"item_id": item_id, "model_key": model_key, "condition": CONDITION,
                 "model_id": engine1.MODELS[model_key]["repo"], "revision": revision, "adapter_dir": None,
                 "prompt_sha256": engine.PROMPT_SHA256, "prompt_version": engine.PROMPT_VERSION,
                 "evidence_version": spec["evidence_version"], "evidence_sha256": record["evidence_sha256"],
                 "evidence_sections": record.get("sections"), **scoring, "decoding": expected_decoding,
                 "status": "parsed" if parsed is not None else "failed", "attempts": attempts,
                 "analysis": answer if parsed is not None else None, "started_at": item_started_at,
                 "item_seconds": round(time.perf_counter() - item_started, 3), "created_at": engine1.utc_now()}
        append_jsonl(paths["log"], event)
        ran += 1
        elapsed = time.perf_counter() - started
        print(f"[{engine1.utc_now()}] task{task} {model_key} {CONDITION} {position}/{total} "
              f"({position / total * 100:.1f}%) {item_id} {event['status']} {event['item_seconds']:.1f}s "
              f"elapsed {engine1.format_hms(elapsed)} eta {engine1.format_hms(elapsed / ran * (to_run - ran))}",
              flush=True)
    print(f"[{engine1.utc_now()}] task{task} {model_key} {CONDITION} done: {ran} generated in "
          f"{engine1.format_hms(time.perf_counter() - started)} -> {paths['log']}", flush=True)


def score_task(task: str, model_key: str) -> None:
    """Score the finished log and add one row to results/task{N}_results.csv (gold read only here)."""
    spec, engine, dec = TASKS[task], TASKS[task]["engine"], decoding(task, model_key)
    paths = task_paths(task, model_key)
    records = read_jsonl(paths["log"])
    inputs = read_jsonl(spec["data"] / "inputs_test.jsonl")
    assert len(records) == len(inputs) == len({r["item_id"] for r in records}), f"incomplete log: {paths['log']}"
    sentences = {row["item_id"]: " ".join(row["input"]["eojeols"]) for row in inputs}
    check = json.loads(paths["check"].read_text(encoding="utf-8"))
    provenance = {"model_id": engine1.MODELS[model_key]["repo"], "revision": engine1.MODELS[model_key]["revision"],
                  "domain": "written", "max_length": dec["max_length"], "max_new_tokens": dec["max_new_tokens"],
                  "do_sample": False, "format_retries": engine1.FORMAT_RETRIES, "git_commit": engine1.git_commit(),
                  "note": f"{spec['experiment']}/{model_key}; evidence {check['evidence_file']} "
                          f"(identical to sftfix-e3 sft_rag {check['identical_to_sft_rag']}/{check['items']})"}
    # Task 1과 Task 2는 채점·결과표 함수의 인자가 조금 다르다.
    if task == "1":
        gold = {r["item_id"]: engine1.serialize_analyses(r["analyses"]) for r in read_jsonl(spec["data"] / "gold_test.jsonl")}
        stats = json.loads((paths["evidence"].parent / "build_stats.json").read_text(encoding="utf-8"))
        provenance |= {"retrieval_config_id": stats["retrieval_config_id"], "corpus_version": "", "retrieval_k": ""}
        rows = reporting1.build_item_rows(records=records, gold_by_id=gold, sentences_by_id=sentences,
                                          domain="written", max_new_tokens=int(dec["max_new_tokens"]))
        reporting1.export_condition(experiment=spec["experiment"], model_key=model_key, condition=CONDITION,
                                    item_rows=rows, summary=reporting1.summarize_item_rows(rows), provenance=provenance)
    else:
        gold = engine2.load_gold()
        rows = reporting2.build_item_rows(records=records, gold_by_id=gold, sentences_by_id=sentences,
                                          domain="written", max_new_tokens=int(dec["max_new_tokens"]))
        reporting2.export_condition(experiment=spec["experiment"], model_key=model_key, condition=CONDITION,
                                    item_rows=rows, summary=reporting2.summarize_item_rows(rows),
                                    gold_by_id=gold, provenance=provenance)


def check_only() -> None:
    """CPU-only: evidence hashes and token lengths with each model's own processor."""
    from transformers import AutoProcessor, AutoTokenizer
    # 모델마다 processor를 한 번 읽고 과업마다 검사한다.
    for model_key in ARGS.models:
        snapshot, _ = engine1.resolve_snapshot(engine1.MODELS[model_key])
        try:
            processor = AutoProcessor.from_pretrained(snapshot)
        except Exception:  # 글자 전용 모델은 processor가 없을 수 있다
            processor = AutoTokenizer.from_pretrained(snapshot)
        for task in ARGS.tasks:
            audit_lengths(task, model_key, processor, check_evidence(task, model_key))


def main() -> None:
    """Run the requested stage for every model, then every task (one model load per task)."""
    for task in ARGS.tasks:
        TASKS[task]["engine"].check_protocol()
    if ARGS.stage == "check":
        check_only()
        return
    if ARGS.stage == "run":
        import torch
        engine1.gpu_preflight()
        # 모델마다 과업을 차례로 돈다. 과업마다 모델을 새로 올려 상태가 섞이지 않게 한다.
        for model_key in ARGS.models:
            for task in ARGS.tasks:
                evidence = check_evidence(task, model_key)
                spec = engine1.MODELS[model_key]
                snapshot, revision = engine1.resolve_snapshot(spec)
                model, tokenizer = engine1.load_fast_model(snapshot, spec, MAX_LENGTH)
                try:
                    audit_lengths(task, model_key, tokenizer, evidence)
                    model.eval()
                    run_task(model, tokenizer, task, model_key, revision, evidence)
                finally:
                    del model, tokenizer
                    gc.collect()
                    torch.cuda.empty_cache()
                score_task(task, model_key)
        return
    # score 단계: 이미 끝난 로그만 다시 채점한다.
    for model_key in ARGS.models:
        for task in ARGS.tasks:
            score_task(task, model_key)


if __name__ == "__main__":
    main()

"""Task 2 (dependency parsing) engine with strictly separate Vanilla and SFT phases.

Model loading, generation and answer-channel extraction are imported unchanged
from task1_engine_v2, so both tasks run the same models the same way. Everything
task-specific (data, prompt, logs, training data, scoring) is defined here.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

from annotation_experiment import task2_reporting as reporting
from annotation_experiment.task1_engine_v2 import (
    EPOCHS,
    FORMAT_RETRIES,
    GRAD_ACCUM,
    LEARNING_RATE,
    LORA_ALPHA,
    LORA_R,
    MICROBATCH,
    MODEL_KEYS,
    MODELS,
    chat_token_count,
    extract_final_channel,
    format_hms,
    LOGPROB_TOPK,
    append_logprobs,
    generate_scored,
    logprob_fields,
    logprob_path,
    git_commit,
    load_fast_model,
    model_special_tokens,
    processing_eos_token,
    resolve_snapshot,
    utc_now,
    validate_selection,
)
from annotation_experiment.task1_morphology_v2 import append_jsonl, read_jsonl, sha256_file, write_once
from annotation_experiment.task2_data import DATA_DIR, LIMITS, SEED, validate_ready_dataset
from annotation_experiment.task2_prompt import (
    PROMPT,
    PROMPT_SHA256,
    PROMPT_VERSION,
    make_messages,
    make_training_messages,
    parse_parse,
)

# --- Frozen protocol ---------------------------------------------------------
# Change these only together with a new EXPERIMENT_NAME so incompatible artifacts
# cannot be resumed.
ROOT = Path(__file__).resolve().parents[2]
# Minimal prompt, two models, logprobs on every run. The data split is data/task2/dependency-written-v1.
EXPERIMENT_NAME = "task2-dependency-written-v2-minprompt"
DOMAIN = "written"
RUN_DATE = "2026-09-28"
RUN_DIR = ROOT / "runs" / "task2" / RUN_DATE / EXPERIMENT_NAME
CONDITIONS = ("vanilla", "sft")
# Measured on train+dev with each model's own chat template:
#   longest full SFT sequence 1669 (gemma) / 1577 (qwen) tokens
#   longest gold completion   480 / 440; longest test prompt 1169 / 1101
# 2048 covers every training row; 768 new tokens leaves ~60% headroom over the
# longest train/dev answer. audit_token_lengths aborts if either guess is wrong.
MAX_LENGTH = 2048
MAX_NEW_TOKENS = 768
# Same per-model switches as Task 1: Qwen's thinking off.
DECODING = {
    "gemma4_12b": {"max_length": MAX_LENGTH, "max_new_tokens": MAX_NEW_TOKENS,
                   "template_extras": {}},
    "qwen38_27b": {"max_length": MAX_LENGTH, "max_new_tokens": MAX_NEW_TOKENS,
                   "template_extras": {"enable_thinking": False}},
}
assert set(DECODING) == set(MODEL_KEYS), "Every model needs an explicit decoding spec"
FORMAT_ERROR_MESSAGE = ("이전 응답은 출력 형식 오류다. "
                        "입력과 길이 및 순서가 같은 [지배소 어절 번호, 의존 관계 태그] JSON 배열만 출력하라.")


def check_protocol() -> None:
    """Refuse to start unless the protocol constants are internally consistent."""
    assert all(MODELS[key]["revision"] for key in MODEL_KEYS), "Pin all three Hub commit SHAs"
    assert LIMITS == {"train": 10_000, "dev": 1_250, "test": 1_250}
    assert FORMAT_RETRIES == 0, "Task 2 inherits Task 1's single-attempt protocol"
    validate_ready_dataset()


def gpu_preflight() -> None:
    """Check the visible GPU and the frozen data before any model download."""
    import platform
    import torch
    assert torch.cuda.is_available(), "CUDA GPU required"
    validate_ready_dataset()
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected exactly 1 visible GPU, saw {torch.cuda.device_count()}; "
                           "set CUDA_VISIBLE_DEVICES before importing torch (restart the kernel).")
    print({"gpu": torch.cuda.get_device_name(0),
           "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
           "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version()})


def audit_token_lengths(tokenizer, model_key: str, condition: str = "vanilla") -> None:
    """Abort before inference if any SFT target or test prompt would be truncated."""
    decoding = DECODING[model_key]
    overlong = []
    if condition == "sft":
        # Training targets must fit whole, with a small margin for template tokens.
        for split_name in ("train", "dev"):
            for row in read_jsonl(DATA_DIR / f"sft_{split_name}.jsonl"):
                prompt, completion = make_training_messages(row)
                count = chat_token_count(tokenizer, prompt + completion, add_generation_prompt=False)
                if count > MAX_LENGTH - 8:
                    overlong.append((split_name, row["item_id"], count))
    # Test prompts must leave room for the full generation budget.
    for row in read_jsonl(DATA_DIR / "inputs_test.jsonl"):
        count = chat_token_count(tokenizer, make_messages(row["input"]["eojeols"]),
                                 add_generation_prompt=True)
        if count + decoding["max_new_tokens"] > decoding["max_length"]:
            overlong.append((condition, row["item_id"], count + decoding["max_new_tokens"]))
    if overlong:
        raise ValueError(f"Token budget exceeded for {len(overlong)} items; examples: {overlong[:5]}. "
                         "Revise the length protocol and use a new EXPERIMENT_NAME.")


def run_condition(model, tokenizer, model_key: str, condition: str, revision: str,
                  adapter_dir: Path | None) -> Path:
    """Append one terminal event per test item; never load the gold manifest."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    test_rows = read_jsonl(DATA_DIR / "inputs_test.jsonl")
    decoding = DECODING[model_key]
    run_path = RUN_DIR / "logs" / f"{model_key}_{condition}.jsonl"
    sidecar_path = logprob_path(RUN_DIR, model_key, condition)
    scoring = logprob_fields()
    logged = read_jsonl(run_path) if run_path.exists() else []
    previous = {row["item_id"]: row for row in logged}
    if len(previous) != len(logged):
        raise ValueError(f"Duplicate terminal events: {run_path}")
    expected_decoding = {"do_sample": False, "format_retries": FORMAT_RETRIES, **decoding}
    stale = [item_id for item_id, row in previous.items() if row.get("decoding") != expected_decoding]
    if stale:
        raise ValueError(f"{len(stale)} existing events used different decoding (e.g. {stale[:3]}). "
                         f"Delete the log or use a new EXPERIMENT_NAME: {run_path}")
    total = len(test_rows)
    to_run = total - len(previous)
    ran = 0
    condition_started = time.perf_counter()
    specials = model_special_tokens(tokenizer)
    print(f"[{utc_now()}] {model_key} {condition} start: {len(previous)}/{total} already logged, "
          f"{to_run} to run, decoding={decoding}", flush=True)
    # One independent run per test item, in frozen manifest order.
    for position, row in enumerate(test_rows, start=1):
        item_id = row["item_id"]
        eojeols = row["input"]["eojeols"]
        # A resumed run keeps the earlier event, but only under identical provenance.
        if item_id in previous:
            old = previous[item_id]
            assert old["revision"] == revision and old["prompt_sha256"] == PROMPT_SHA256
            assert old.get("logprob_topk") == LOGPROB_TOPK, f"{item_id} was logged without the same logprob top-k"
            assert old["condition"] == condition
            assert old["adapter_dir"] == (str(adapter_dir) if adapter_dir else None)
            continue
        attempts = []
        parsed = None
        answer = None
        item_started_at = utc_now()
        item_started = time.perf_counter()
        messages = make_messages(eojeols)
        # Retry only an output format or transport failure, never a wrong prediction.
        for attempt_index in range(FORMAT_RETRIES + 1):
            attempt_started_at = utc_now()
            try:
                raw, usage, logprobs = generate_scored(
                    model, tokenizer, messages,
                    reasoning_strength=decoding.get("reasoning_strength"),
                    max_new_tokens=decoding["max_new_tokens"],
                    template_extras=decoding["template_extras"])
                # The sidecar record is written before the terminal event (see append_logprobs).
                append_logprobs(sidecar_path, item_id, model_key, condition, attempt_index, logprobs)
                answer = extract_final_channel(raw, specials)
                try:
                    parsed = parse_parse(answer, expected_words=len(eojeols))
                    error = None
                except ValueError as exc:
                    error = f"{type(exc).__name__}: {exc}"
                attempts.append({"attempt_index": attempt_index, "request": messages,
                                 "raw_response": raw, "answer": answer, "usage": usage,
                                 "error": error, "started_at": attempt_started_at,
                                 "ended_at": utc_now()})
                if parsed is not None:
                    break
                messages = messages + [{"role": "assistant", "content": answer},
                                       {"role": "user", "content": FORMAT_ERROR_MESSAGE}]
            except (OSError, TimeoutError) as exc:
                attempts.append({"attempt_index": attempt_index, "request": messages,
                                 "raw_response": None, "error": f"{type(exc).__name__}: {exc}",
                                 "started_at": attempt_started_at, "ended_at": utc_now()})
            except RuntimeError as exc:
                attempts.append({"attempt_index": attempt_index, "request": messages,
                                 "raw_response": None, "error": f"{type(exc).__name__}: {exc}",
                                 "started_at": attempt_started_at, "ended_at": utc_now()})
                break  # A model/GPU failure is terminal, not a retryable transport error.
        event = {"item_id": item_id, "model_key": model_key, "condition": condition,
                 "model_id": MODELS[model_key]["repo"], "revision": revision,
                 "adapter_dir": str(adapter_dir) if adapter_dir else None,
                 "prompt_sha256": PROMPT_SHA256, "prompt_version": PROMPT_VERSION,
                 "decoding": expected_decoding, **scoring,
                 "status": "parsed" if parsed is not None else "failed", "attempts": attempts,
                 "analysis": answer if parsed is not None else None,
                 "started_at": item_started_at,
                 "item_seconds": round(time.perf_counter() - item_started, 3),
                 "created_at": utc_now()}
        append_jsonl(run_path, event)
        # One progress line per item: position, status, speed and ETA.
        ran += 1
        elapsed = time.perf_counter() - condition_started
        eta = format_hms(elapsed / ran * (to_run - ran))
        print(f"[{utc_now()}] {model_key} {condition} {position}/{total} "
              f"({position / total * 100:.1f}%) {item_id} {event['status']} "
              f"attempts {len(attempts)} {event['item_seconds']:.1f}s "
              f"elapsed {format_hms(elapsed)} eta {eta}", flush=True)
    print(f"[{utc_now()}] {model_key} {condition} done: {ran} items generated in "
          f"{format_hms(time.perf_counter() - condition_started)}, {total} total -> {run_path}", flush=True)
    return run_path


def adapter_path(model_key: str) -> Path:
    """Path of this model's Task 2 adapter."""
    return ROOT / "models" / "task2_dependency" / EXPERIMENT_NAME / model_key / "adapter"


def train_one(model, tokenizer, model_key: str, revision: str, dataset_hash: str) -> Path:
    """Train one dependency adapter from this model's unmodified base (Task 1 hyperparameters)."""
    import torch
    from importlib.metadata import version
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel
    adapter_dir = adapter_path(model_key)
    meta_path = adapter_dir / "task2_training_metadata.json"
    # Reuse an existing adapter only when it came from the same base, data and prompt.
    if adapter_dir.exists():
        assert meta_path.is_file(), f"Existing adapter lacks metadata: {adapter_dir}"
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        assert previous["revision"] == revision and previous["dataset_sha256"] == dataset_hash
        assert previous["prompt_sha256"] == PROMPT_SHA256
        return adapter_dir
    # Prompt/completion pairs; loss falls on the completion only.
    datasets = {}
    for split_name in ("train", "dev"):
        pairs = [make_training_messages(row) for row in read_jsonl(DATA_DIR / f"sft_{split_name}.jsonl")]
        datasets[split_name] = Dataset.from_list([{"prompt": prompt, "completion": completion}
                                                  for prompt, completion in pairs])
    model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True, r=LORA_R,
        lora_alpha=LORA_ALPHA, lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth",
        random_state=SEED)
    args = SFTConfig(output_dir=str(RUN_DIR / "checkpoints" / model_key), seed=SEED, data_seed=SEED,
        max_length=MAX_LENGTH, completion_only_loss=True, num_train_epochs=EPOCHS,
        eos_token=processing_eos_token(tokenizer),
        learning_rate=LEARNING_RATE, per_device_train_batch_size=MICROBATCH,
        per_device_eval_batch_size=1, gradient_accumulation_steps=GRAD_ACCUM,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        logging_steps=50, optim="adamw_8bit", gradient_checkpointing=True,
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(), report_to="none")
    trainer = SFTTrainer(model=model, args=args, train_dataset=datasets["train"],
                         eval_dataset=datasets["dev"], processing_class=tokenizer)
    # Fail before learning if truncation masks away every target token.
    sample = trainer.train_dataset[0]
    mask = sample.get("completion_mask", sample.get("labels"))
    assert mask is not None and any(value != -100 and value != 0 for value in mask), "No assistant target tokens"
    torch.cuda.reset_peak_memory_stats(0)
    started_at = utc_now()
    started = time.perf_counter()
    print(f"[{started_at}] {model_key} sft train start: {len(datasets['train'])} train rows, "
          f"{EPOCHS} epochs", flush=True)
    result = trainer.train()
    eval_result = trainer.evaluate()
    elapsed = time.perf_counter() - started
    adapter_dir.mkdir(parents=True, exist_ok=False)
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    meta = {"model_key": model_key, "revision": revision, "dataset_sha256": dataset_hash,
            "prompt_sha256": PROMPT_SHA256, "prompt_version": PROMPT_VERSION,
            "git_commit": git_commit(), "seed": SEED,
            "max_length": MAX_LENGTH, "epochs": EPOCHS, "learning_rate": LEARNING_RATE,
            "microbatch": MICROBATCH, "gradient_accumulation": GRAD_ACCUM,
            "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "train_loss": result.training_loss,
            "eval_loss": eval_result.get("eval_loss"), "training_seconds": elapsed,
            "started_at": started_at, "ended_at": utc_now(),
            "peak_vram_bytes": int(torch.cuda.max_memory_allocated(0)),
            "unsloth_version": version("unsloth"), "trl_version": version("trl"),
            "transformers_version": version("transformers"), "torch_version": torch.__version__}
    write_once(meta_path, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(f"[{utc_now()}] {model_key} sft train done in {format_hms(elapsed)} -> {adapter_dir}", flush=True)
    return adapter_dir


def free_gpu() -> None:
    """Return GPU memory after the caller has deleted its model references."""
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def run_vanilla(model_key: str) -> None:
    """Run only the Vanilla condition for one model."""
    spec = MODELS[model_key]
    snapshot, revision = resolve_snapshot(spec)
    model, tokenizer = load_fast_model(snapshot, spec, DECODING[model_key]["max_length"])
    try:
        audit_token_lengths(tokenizer, model_key, "vanilla")
        model.eval()
        run_condition(model, tokenizer, model_key, "vanilla", revision, None)
    finally:
        del model, tokenizer
        free_gpu()


def run_sft(model_key: str) -> None:
    """Train, reload the saved adapter, and run only the SFT condition for one model."""
    spec = MODELS[model_key]
    snapshot, revision = resolve_snapshot(spec)
    dataset_hash = sha256_file(DATA_DIR / "dataset_manifest.json")
    model, tokenizer = load_fast_model(snapshot, spec, MAX_LENGTH)
    try:
        audit_token_lengths(tokenizer, model_key, "sft")
        adapter_dir = train_one(model, tokenizer, model_key, revision, dataset_hash)
    finally:
        del model, tokenizer
        free_gpu()
    # Evaluate the saved artifact, not the in-memory training object.
    sft_model, sft_tokenizer = load_fast_model(str(adapter_dir), spec, DECODING[model_key]["max_length"])
    try:
        sft_model.eval()
        run_condition(sft_model, sft_tokenizer, model_key, "sft", revision, adapter_dir)
    finally:
        del sft_model, sft_tokenizer
        free_gpu()


# --- Evaluation (the only code that reads gold) -------------------------------

def load_gold() -> dict[str, list[tuple[int, str]]]:
    """Frozen test gold as {item_id: [(head, label), ...]}."""
    rows = read_jsonl(DATA_DIR / "gold_test.jsonl")
    gold = {row["item_id"]: list(zip(row["heads"], row["labels"])) for row in rows}
    assert len(gold) == len(rows), "Duplicate test gold IDs"
    return gold


def evaluate_condition(model_key: str, condition: str):
    """Score one completed condition against frozen gold; returns (item_rows, summary, gold)."""
    gold_by_id = load_gold()
    sentences_by_id = {row["item_id"]: " ".join(row["input"]["eojeols"])
                       for row in read_jsonl(DATA_DIR / "inputs_test.jsonl")}
    path = RUN_DIR / "logs" / f"{model_key}_{condition}.jsonl"
    records = read_jsonl(path)
    # A partial or mismatched log must never be scored as if it were the run.
    assert len(records) == len(gold_by_id), f"Incomplete condition: {path}"
    assert {row["item_id"] for row in records} == set(gold_by_id), f"Unpaired IDs: {path}"
    assert {row["revision"] for row in records} == {MODELS[model_key]["revision"]}
    assert all(row["prompt_sha256"] == PROMPT_SHA256 for row in records)
    item_rows = reporting.build_item_rows(
        records=records, gold_by_id=gold_by_id, sentences_by_id=sentences_by_id,
        domain=DOMAIN, max_new_tokens=int(DECODING[model_key]["max_new_tokens"]))
    return item_rows, reporting.summarize_item_rows(item_rows), gold_by_id


def save_condition_evaluation(model_key: str, condition: str, quiet: bool = False) -> dict[str, Path]:
    """Export item CSV, per-label error CSV and one row of results/task2_results.csv."""
    item_rows, summary, gold_by_id = evaluate_condition(model_key, condition)
    decoding = DECODING[model_key]
    provenance = {"model_id": MODELS[model_key]["repo"], "revision": MODELS[model_key]["revision"],
                  "domain": DOMAIN, "max_length": decoding["max_length"],
                  "max_new_tokens": decoding["max_new_tokens"], "do_sample": False,
                  "format_retries": FORMAT_RETRIES, "git_commit": git_commit(),
                  "note": f"{EXPERIMENT_NAME}/{model_key}"}
    return reporting.export_condition(
        experiment=EXPERIMENT_NAME, model_key=model_key, condition=condition,
        item_rows=item_rows, summary=summary, gold_by_id=gold_by_id,
        provenance=provenance, quiet=quiet)


def condition_is_complete(model_key: str, condition: str) -> bool:
    """True when this condition's log holds exactly one event per frozen test item."""
    path = RUN_DIR / "logs" / f"{model_key}_{condition}.jsonl"
    return path.exists() and len(read_jsonl(path)) == int(LIMITS["test"])


def save_pair_evaluation_if_ready(model_key: str) -> Path | None:
    """Export the Vanilla/SFT side-by-side CSV once both logs are complete."""
    if not all(condition_is_complete(model_key, condition) for condition in CONDITIONS):
        return None
    vanilla_rows, vanilla_summary, _ = evaluate_condition(model_key, "vanilla")
    sft_rows, sft_summary, _ = evaluate_condition(model_key, "sft")
    path = reporting.export_pair(experiment=EXPERIMENT_NAME, model_key=model_key,
                                 left_condition="vanilla", right_condition="sft",
                                 left_rows=vanilla_rows, right_rows=sft_rows)
    print(f"\n=== sft - vanilla [{model_key}] ===")
    # One line per metric so the paired delta is readable without a spreadsheet.
    for name in reporting.SCORE_NAMES:
        left, right = float(vanilla_summary[name]) * 100, float(sft_summary[name]) * 100
        print(f"  {name:12s} vanilla {left:6.2f}%  sft {right:6.2f}%  delta {right - left:+6.2f}p")
    return path


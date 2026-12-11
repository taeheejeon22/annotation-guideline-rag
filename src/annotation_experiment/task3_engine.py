"""Task 3 (named entities, NIKL EL 2022) engine: the whole local experiment in one protocol.

Uses the same protocol as Tasks 1-2:
    * six conditions = 3 model sources x {No-RAG, RAG}
          vanilla, vanilla_rag   base model
          sft, sft_rag           adapter trained without evidence
          raft, raft_rag         adapter trained with RAFT-mixed evidence (own 80 / distractor 10 / none 10)
    * one prompt layout for every condition (task3_prompt.make_messages); RAG adds only the
      frozen evidence block of data/task3/<dataset>/evidence/<version>/, the same string per
      item in every RAG condition
    * SFT rows are token-identical to inference (sft_tokenize) and
      every row is checked before training; reasoning mode is off for every model
    * one attempt per item, no retry (FORMAT_RETRIES = 0); a
      format failure scores as an empty prediction, and a label outside the inventory is a
      wrong mention, not a format failure (task3_evaluation)
    * append-only attempt/event logs with UTC times, top-k logprob sidecar, one progress
      line per item, resumable under identical provenance (config.json per model/split)

Model loading and generation are imported unchanged from task1_engine_v2, so all tasks run
the same models the same way. Gold is read only by score().
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

from annotation_experiment import task3_evaluation as evaluation
from annotation_experiment import task3_rag as rag
from annotation_experiment.variants import SUBSET_SEED, nested_subset
from annotation_experiment.sft_tokenize import check_alignment, pretokenize
from annotation_experiment.task1_engine_v2 import (
    EPOCHS,
    GRAD_ACCUM,
    LEARNING_RATE,
    LOGPROB_TOPK,
    LORA_ALPHA,
    LORA_R,
    MICROBATCH,
    MODEL_KEYS,
    MODELS,
    append_logprobs,
    chat_token_count,
    extract_final_channel,
    format_hms,
    generate_scored,
    git_commit,
    load_fast_model,
    logprob_fields,
    model_special_tokens,
    processing_eos_token,
    resolve_snapshot,
    utc_now,
    validate_selection,
)
from annotation_experiment.task1_morphology_v2 import append_jsonl, read_jsonl, sha256_file, write_once
from annotation_experiment.task3_data import DATA_DIR, LIMITS, SEED, validate_ready_dataset
from annotation_experiment.task3_prompt import (
    PROMPT_SHA256,
    PROMPT_VERSION,
    make_messages,
    make_training_messages,
    parse_mentions,
)

# --- Frozen protocol ---------------------------------------------------------
# Change any of these only together with a new EXPERIMENT_NAME, so incompatible
# artifacts can never be resumed or mixed.
ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_NAME = "task3-ner-written-v1"
DOMAIN = "written"
RUN_DIR = ROOT / "runs" / "task3" / EXPERIMENT_NAME
EVIDENCE_DIR = DATA_DIR / "evidence" / rag.EVIDENCE_VERSION
# --- 변형(학습 시드, 학습 규모, 평가 증거). 환경변수를 주지 않으면 기본 실행과 같다. ---
#   TASK3_SEED=<정수>            학습 시드(LoRA 초기화·자료 순서). adapter·로그 폴더에 -s<시드>가 붙는다.
#   TASK3_TRAIN_ROWS=<정수>      학습 문장 수(고정 순열의 앞 N개, 규모끼리 포함 관계). 폴더에 -n<N>이 붙는다.
#   TASK3_EVIDENCE_VARIANT=rand  평가 증거 변형(선별되지 않은 무작위 조항). 평가 폴더에 -ev<변형>이 붙는다.
_SEED_ENV = os.environ.get("TASK3_SEED")
TRAIN_SEED = int(_SEED_ENV) if _SEED_ENV else SEED
TRAIN_ROWS = int(os.environ.get("TASK3_TRAIN_ROWS", "0"))
EVIDENCE_VARIANT = os.environ.get("TASK3_EVIDENCE_VARIANT", "")
RUN_TAG = (f"-n{TRAIN_ROWS}" if TRAIN_ROWS else "") + (f"-s{TRAIN_SEED}" if _SEED_ENV else "")
# 변형 실행은 결과표(results/task3_results.csv)를 갱신하지 않고 자기 폴더의 summary.json만 쓴다.
IS_VARIANT = bool(RUN_TAG or EVIDENCE_VARIANT)
# 조건 -> (모델 원천, 증거 사용). 원천 None은 base 모델이다.
CONDITIONS: dict[str, tuple[str | None, bool]] = {
    "vanilla": (None, False), "vanilla_rag": (None, True),
    "sft": ("sft", False), "sft_rag": ("sft", True),
    "raft": ("raft", False), "raft_rag": ("raft", True),
}
ADAPTERS = ("sft", "raft")
SPLITS = ("dev", "test")
# 학습 시퀀스 상한: 증거(최대 BUDGET 글자) + 입력 + 정답. audit_lengths가 실제 길이로 확인한다.
TRAIN_MAX_LENGTH = 6144
# 정답 길이 상한. train/dev 최장 정답은 861토큰(Gemma 토크나이저). audit_lengths가 80% 안쪽인지 확인한다.
MAX_NEW_TOKENS = 1536
EVAL_MAX_LENGTH = TRAIN_MAX_LENGTH + MAX_NEW_TOKENS
# 재시도 없음(Task 1·2와 같음). 예비 실행에서 재질문은 형식 실패 13건 중 0건을 고쳤다.
FORMAT_RETRIES = 0
# Qwen은 생각 모드를 끈다(추론 금지). Gemma 템플릿은 빈 생각 채널만 붙인다.
DECODING = {
    "gemma4_12b": {"max_length": EVAL_MAX_LENGTH, "max_new_tokens": MAX_NEW_TOKENS, "template_extras": {}},
    "qwen38_27b": {"max_length": EVAL_MAX_LENGTH, "max_new_tokens": MAX_NEW_TOKENS,
                   "template_extras": {"enable_thinking": False}},
}
assert set(DECODING) == set(MODEL_KEYS), "Every model needs an explicit decoding spec"


def check_protocol() -> None:
    """Refuse to start unless the protocol constants and frozen inputs are consistent."""
    assert all(MODELS[key]["revision"] for key in MODEL_KEYS), "Pin every Hub commit SHA"
    assert LIMITS == {"train": 10_000, "dev": 1_250, "test": 1_250}
    assert FORMAT_RETRIES == 0, "Task 3 runs one attempt per item"
    validate_ready_dataset()


def evidence_ready() -> bool:
    """True once the evidence version is frozen (RAG conditions and RAFT need it)."""
    return (EVIDENCE_DIR / "manifest.json").is_file()


def load_evidence(split: str) -> dict[str, dict]:
    """Frozen evidence records of one split, by item_id; refuses a partial or unfrozen version."""
    if not evidence_ready():
        raise FileNotFoundError(f"Evidence {rag.EVIDENCE_VERSION} is not frozen: run scripts/build_task3_evidence.py")
    base = EVIDENCE_DIR / "variants" / EVIDENCE_VARIANT if EVIDENCE_VARIANT else EVIDENCE_DIR
    records = {r["item_id"]: r for r in read_jsonl(base / f"evidence_{split}.jsonl")}
    inputs = {r["item_id"] for r in read_jsonl(DATA_DIR / f"inputs_{split}.jsonl")}
    assert set(records) == inputs, f"evidence_{split} does not cover the frozen {split} items"
    return records


def adapter_dir(model_key: str, adapter: str) -> Path:
    """Saved LoRA adapter of one model and training kind."""
    return ROOT / "models" / "task3_ner" / EXPERIMENT_NAME / f"{adapter}-e{EPOCHS}{RUN_TAG}" / model_key / "adapter"


def train_dir(model_key: str, adapter: str) -> Path:
    """Checkpoints, alignment checks and smoke results of one training run."""
    return RUN_DIR / model_key / f"train_{adapter}-e{EPOCHS}{RUN_TAG}"


def eval_dir(model_key: str, split: str) -> Path:
    """Logs of every condition of one model on one split."""
    return RUN_DIR / model_key / (split + RUN_TAG + (f"-ev{EVIDENCE_VARIANT}" if EVIDENCE_VARIANT else ""))


# --- Training ----------------------------------------------------------------

def training_pairs(adapter: str, split: str) -> list[dict]:
    """Prompt/completion pairs; RAFT rows carry their frozen (mixed) evidence above the input."""
    evidence = load_evidence(split) if adapter == "raft" else None
    pairs = []
    # 학습 행마다 같은 make_messages로 프롬프트를 만든다. RAFT는 동결 증거(혼합 모드)를 얹는다.
    rows = read_jsonl(DATA_DIR / f"sft_{split}.jsonl")
    # 소규모 학습 변형: train만 줄인다(dev는 그대로).
    if split == "train":
        rows = nested_subset(rows, TRAIN_ROWS)
    for row in rows:
        text = evidence[row["item_id"]]["evidence_text"] if evidence else None
        prompt, completion = make_training_messages(row, text)
        pairs.append({"item_id": row["item_id"], "prompt": prompt, "completion": completion})
    return pairs


def audit_lengths(tokenizer, model_key: str, adapter: str | None, split: str | None) -> dict:
    """Abort before training/generation if any sequence would be truncated; returns the maxima."""
    extras = DECODING[model_key]["template_extras"]
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    report: dict[str, int] = {}
    if adapter is not None:
        longest_answer = 0
        # 학습 시퀀스 전체와 정답 길이를 잰다. 정답이 생성 예산의 80%를 넘으면 예산을 잘못 잡은 것이다.
        for train_split in ("train", "dev"):
            for pair in training_pairs(adapter, train_split):
                count = chat_token_count(tokenizer, pair["prompt"] + pair["completion"], False)
                if count > TRAIN_MAX_LENGTH - 8:
                    raise ValueError(f"{train_split} {pair['item_id']}: {count} tokens > TRAIN_MAX_LENGTH")
                report["train_longest"] = max(report.get("train_longest", 0), count)
                answer = len(text_tokenizer(pair["completion"][0]["content"], add_special_tokens=False)["input_ids"])
                longest_answer = max(longest_answer, answer)
        report["answer_longest"] = longest_answer
        if longest_answer > 0.8 * MAX_NEW_TOKENS:
            raise ValueError(f"longest gold answer {longest_answer} tokens leaves <20% of MAX_NEW_TOKENS")
    if split is not None:
        evidence = load_evidence(split) if evidence_ready() else None
        # 평가 프롬프트(증거 포함 최장) + 생성 예산이 max_length 안에 들어가야 한다.
        for row in read_jsonl(DATA_DIR / f"inputs_{split}.jsonl"):
            for with_evidence in ((False, True) if evidence else (False,)):
                text = evidence[row["item_id"]]["evidence_text"] if with_evidence else None
                count = chat_token_count(tokenizer, make_messages(row["input"]["eojeols"], text), True)
                if count + MAX_NEW_TOKENS > EVAL_MAX_LENGTH:
                    raise ValueError(f"{split} {row['item_id']}: prompt {count} + {MAX_NEW_TOKENS} > EVAL_MAX_LENGTH")
                key = f"{split}_prompt_longest" + ("_rag" if with_evidence else "")
                report[key] = max(report.get(key, 0), count)
    print(f"[{utc_now()}] {model_key} length audit {report} (template_extras={extras})", flush=True)
    return report


def check_training_rows(model_key: str, adapter: str) -> dict:
    """CPU-only dry run: pretokenize train/dev with the model's processor and check every row."""
    from transformers import AutoProcessor, AutoTokenizer
    snapshot, _ = resolve_snapshot(MODELS[model_key])
    try:
        processor = AutoProcessor.from_pretrained(snapshot)
    except Exception:  # 글자 전용 모델은 processor가 없을 수 있다
        processor = AutoTokenizer.from_pretrained(snapshot)
    extras = DECODING[model_key]["template_extras"]
    result = {"lengths": audit_lengths(processor, model_key, adapter, None)}
    # 학습과 같은 함수로 토큰화하고 같은 검사를 돈다. GPU는 쓰지 않는다.
    for split in ("train", "dev"):
        pairs = training_pairs(adapter, split)
        rows = pretokenize(processor, pairs, extras)
        result[split] = check_alignment(processor, pairs, rows, extras,
                                        train_dir(model_key, adapter) / f"alignment_check_{split}.txt")
    return result


def train_adapter(model_key: str, adapter: str, smoke_steps: int = 0) -> Path:
    """Train one adapter (sft or raft) from the unmodified base model and save it once.

    smoke_steps > 0 trains only that many steps on the longest rows to measure peak VRAM
    and keeps nothing but smoke.json.
    """
    import torch
    from datasets import Dataset
    from importlib.metadata import version
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel

    if adapter not in ADAPTERS:
        raise ValueError(f"Unknown adapter kind: {adapter}")
    out_dir, work_dir = adapter_dir(model_key, adapter), train_dir(model_key, adapter)
    if out_dir.exists() and smoke_steps == 0:
        print(f"[{utc_now()}] adapter exists, skip training: {out_dir}", flush=True)
        return out_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    spec = MODELS[model_key]
    snapshot, revision = resolve_snapshot(spec)
    model, tokenizer = load_fast_model(snapshot, spec, TRAIN_MAX_LENGTH)
    extras = DECODING[model_key]["template_extras"]
    lengths = audit_lengths(tokenizer, model_key, adapter, None)
    pairs = {split: training_pairs(adapter, split) for split in ("train", "dev")}
    tokenized = {split: pretokenize(tokenizer, rows, extras) for split, rows in pairs.items()}
    alignment = {split: check_alignment(tokenizer, pairs[split], tokenized[split], extras,
                                        work_dir / f"alignment_check_{split}.txt") for split in tokenized}
    longest = max(len(row["input_ids"]) for rows in tokenized.values() for row in rows)
    if longest > TRAIN_MAX_LENGTH:
        raise ValueError(f"pretokenized sequence {longest} tokens exceeds TRAIN_MAX_LENGTH")
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True, finetune_attention_modules=True,
        finetune_mlp_modules=True, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0, bias="none",
        use_gradient_checkpointing="unsloth", random_state=TRAIN_SEED)
    args = SFTConfig(
        output_dir=str(work_dir / "checkpoints"), seed=TRAIN_SEED, data_seed=TRAIN_SEED, max_length=TRAIN_MAX_LENGTH,
        completion_only_loss=True, num_train_epochs=EPOCHS, max_steps=smoke_steps if smoke_steps > 0 else -1,
        eos_token=processing_eos_token(tokenizer), learning_rate=LEARNING_RATE,
        per_device_train_batch_size=MICROBATCH, per_device_eval_batch_size=1, gradient_accumulation_steps=GRAD_ACCUM,
        eval_strategy="epoch", save_strategy="steps", save_steps=500, save_total_limit=2, logging_steps=50,
        optim="adamw_8bit", gradient_checkpointing=True, dataset_num_proc=1,
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(), report_to="none")
    # datasets >= 4.1은 num_proc=1에도 Pool(1)을 띄우고, 그 워커가 unsloth 패치 객체를 pickle하지 못한다.
    original_map = Dataset.map

    def serial_map(self, *map_args, **map_kwargs):
        """Run every datasets.map in this process (unsloth patches cannot be pickled)."""
        map_kwargs["num_proc"] = None
        return original_map(self, *map_args, **map_kwargs)

    Dataset.map = serial_map
    # unsloth를 trl 뒤에 import하면 sft_trainer의 SFTConfig가 바뀌어 eos_token이 가림말로 바뀐다.
    # 원래 클래스를 되돌려 놓고, 트레이너 생성 뒤 eos가 그대로인지 확인한다.
    import trl.trainer.sft_trainer as sft_module
    sft_module.SFTConfig = SFTConfig
    expected_eos = processing_eos_token(tokenizer)
    trainer = SFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(tokenized["train"]),
                         eval_dataset=Dataset.from_list(tokenized["dev"]), processing_class=tokenizer)
    assert processing_eos_token(tokenizer) == expected_eos, "trainer changed the EOS token"
    sample = trainer.train_dataset[0]
    mask = sample.get("completion_mask", sample.get("labels"))
    assert mask is not None and any(v not in (-100, 0) for v in mask), "No assistant target tokens"
    torch.cuda.reset_peak_memory_stats(0)
    started_at, started = utc_now(), time.perf_counter()
    if smoke_steps > 0:
        # 가장 긴 행만 남겨 어느 스텝이든 최악의 메모리를 재게 한다.
        order = sorted(range(len(trainer.train_dataset)), key=lambda i: -len(trainer.train_dataset[i]["input_ids"]))
        trainer.train_dataset = trainer.train_dataset.select(order[:smoke_steps * MICROBATCH * GRAD_ACCUM])
        args.save_strategy, args.eval_strategy = "no", "no"
        trainer.train()
        smoke = {"model_key": model_key, "adapter": adapter, "steps": smoke_steps, "longest_tokens": longest,
                 "peak_vram_gib": round(torch.cuda.max_memory_allocated(0) / 2**30, 2),
                 "started_at": started_at, "created_at": utc_now()}
        (work_dir / "smoke.json").write_text(json.dumps(smoke) + "\n", encoding="utf-8")
        print("SMOKE", smoke, flush=True)
        return work_dir / "smoke.json"
    print(f"[{started_at}] {model_key} {adapter} train start: {len(pairs['train'])} rows, {EPOCHS} epochs, "
          f"longest {longest} tokens", flush=True)
    # 중간 체크포인트가 있으면 이어서 학습한다.
    checkpoints = sorted((work_dir / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    result = trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    eval_result = trainer.evaluate()
    elapsed = time.perf_counter() - started
    out_dir.mkdir(parents=True, exist_ok=False)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    meta = {"task": "task3-ner", "experiment": EXPERIMENT_NAME, "adapter": adapter, "model_key": model_key,
            "revision": revision, "prompt_sha256": PROMPT_SHA256, "prompt_version": PROMPT_VERSION,
            "dataset_sha256": sha256_file(DATA_DIR / "dataset_manifest.json"),
            "evidence_manifest_sha256": sha256_file(EVIDENCE_DIR / "manifest.json") if adapter == "raft" else None,
            "git_commit": git_commit(), "seed": TRAIN_SEED, "train_rows": len(pairs["train"]),
            "subset_seed": SUBSET_SEED if TRAIN_ROWS else None, "max_length": TRAIN_MAX_LENGTH, "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE, "microbatch": MICROBATCH, "gradient_accumulation": GRAD_ACCUM,
            "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "train_loss": result.training_loss,
            "eval_loss": eval_result.get("eval_loss"), "training_seconds": elapsed, "started_at": started_at,
            "ended_at": utc_now(), "lengths": lengths, "pretokenized_completion_mask": True,
            "alignment_check": alignment, "template_extras": extras,
            "peak_vram_bytes": int(torch.cuda.max_memory_allocated(0)),
            "unsloth_version": version("unsloth"), "trl_version": version("trl"),
            "transformers_version": version("transformers"), "torch_version": torch.__version__}
    write_once(out_dir / "task3_training_metadata.json", json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(f"[{utc_now()}] {model_key} {adapter} train done in {format_hms(elapsed)} -> {out_dir}", flush=True)
    del trainer, model, tokenizer
    free_gpu()
    return out_dir


# --- Inference ---------------------------------------------------------------

def freeze_config(model_key: str, split: str, conditions: list[str]) -> dict:
    """Freeze config.json for this model/split under a file lock (two GPUs may share one model/split)."""
    import fcntl
    lock_path = eval_dir(model_key, split) / ".config.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _freeze_config(model_key, split, conditions)


def _freeze_config(model_key: str, split: str, conditions: list[str]) -> dict:
    """Write config.json once; a resumed run must match it exactly; new adapters are added."""
    adapters = {}
    # 이 실행이 쓰는 adapter마다 가중치 해시를 남긴다(같은 이름의 다른 adapter로 이어 돌기 방지).
    for condition in conditions:
        source = CONDITIONS[condition][0]
        if source is not None:
            adapters[source] = sha256_file(adapter_dir(model_key, source) / "adapter_model.safetensors")
    config = {"experiment": EXPERIMENT_NAME, "model_key": model_key, "split": split,
              "model_revision": MODELS[model_key]["revision"], "prompt_sha256": PROMPT_SHA256,
              "decoding": {"do_sample": False, "format_retries": FORMAT_RETRIES, **DECODING[model_key]},
              "logprob_topk": LOGPROB_TOPK,
              "dataset_manifest_sha256": sha256_file(DATA_DIR / "dataset_manifest.json"),
              "evidence_manifest_sha256": sha256_file(EVIDENCE_DIR / "manifest.json") if evidence_ready() else None}
    path = eval_dir(model_key, split) / "config.json"
    if path.exists():
        frozen = json.loads(path.read_text(encoding="utf-8"))
        # No-RAG 조건이 증거 동결 전에 돌았으면 증거 해시가 null로 남아 있다. 그 한 번만 채운다.
        if frozen.get("evidence_manifest_sha256") is None and config["evidence_manifest_sha256"] is not None:
            frozen["evidence_manifest_sha256"] = config["evidence_manifest_sha256"]
            frozen.setdefault("evidence_added_at", utc_now())
        changed = sorted(k for k in config if frozen.get(k) != config[k])
        assert not changed, f"{path}: frozen config differs in {changed}; use a new EXPERIMENT_NAME"
        frozen_adapters = frozen.get("adapter_sha256", {})
        clash = sorted(k for k in adapters if k in frozen_adapters and frozen_adapters[k] != adapters[k])
        assert not clash, f"{path}: adapter weights changed for {clash}"
        frozen["adapter_sha256"] = {**frozen_adapters, **adapters}
        path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return frozen
    path.parent.mkdir(parents=True, exist_ok=True)
    config.update({"adapter_sha256": adapters, "git_commit": git_commit(), "created_at": utc_now()})
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return config


def run_condition(model, tokenizer, model_key: str, condition: str, split: str,
                  evidence: dict[str, dict] | None, limit: int | None = None) -> Path:
    """One fresh conversation and one attempt per item, no retry; resumable, UTC-timed.

    limit runs only the first N items of the frozen split order (smoke runs); a later call
    without limit resumes the same log to the full split.
    """
    rows = read_jsonl(DATA_DIR / f"inputs_{split}.jsonl")[:limit]
    out = eval_dir(model_key, split)
    attempts_path, events_path = out / f"{condition}_attempts.jsonl", out / f"{condition}_events.jsonl"
    sidecar = out / "logprobs" / f"{condition}.jsonl"
    decoding = DECODING[model_key]
    specials = model_special_tokens(tokenizer)
    provenance = logprob_fields()
    done = {e["item_id"] for e in read_jsonl(events_path)} if events_path.exists() else set()
    todo, ran, started = len(rows) - len(done), 0, time.perf_counter()
    print(f"[{utc_now()}] {model_key} {split} {condition} start: {len(done)}/{len(rows)} logged, {todo} to run",
          flush=True)
    # 문항 순회: 증거 붙이기 -> 생성 1회 -> 형식 확인(재시도 없음) -> 기록 -> 진행 줄.
    for position, row in enumerate(rows, start=1):
        item_id = row["item_id"]
        if item_id in done:
            continue
        eojeols = row["input"]["eojeols"]
        text = evidence[item_id]["evidence_text"] if evidence else None
        messages = make_messages(eojeols, text)
        item_started_at, item_started = utc_now(), time.perf_counter()
        raw = answer = error = None
        usage: dict = {}
        try:
            raw, usage, logprobs = generate_scored(
                model, tokenizer, messages, reasoning_strength=decoding.get("reasoning_strength"),
                max_new_tokens=decoding["max_new_tokens"], template_extras=decoding["template_extras"])
            # sidecar를 종료 이벤트보다 먼저 쓴다(append_logprobs 설명 참조).
            append_logprobs(sidecar, item_id, model_key, condition, 0, logprobs)
            answer = extract_final_channel(raw, specials)
            parse_mentions(answer, len(eojeols))
            status = "parsed"
        except (ValueError, OSError, TimeoutError, RuntimeError) as exc:
            # 형식 실패와 모델·GPU 오류 모두 기록만 하고 다시 묻지 않는다. 채점에서는 빈 예측이다.
            status, error = "failed", f"{type(exc).__name__}: {exc}"
        append_jsonl(attempts_path, {"item_id": item_id, "condition": condition, "attempt_index": 0,
                                     "request": messages, "raw_response": raw, "answer": answer, "usage": usage,
                                     "error": error, "started_at": item_started_at, "ended_at": utc_now()})
        event = {"item_id": item_id, "model_key": model_key, "condition": condition, "split": split,
                 "model_id": MODELS[model_key]["repo"], "revision": MODELS[model_key]["revision"],
                 "adapter": CONDITIONS[condition][0], "prompt_sha256": PROMPT_SHA256,
                 "prompt_version": PROMPT_VERSION, **provenance,
                 "evidence_sha256": evidence[item_id]["evidence_sha256"] if evidence else None,
                 "evidence_sections": evidence[item_id]["sections"] if evidence else None,
                 "status": status, "analysis": answer if status == "parsed" else None, "error": error,
                 "started_at": item_started_at, "item_seconds": round(time.perf_counter() - item_started, 3),
                 "created_at": utc_now()}
        append_jsonl(events_path, event)
        ran += 1
        elapsed = time.perf_counter() - started
        print(f"[{utc_now()}] task3 {model_key} {split} {condition} {position}/{len(rows)} "
              f"({position / len(rows) * 100:.1f}%) {item_id} {status} "
              f"{event['item_seconds']:.2f}s elapsed {format_hms(elapsed)} "
              f"eta {format_hms(elapsed / ran * (todo - ran))}", flush=True)
    print(f"[{utc_now()}] {model_key} {split} {condition} done: {ran} generated in "
          f"{format_hms(time.perf_counter() - started)} -> {events_path}", flush=True)
    return events_path


def free_gpu() -> None:
    """Return GPU memory after the caller has deleted its model references."""
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def run_conditions(model_key: str, conditions: list[str], split: str, limit: int | None = None) -> None:
    """Run the given conditions, loading each model source (base / sft / raft) once."""
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown or split not in SPLITS:
        raise ValueError(f"Unknown condition(s) {unknown} or split {split}")
    if any(CONDITIONS[c][1] for c in conditions) and not evidence_ready():
        raise FileNotFoundError("RAG conditions need frozen evidence: run scripts/build_task3_evidence.py")
    for condition in conditions:
        source = CONDITIONS[condition][0]
        if source is not None and not (adapter_dir(model_key, source) / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"{condition} needs the {source} adapter: train it first")
    freeze_config(model_key, split, conditions)
    evidence = load_evidence(split) if any(CONDITIONS[c][1] for c in conditions) else None
    spec = MODELS[model_key]
    snapshot, revision = resolve_snapshot(spec)
    assert revision == spec["revision"], f"resolved revision {revision} != pinned {spec['revision']}"
    # 모델 원천마다 한 번만 올리고 그 원천의 조건들을 순서대로 돈다.
    for source in (None, *ADAPTERS):
        group = [c for c in conditions if CONDITIONS[c][0] == source]
        if not group:
            continue
        path = snapshot if source is None else str(adapter_dir(model_key, source))
        model, tokenizer = load_fast_model(path, spec, EVAL_MAX_LENGTH)
        try:
            model.eval()
            audit_lengths(tokenizer, model_key, None, split)
            for condition in group:
                run_condition(model, tokenizer, model_key, condition, split,
                              evidence if CONDITIONS[condition][1] else None, limit)
        finally:
            del model, tokenizer
            free_gpu()


# --- Scoring (the only code that reads gold) ----------------------------------

def load_gold(split: str) -> dict[str, list[tuple[int, int, str]]]:
    """Frozen gold as {item_id: [(begin, end, label), ...]}."""
    rows = read_jsonl(DATA_DIR / f"gold_{split}.jsonl")
    gold = {row["item_id"]: [tuple(span) for span in row["entities"]] for row in rows}
    assert len(gold) == len(rows), "Duplicate gold IDs"
    return gold


def condition_events(model_key: str, split: str, condition: str) -> dict[str, dict] | None:
    """Terminal events of one condition by item_id, or None when it has not run."""
    path = eval_dir(model_key, split) / f"{condition}_events.jsonl"
    if not path.exists():
        return None
    events = read_jsonl(path)
    by_id = {e["item_id"]: e for e in events}
    assert len(by_id) == len(events), f"Duplicate terminal events: {path}"
    assert all(e["prompt_sha256"] == PROMPT_SHA256 for e in events), f"Mixed prompts: {path}"
    return by_id


def score(model_key: str, split: str) -> dict:
    """Score every logged condition on the items all of them share (one attempt each)."""
    rows = read_jsonl(DATA_DIR / f"inputs_{split}.jsonl")
    eojeols = {r["item_id"]: r["input"]["eojeols"] for r in rows}
    gold = load_gold(split)
    events = {c: e for c in CONDITIONS if (e := condition_events(model_key, split, c)) is not None}
    if not events:
        raise FileNotFoundError(f"No logged condition for {model_key} {split}")
    shared = [r["item_id"] for r in rows if all(r["item_id"] in e for e in events.values())]
    complete = len(shared) == len(rows)
    summary = {"experiment": EXPERIMENT_NAME, "model_key": model_key, "split": split, "items": len(shared),
               "complete": complete, "created_at": utc_now(), "scores": {}}
    # 조건마다 같은 문항 집합에서 채점한다. 형식 실패는 빈 예측(0점)이다.
    for condition, by_id in events.items():
        items = [evaluation.score_item(by_id[i].get("analysis") or "", gold[i], eojeols[i]) for i in shared]
        summary["scores"][condition] = {k: (round(v, 4) if isinstance(v, float) else v)
                                        for k, v in evaluation.aggregate(items).items()}
    path = eval_dir(model_key, split) / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 화면용: 조건별 핵심 지표 한 줄씩.
    print(f"=== task3 {model_key} {split}: {len(shared)} shared items{'' if complete else ' (partial)'} ===")
    for label, line in summary["scores"].items():
        print(f"  {label:20s} F1 {line['f1'] * 100:6.2f}  P {line['precision'] * 100:6.2f}  "
              f"R {line['recall'] * 100:6.2f}  span {line['span_f1'] * 100:6.2f}  coarse {line['coarse_f1'] * 100:6.2f}  "
              f"EM {line['exact_match'] * 100:6.2f}  fmt-fail {line['format_failure_rate'] * 100:5.2f}  "
              f"bad-label {line['invalid_label_rate'] * 100:5.2f}", flush=True)
    return summary


def export(model_key: str, split: str) -> dict:
    """Score, then write item/label CSVs per condition and upsert results/task3_results.csv."""
    from annotation_experiment import task3_reporting as reporting
    summary = score(model_key, split)
    gold = load_gold(split)
    eojeols = reporting.load_eojeols(DATA_DIR, split)
    out_dir = reporting.RESULTS_DIR / "task3" / EXPERIMENT_NAME / split
    shared = summary_ids(summary, model_key, split)
    rows = []
    # 조건마다 같은 공통 문항으로 CSV를 만든다(진행 중인 조건과도 공정하게 비교).
    for condition in CONDITIONS:
        events = condition_events(model_key, split, condition)
        if events is None:
            continue
        events = {i: e for i, e in events.items() if i in shared}
        reporting.write_csv(out_dir / f"items_{model_key}_{condition}.csv",
                            reporting.item_rows(events, gold, eojeols),
                            ("item_id", "sentence", "gold", "pred", "unaligned", "invalid_label", "n_gold",
                             "n_pred", "correct", "exact", "status", "error", "evidence_sections"))
        reporting.write_csv(out_dir / f"errors_label_{model_key}_{condition}.csv",
                            reporting.label_errors(events, gold, eojeols),
                            ("label", "coarse", "n_gold", "n_pred", "correct", "recall", "precision",
                             "top_confusion", "top_confusion_count"))
        rows.append({"experiment": EXPERIMENT_NAME, "model_key": model_key, "split": split,
                     "condition": condition, **summary["scores"][condition], "complete": summary["complete"],
                     "model_id": MODELS[model_key]["repo"], "revision": MODELS[model_key]["revision"],
                     "git_commit": git_commit(), "created_at": summary["created_at"]})
    path = reporting.upsert_results(rows)
    print(f"[{utc_now()}] exported {len(rows)} rows -> {path}; CSVs -> {out_dir}", flush=True)
    return summary


def summary_ids(summary: dict, model_key: str, split: str) -> set[str]:
    """Items shared by every logged condition (the set score() used)."""
    rows = read_jsonl(DATA_DIR / f"inputs_{split}.jsonl")
    events = [e for c in CONDITIONS if (e := condition_events(model_key, split, c)) is not None]
    ids = {r["item_id"] for r in rows if all(r["item_id"] in e for e in events)}
    assert len(ids) == summary["items"]
    return ids


__all__ = ["CONDITIONS", "ADAPTERS", "SPLITS", "EXPERIMENT_NAME", "RUN_DIR", "check_protocol",
           "check_training_rows", "train_adapter", "run_conditions", "score", "export", "validate_selection"]

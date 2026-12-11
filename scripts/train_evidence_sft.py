"""SFT and evidence-aware SFT (RAFT) for Tasks 1-2, then evaluation (dev or test).

With --baseline: SFT without evidence (sftfix-e<epochs>); its test evaluation also runs SFT + RAG with the
frozen test evidence. Without --baseline: RAFT. Training rows carry the frozen evidence of
runs/task{N}/evidence_sft/<version>/evidence_train.jsonl (own 80% / distractor 10% / none 10%) above the input array, exactly
where the RAG prompts put it. Prompt, LoRA settings and learning rate are the frozen
v2-minprompt ones; only max_length grows and epochs is set by --epochs (default 1, because
evidence makes sequences several times longer).

Stages:
    train   train from the unmodified base and save the adapter (refuses to overwrite)
    eval    dev items, one fresh conversation each, no retry, resumable:
              esft_rag   own evidence (evidence_dev.jsonl)
              esft       no evidence
    score   the evaluated conditions on the items all of them have (RAFT runs also score the SFT run)

    PYTHONPATH=src python scripts/train_evidence_sft.py --task 2 --gpu 0 --stage all
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
# Task 3 (named entities) is trained and evaluated by scripts/run_task3.py.
TASK_DIR = {"1": "task1", "2": "task2"}


def parse_args() -> argparse.Namespace:
    """Task, GPU, evidence version, epochs and stage."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=("1", "2"), required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--evidence", default="v3")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=6144)
    # 증거 없이 학습하는 SFT(Vanilla와 같은 프롬프트).
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--model", choices=("gemma4_12b", "qwen38_27b"), default="gemma4_12b")
    parser.add_argument("--stage", choices=("check", "examples", "train", "eval", "score", "all"), default="all")
    # 평가 split. test는 eval/score 단계에서만 쓴다(학습은 늘 train/dev).
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    # >0이면 그 스텝만 학습해 최대 VRAM을 재고 끝낸다(어댑터·체크포인트를 남기지 않음).
    parser.add_argument("--smoke-steps", type=int, default=0)
    # --- 변형(학습 시드, 학습 규모, 평가 증거). 주지 않으면 기본 실행과 같다. ---
    # 학습 시드(LoRA 초기화·자료 순서). 주지 않으면 엔진의 SEED(22)를 쓰고 run 이름도 그대로다.
    parser.add_argument("--seed", type=int, default=None)
    # 학습 문장 수. 0이면 전체(10,000). 고정 순열의 앞 N개라 규모끼리 포함 관계다.
    parser.add_argument("--train-rows", type=int, default=0)
    # 평가 증거 변형(예: rand = 다른 문항의 증거). 기준 SFT의 test 평가에서만 쓰고 sft_rag 한 조건만 돈다.
    parser.add_argument("--evidence-variant", default="")
    # 평가 폴더 꼬리표. 주면 test 평가를 test-<꼬리표>/ 에 새로 쓴다(다른 환경에서 다시 생성할 때).
    # 기본 test/ 결과는 건드리지 않는다. 증거 변형과 함께 쓰지 않는다.
    parser.add_argument("--eval-tag", default="")
    return parser.parse_args()


ARGS = parse_args()
MODEL_KEY = ARGS.model
# torch/unsloth import 전에 GPU와 모델 경로를 정한다. 가중치는 호스트 디렉터리에 있다.
os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.gpu
# unsloth는 dataset_num_proc=1도 Pool(1)로 돌려 unsloth 패치 객체를 pickle하다 실패한다.
# 0이 "진짜 단일 프로세스"를 뜻하는 unsloth의 공식 탈출구다.
os.environ.setdefault("UNSLOTH_DATASET_NUM_PROC", "0")
MODEL_HOME = Path(os.environ.get("HF_MODEL_HOME", "/llm/huggingface"))
os.environ["HF_HOME"] = str(MODEL_HOME)
os.environ["HF_HUB_CACHE"] = str(MODEL_HOME / "hub")
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment import task1_engine_v2 as engine  # noqa: E402
from annotation_experiment.variants import SUBSET_SEED, host_adapter_dir, nested_subset  # noqa: E402
from annotation_experiment.task1_morphology_v2 import (  # noqa: E402
    append_jsonl, parse_analysis, read_jsonl, score_words, sha256_file, write_once,
)

# 과업별로 다른 것: 프롬프트·학습 행·형식 확인·채점.
if ARGS.task == "1":
    from annotation_experiment.task1_data_v3 import DATA_DIR
    PROMPT_SHA256 = engine.PROMPT_SHA256
    make_messages, make_training_messages = engine.make_messages, engine.make_training_messages
    DECODING = engine.decoding_for(MODEL_KEY, "sft")

    def check_format(answer: str, n_words: int) -> None:
        parse_analysis(answer, expected_words=n_words)

    def item_score(answer: str | None, gold_row: dict, n_words: int) -> dict:
        gold = parse_analysis(json.dumps(gold_row["analyses"], ensure_ascii=False), expected_words=n_words)
        try:
            pred = parse_analysis(answer or "", expected_words=n_words)
        except ValueError:
            return {name: 0.0 for name in engine.SCORE_NAMES} | {"n_words": n_words, "format_ok": False}
        return score_words(gold, pred) | {"n_words": n_words, "format_ok": True}

    def aggregate(items: list[dict]) -> dict:
        words = sum(item["n_words"] for item in items)
        return {"n_items": len(items),
                "word_full_accuracy": sum(i["word_full_accuracy"] * i["n_words"] for i in items) / words,
                "word_seg_accuracy": sum(i["word_seg_accuracy"] * i["n_words"] for i in items) / words,
                "format_failure_rate": sum(not i["format_ok"] for i in items) / len(items)}
else:
    from annotation_experiment import task2_engine as task_engine
    from annotation_experiment import task2_evaluation as evaluation
    from annotation_experiment import task2_prompt as prompt
    from annotation_experiment.task2_data import DATA_DIR

    def check_format(answer: str, n_words: int) -> None:
        prompt.parse_parse(answer, expected_words=n_words)

    def item_score(answer, gold_row, n_words):
        return evaluation.score_item(answer or "", list(zip(gold_row["heads"], gold_row["labels"])))
    PROMPT_SHA256 = prompt.PROMPT_SHA256
    make_messages, make_training_messages = prompt.make_messages, prompt.make_training_messages
    DECODING = task_engine.DECODING[MODEL_KEY]
    aggregate = evaluation.aggregate

INPUT_HEADER = "# 입력 문장"


def esft_messages(eojeols: list[str], evidence_text: str | None) -> list[dict[str, str]]:
    """Evidence-SFT prompt: frozen system prompt; user = [evidence] + '# 입력 문장' + input array.

    The input header is always present (also without evidence) so the model always sees the
    same layout, and a long guideline block can never blur where the sentence starts. The
    frozen make_messages of the vanilla run is not changed; it only builds the base.
    """
    messages = make_messages(eojeols)
    body = f"{INPUT_HEADER}\n{messages[1]['content']}"
    messages[1]["content"] = f"{evidence_text}\n\n{body}" if evidence_text else body
    return messages


# 형식 실패 재시도 횟수. 보고하는 점수는 첫 시도(analysis_first)이고, 재시도 후 점수는 따로 낸다.
FORMAT_RETRIES = 1
FORMAT_ERROR_MESSAGE = ("이전 응답은 출력 형식 오류다. 입력 어절과 길이 및 순서가 같은 형태 분석 JSON 배열만 출력하라."
                        if ARGS.task == "1" else task_engine.FORMAT_ERROR_MESSAGE)
EVIDENCE_DIR = ROOT / "runs" / TASK_DIR[ARGS.task] / "evidence_sft" / ARGS.evidence
# 학습 시퀀스는 '추론 프롬프트 토큰 + 정답 토큰'이다(pretokenize 설명 참조). run 이름의 -fix는 이 방식을 뜻한다.
NAME = f"sftfix-e{ARGS.epochs}" if ARGS.baseline else f"esftfix-{ARGS.evidence}-e{ARGS.epochs}"
# 변형 run은 이름 뒤에 -n<문장 수>, -s<시드>를 붙여 adapter·로그가 기본 run과 섞이지 않게 한다.
TRAIN_SEED = engine.SEED if ARGS.seed is None else ARGS.seed
NAME += (f"-n{ARGS.train_rows}" if ARGS.train_rows else "") + (f"-s{ARGS.seed}" if ARGS.seed is not None else "")
ADAPTER_DIR = ROOT / "models" / "evidence_sft" / TASK_DIR[ARGS.task] / NAME / MODEL_KEY / "adapter"
RUN_DIR = ROOT / "runs" / TASK_DIR[ARGS.task] / "evidence_sft" / NAME / MODEL_KEY
# 증거 학습 run이 비교할 '고친 기준 SFT' run.
BASELINE_FIX_DIR = ROOT / "runs" / TASK_DIR[ARGS.task] / "evidence_sft" / f"sftfix-e{ARGS.epochs}" / MODEL_KEY
# 평가 결과 위치: dev는 RUN_DIR 바로 아래(기존 그대로), test는 하위 폴더 test/.
EVAL_DIR = RUN_DIR if ARGS.split == "dev" else RUN_DIR / "test"
if ARGS.eval_tag:
    if ARGS.split != "test" or ARGS.evidence_variant or ARGS.stage not in ("eval", "score"):
        raise SystemExit("--eval-tag needs --split test, no --evidence-variant, --stage eval|score")
    EVAL_DIR = RUN_DIR / f"test-{ARGS.eval_tag}"
if ARGS.evidence_variant:
    # 증거 변형 평가는 별도 폴더에 쓴다. 보고된 test/ 결과는 건드리지 않는다.
    if ARGS.split != "test" or not ARGS.baseline or ARGS.stage not in ("eval", "score"):
        raise SystemExit("--evidence-variant needs --baseline --split test --stage eval|score")
    EVAL_DIR = RUN_DIR / f"test-ev{ARGS.evidence_variant}"
BASELINE_FIX_EVAL_DIR = BASELINE_FIX_DIR if ARGS.split == "dev" else BASELINE_FIX_DIR / "test"
if ARGS.split == "test" and ARGS.stage not in ("eval", "score"):
    raise SystemExit("--split test is only for --stage eval or score")
EVAL_DECODING = {**DECODING, "max_length": ARGS.max_length + int(DECODING["max_new_tokens"])}


def build_messages(eojeols: list[str], evidence_text: str | None) -> list[dict[str, str]]:
    """Baseline (SFT): the vanilla prompt (evidence above the input, no header). RAFT: esft layout."""
    return make_messages(eojeols, evidence_text) if ARGS.baseline else esft_messages(eojeols, evidence_text)


def evidence(split: str) -> dict[str, dict]:
    """Frozen evidence records of one split, by item_id."""
    return {r["item_id"]: r for r in read_jsonl(EVIDENCE_DIR / f"evidence_{split}.jsonl")}


def eval_evidence(split: str) -> dict[str, dict]:
    """Evidence used at evaluation: the frozen file, or its variant (e.g. variants/rand) when asked."""
    base = EVIDENCE_DIR / "variants" / ARGS.evidence_variant if ARGS.evidence_variant else EVIDENCE_DIR
    return {r["item_id"]: r for r in read_jsonl(base / f"evidence_{split}.jsonl")}


def training_pairs(split: str) -> list[dict]:
    """Prompt/completion pairs with the frozen evidence placed above the input array."""
    ev = None if ARGS.baseline else evidence(split)
    pairs = []
    # 학습 행마다 기존 학습 프롬프트를 만들고, 증거 학습이면 RAG 프롬프트와 같은 자리에 증거를 얹는다.
    rows = read_jsonl(DATA_DIR / f"sft_{split}.jsonl")
    # 소규모 학습 변형: train만 줄인다(dev는 그대로 두어 손실 확인 조건을 같게 한다).
    if split == "train":
        rows = nested_subset(rows, ARGS.train_rows)
    for row in rows:
        _, completion = make_training_messages(row)
        text = ev[row["item_id"]]["evidence_text"] if ev else None
        pairs.append({"prompt": build_messages(row["eojeols"], text), "completion": completion})
    return pairs


def pretokenize(tokenizer, pairs: list[dict]) -> list[dict]:
    """Training rows = the exact inference prompt tokens + the answer tokens; loss on the answer only.

    Why not TRL's own tokenization: TRL/unsloth take
    completion_mask = [0] * len(prompt rendered with the generation prompt) + [1] * rest of the
    rendered prompt+completion. Gemma 4's generation prompt ends with an empty thought channel
    ('<|channel>thought\\n<channel|>', 4 tokens) that the rendered prompt+completion does not contain,
    so the first 4 answer tokens ('[[3, "', '["철수/', '[[3, [[') never got loss, an answer as short as
    '[]' got none at all, and training saw a prompt the model never sees at inference.

    Here the prompt is encoded exactly as engine.generate_scored encodes it (add_generation_prompt=True
    plus the model's template_extras), and the answer is the assistant text followed by the template's
    own end-of-turn suffix, read from the rendered conversation. check_alignment verifies every row.
    """
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)  # 멀티모달 processor 안의 글자 tokenizer
    rows = []
    # 행마다 추론과 같은 방식으로 프롬프트를 토큰화하고, 정답 + 턴 종료 문자열을 붙인다.
    for pair in pairs:
        prompt_ids = inference_prompt_ids(tokenizer, pair["prompt"])
        answer_text = pair["completion"][0]["content"] + turn_suffix(tokenizer, pair)
        answer_ids = text_tokenizer(answer_text, add_special_tokens=False)["input_ids"]
        rows.append({"input_ids": prompt_ids + answer_ids,
                     "completion_mask": [0] * len(prompt_ids) + [1] * len(answer_ids)})
    return rows


def inference_prompt_ids(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    """Prompt token ids exactly as engine.generate_scored builds them (minus tensors/device)."""
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            return_dict=True, **(DECODING.get("template_extras") or {}))
    ids = encoded["input_ids"]
    return ids[0] if ids and isinstance(ids[0], list) else ids


def turn_suffix(tokenizer, pair: dict) -> str:
    """Text the chat template writes right after the assistant content (e.g. '<turn|>\\n')."""
    rendered = tokenizer.apply_chat_template(pair["prompt"] + pair["completion"], tokenize=False)
    answer = pair["completion"][0]["content"]
    position = rendered.rfind(answer)
    if position < 0:
        raise ValueError("assistant content not found in the rendered conversation")
    return rendered[position + len(answer):]


def check_alignment(tokenizer, pairs: list[dict], rows: list[dict], log_path: Path) -> dict:
    """Refuse to train unless every row's tokens and mask are exactly what inference and the answer imply.

    Checks per row: (1) the unmasked prefix equals the inference prompt ids; (2) the masked part
    decodes back to answer + end-of-turn; (3) the end-of-turn contains the generation stop token;
    (4) at least one loss token, and mask length == ids length. Writes two decoded rows to log_path.
    """
    eos = engine.processing_eos_token(tokenizer)
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    suffixes = set()
    nfc_rows = []
    # 모든 행을 검사한다. 하나라도 어긋나면 학습하지 않는다.
    for index, (pair, row) in enumerate(zip(pairs, rows)):
        ids, mask = row["input_ids"], row["completion_mask"]
        n_prompt = mask.index(1) if 1 in mask else len(mask)
        problems = []
        if len(ids) != len(mask) or sum(mask) == 0 or not all(mask[n_prompt:]):
            problems.append("mask shape")
        if ids[:n_prompt] != inference_prompt_ids(tokenizer, pair["prompt"]):
            problems.append("prompt != inference prompt")
        suffix = turn_suffix(tokenizer, pair)
        suffixes.add(suffix)
        decoded = text_tokenizer.decode(ids[n_prompt:], skip_special_tokens=False)
        expected = pair["completion"][0]["content"] + suffix
        if decoded != expected:
            # Qwen 토크나이저는 한자 호환 문자(U+F900대)를 표준 한자로 NFC 정규화한다(Task 1 train 22행).
            # 정규화만 다르면 허용하고 세어 둔다. 그 밖의 불일치는 학습을 멈춘다.
            if unicodedata.normalize("NFC", decoded) == unicodedata.normalize("NFC", expected):
                nfc_rows.append(index)
            else:
                problems.append("answer tokens do not decode to answer + end-of-turn")
        if eos not in suffix:
            problems.append(f"end-of-turn {suffix!r} lacks stop token {eos!r}")
        # 추론(생각) 모드 금지: 추론 설정 문구가 없어야 하고, 생각 블록이 있으면 비어 있어야 한다.
        prompt_text = text_tokenizer.decode(ids[:n_prompt], skip_special_tokens=False)
        if "Reasoning effort" in prompt_text:
            problems.append("reasoning preamble in prompt")
        if "<think>" in prompt_text and not prompt_text.rstrip().endswith("<think>\n\n</think>"):
            problems.append("think block is not empty")
        if problems:
            raise ValueError(f"row {index}: {problems}")
    lines = [f"rows checked: {len(rows)}; end-of-turn suffixes: {sorted(suffixes)}; stop token: {eos!r}; "
             f"NFC-normalized-only rows: {len(nfc_rows)} {nfc_rows[:10]}"]
    # 사람이 볼 수 있게 두 행을 '프롬프트 끝 ‖ 학습 대상' 형태로 남긴다.
    for row in rows[:2]:
        n_prompt = row["completion_mask"].index(1)
        lines.append("PROMPT TAIL: " + repr(text_tokenizer.decode(row["input_ids"][max(0, n_prompt - 12):n_prompt],
                                                                skip_special_tokens=False)))
        lines.append("LOSS TOKENS: " + repr(text_tokenizer.decode(row["input_ids"][n_prompt:], skip_special_tokens=False)))
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return {"rows": len(rows), "suffixes": sorted(suffixes), "stop_token": eos, "nfc_normalized_rows": nfc_rows}


def train() -> None:
    """Train one evidence-aware adapter from the unmodified base model."""
    import torch
    from datasets import Dataset
    from importlib.metadata import version
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel

    if ADAPTER_DIR.exists():
        print("adapter exists, skip training:", ADAPTER_DIR, flush=True)
        return
    spec = engine.MODELS[MODEL_KEY]
    snapshot, revision = engine.resolve_snapshot(spec)
    model, tokenizer = engine.load_fast_model(snapshot, spec, ARGS.max_length)
    datasets = {split: training_pairs(split) for split in ("train", "dev")}
    # 학습 전 길이 감사: 잘리면 정답 토큰이 사라지므로 하나라도 넘으면 멈춘다.
    longest = 0
    for split, pairs in datasets.items():
        for pair in pairs:
            count = engine.chat_token_count(tokenizer, pair["prompt"] + pair["completion"], False)
            longest = max(longest, count)
            if count > ARGS.max_length - 8:
                raise ValueError(f"{split} sequence {count} tokens exceeds max_length {ARGS.max_length}")
    print(f"[{engine.utc_now()}] longest training sequence {longest} tokens", flush=True)
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True, finetune_attention_modules=True,
        finetune_mlp_modules=True, r=engine.LORA_R, lora_alpha=engine.LORA_ALPHA, lora_dropout=0,
        bias="none", use_gradient_checkpointing="unsloth", random_state=TRAIN_SEED)
    args = SFTConfig(
        output_dir=str(RUN_DIR / "checkpoints"), seed=TRAIN_SEED, data_seed=TRAIN_SEED,
        max_length=ARGS.max_length, completion_only_loss=True, num_train_epochs=ARGS.epochs,
        max_steps=ARGS.smoke_steps if ARGS.smoke_steps > 0 else -1,
        eos_token=engine.processing_eos_token(tokenizer), learning_rate=engine.LEARNING_RATE,
        per_device_train_batch_size=engine.MICROBATCH, per_device_eval_batch_size=1,
        gradient_accumulation_steps=engine.GRAD_ACCUM, eval_strategy="epoch", save_strategy="steps",
        save_steps=500, save_total_limit=2, logging_steps=50, optim="adamw_8bit", gradient_checkpointing=True,
        # 토큰화를 단일 프로세스로 한다. 병렬 map이 unsloth 패치 객체를 pickle하지 못해 실패했다.
        dataset_num_proc=1,
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(), report_to="none")
    # datasets >= 4.1은 num_proc=1에도 Pool(1)을 띄우고, 그 워커가 unsloth 패치 객체를 pickle하지 못한다.
    # 토큰화 map만 강제로 같은 프로세스(num_proc=None)에서 돌린다.
    original_map = Dataset.map

    def serial_map(self, *map_args, **map_kwargs):
        map_kwargs["num_proc"] = None
        return original_map(self, *map_args, **map_kwargs)

    Dataset.map = serial_map
    tokenized = {split: pretokenize(tokenizer, pairs) for split, pairs in datasets.items()}
    alignment = {split: check_alignment(tokenizer, datasets[split], tokenized[split],
                                        RUN_DIR / f"alignment_check_{split}.txt") for split in tokenized}
    longest = max(len(row["input_ids"]) for rows in tokenized.values() for row in rows)
    if longest > ARGS.max_length:
        raise ValueError(f"pretokenized sequence {longest} tokens exceeds max_length {ARGS.max_length}")
    # unsloth를 trl 뒤에 import하면 sft_trainer 모듈의 SFTConfig가 바뀌어 isinstance가 깨지고,
    # TRL이 args.to_dict()로 설정을 다시 만들며 *_token 값을 "<EOS_TOKEN>" 같은 가림말로 바꾼다.
    # Gemma(10-11~13)는 이 가림말이 <unk>로 바뀌어 저장 토크나이저의 eos만 <unk>였다(학습 데이터는
    # 사전 토큰화라 영향 없음, 생성은 generation_config로 멈춤). 원래 클래스를 되돌려 놓는다.
    import trl.trainer.sft_trainer as sft_module
    sft_module.SFTConfig = SFTConfig
    expected_eos = engine.processing_eos_token(tokenizer)
    trainer = SFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(tokenized["train"]),
                         eval_dataset=Dataset.from_list(tokenized["dev"]), processing_class=tokenizer)
    assert engine.processing_eos_token(tokenizer) == expected_eos, "trainer changed the EOS token"
    dropped = {}  # 사전 토큰화로 어긋남이 없다.
    sample = trainer.train_dataset[0]
    mask = sample.get("completion_mask", sample.get("labels"))
    assert mask is not None and any(v not in (-100, 0) for v in mask), "No assistant target tokens"
    torch.cuda.reset_peak_memory_stats(0)
    started_at, started = engine.utc_now(), time.perf_counter()
    print(f"[{started_at}] task{ARGS.task} {NAME} train start: {len(datasets['train'])} rows, "
          f"{ARGS.epochs} epoch(s)", flush=True)
    # 중간 체크포인트가 있으면 이어서 학습한다.
    checkpoints = sorted((RUN_DIR / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if ARGS.smoke_steps > 0:
        # 학습 순서는 섞이므로, 가장 긴 행들만 남겨 어느 스텝이든 최악의 메모리를 재게 한다.
        order = sorted(range(len(trainer.train_dataset)), key=lambda i: -len(trainer.train_dataset[i]["input_ids"]))
        keep = ARGS.smoke_steps * engine.MICROBATCH * engine.GRAD_ACCUM
        trainer.train_dataset = trainer.train_dataset.select(order[:keep])
        args.save_strategy, args.eval_strategy = "no", "no"
        trainer.train()
        peak = torch.cuda.max_memory_allocated(0)
        smoke = {"task": ARGS.task, "name": NAME, "model": MODEL_KEY, "steps": ARGS.smoke_steps,
                 "longest_tokens": longest, "peak_vram_gib": round(peak / 2**30, 2), "created_at": engine.utc_now()}
        (RUN_DIR / "smoke.json").write_text(json.dumps(smoke) + "\n", encoding="utf-8")
        print("SMOKE", smoke, flush=True)
        return
    result = trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    eval_result = trainer.evaluate()
    elapsed = time.perf_counter() - started
    ADAPTER_DIR.mkdir(parents=True, exist_ok=False)
    trainer.save_model(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    meta = {"task": ARGS.task, "name": NAME, "model_key": MODEL_KEY, "revision": revision,
            "prompt_sha256": PROMPT_SHA256, "evidence_version": ARGS.evidence,
            "evidence_train_sha256": sha256_file(EVIDENCE_DIR / "evidence_train.jsonl"),
            "evidence_dev_sha256": sha256_file(EVIDENCE_DIR / "evidence_dev.jsonl"),
            "dataset_sha256": sha256_file(DATA_DIR / "dataset_manifest.json"),
            "git_commit": engine.git_commit(), "seed": TRAIN_SEED, "train_rows": len(datasets["train"]), "subset_seed": SUBSET_SEED if ARGS.train_rows else None,
            "max_length": ARGS.max_length,
            "epochs": ARGS.epochs, "learning_rate": engine.LEARNING_RATE, "microbatch": engine.MICROBATCH,
            "gradient_accumulation": engine.GRAD_ACCUM, "lora_r": engine.LORA_R, "lora_alpha": engine.LORA_ALPHA,
            "train_loss": result.training_loss, "eval_loss": eval_result.get("eval_loss"),
            "training_seconds": elapsed, "started_at": started_at, "ended_at": engine.utc_now(),
            "longest_sequence_tokens": longest, "dropped_mask_mismatch_rows": dropped, "pretokenized_completion_mask": True, "alignment_check": alignment, "baseline": ARGS.baseline, "peak_vram_bytes": int(torch.cuda.max_memory_allocated(0)),
            "unsloth_version": version("unsloth"), "trl_version": version("trl"),
            "transformers_version": version("transformers"), "torch_version": torch.__version__}
    write_once(ADAPTER_DIR / "evidence_sft_training_metadata.json", json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(f"[{engine.utc_now()}] train done in {engine.format_hms(elapsed)} -> {ADAPTER_DIR}", flush=True)
    del trainer, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def run_condition(model, tokenizer, condition: str, rows: list[dict], ev: dict | None) -> None:
    """One fresh conversation per dev item, one retry on format failure only, resumable; UTC-timed logs."""
    specials = engine.model_special_tokens(tokenizer)
    attempts_path, events_path = EVAL_DIR / f"{condition}_attempts.jsonl", EVAL_DIR / f"{condition}_events.jsonl"
    done = {e["item_id"] for e in read_jsonl(events_path)} if events_path.exists() else set()
    todo, ran, started = len(rows) - len(done), 0, time.perf_counter()
    print(f"[{engine.utc_now()}] {condition} start: {len(done)} logged, {todo} to run", flush=True)
    # 문항 순회: 증거 붙이기 -> 생성 -> 형식 확인 -> 로그 -> 진행 줄.
    for position, row in enumerate(rows, start=1):
        item_id = row["item_id"]
        if item_id in done:
            continue
        eojeols = row["input"]["eojeols"]
        text = ev[item_id]["evidence_text"] if ev else None
        messages = build_messages(eojeols, text)
        started_at, item_started = engine.utc_now(), time.perf_counter()
        statuses, answers = [], []
        # 형식 실패에 한해 FORMAT_RETRIES번 다시 묻는다(형식 실패만 재시도).
        # 앞선 오답과 오류 안내를 대화에 덧붙이므로 greedy여도 입력이 달라진다.
        for attempt in range(1, FORMAT_RETRIES + 2):
            attempt_started = engine.utc_now()
            raw = answer = error = None
            usage = {}
            try:
                raw, usage = engine.generate_once(
                    model, tokenizer, messages, reasoning_strength=DECODING.get("reasoning_strength"),
                    max_new_tokens=int(DECODING["max_new_tokens"]), template_extras=DECODING["template_extras"])
                answer = engine.extract_final_channel(raw, specials)
                check_format(answer, len(eojeols))
                status = "parsed"
            except (ValueError, OSError, TimeoutError, RuntimeError) as exc:
                status, error = "failed", f"{type(exc).__name__}: {exc}"
            append_jsonl(attempts_path, {"item_id": item_id, "condition": condition, "attempt": attempt,
                                         "started_at": attempt_started, "ended_at": engine.utc_now(),
                                         "request": messages, "raw_response": raw, "answer": answer,
                                         "usage": usage, "error": error})
            statuses.append(status)
            answers.append(answer if status == "parsed" else None)
            if status == "parsed" or answer is None or error.startswith(("OSError", "TimeoutError", "RuntimeError")):
                break
            messages = messages + [{"role": "assistant", "content": answer},
                                   {"role": "user", "content": FORMAT_ERROR_MESSAGE}]
        status = statuses[-1]
        seconds = round(time.perf_counter() - item_started, 3)
        append_jsonl(events_path, {"item_id": item_id, "condition": condition, "status": status,
                                   "attempts": len(statuses), "status_first": statuses[0],
                                   "analysis_first": answers[0], "analysis": answers[-1],
                                   "evidence_sha256": ev[item_id]["evidence_sha256"] if ev else None,
                                   "started_at": started_at, "item_seconds": seconds, "created_at": engine.utc_now()})
        ran += 1
        elapsed = time.perf_counter() - started
        print(f"[{engine.utc_now()}] task{ARGS.task} {condition} {position}/{len(rows)} {item_id} {status} "
              f"{seconds:.2f}s elapsed {engine.format_hms(elapsed)} "
              f"eta {engine.format_hms(elapsed / ran * (todo - ran))}", flush=True)


def evaluate() -> None:
    """Dev evaluation. Baseline: sft (no evidence) and sft_rag. Evidence SFT: esft_rag and esft."""
    import torch

    rows = read_jsonl(DATA_DIR / f"inputs_{ARGS.split}.jsonl")
    ev = eval_evidence(ARGS.split)
    conditions = [("sft", None), ("sft_rag", ev)] if ARGS.baseline else [("esft_rag", ev), ("esft", None)]
    if ARGS.evidence_variant:
        # 증거만 바꾼 조건 하나. 증거 없는 sft는 기존 결과(test/)가 그대로 기준이다.
        conditions = [("sft_rag", ev)]
    # Docker에서 학습한 adapter는 기본 모델 경로가 컨테이너 경로(/llm/...)라 호스트에서 열리지 않는다.
    # 그럴 때만 설정 파일의 경로를 호스트 캐시로 바꾼 링크 폴더를 쓴다(원본·가중치는 그대로).
    load_dir = host_adapter_dir(ADAPTER_DIR, ROOT / "runs" / "additional" / "adapter_mirror", MODEL_HOME)
    print(f"[{engine.utc_now()}] adapter {ADAPTER_DIR} -> load {load_dir}", flush=True)
    model, tokenizer = engine.load_fast_model(str(load_dir), engine.MODELS[MODEL_KEY], EVAL_DECODING["max_length"])
    model.eval()
    # 한 adapter로 두 조건을 차례로 돈다.
    for condition, condition_ev in conditions:
        run_condition(model, tokenizer, condition, rows, condition_ev)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def score() -> None:
    """Score esft_rag / esft / sft on the items all of them have."""
    rows = read_jsonl(DATA_DIR / f"inputs_{ARGS.split}.jsonl")
    n_words = {r["item_id"]: len(r["input"]["eojeols"]) for r in rows}
    gold = {r["item_id"]: r for r in read_jsonl(DATA_DIR / f"gold_{ARGS.split}.jsonl")}
    # SFT와 RAFT를 같은 문항에서 견준다.
    if ARGS.baseline:
        sources = {"sft": EVAL_DIR / "sft_events.jsonl", "sft_rag": EVAL_DIR / "sft_rag_events.jsonl"}
    else:
        sources = {"sftfix": BASELINE_FIX_EVAL_DIR / "sft_events.jsonl", "sftfix_rag": BASELINE_FIX_EVAL_DIR / "sft_rag_events.jsonl",
                   "esft": EVAL_DIR / "esft_events.jsonl", "esft_rag": EVAL_DIR / "esft_rag_events.jsonl"}
    events = {c: {e["item_id"]: e for e in read_jsonl(p)} for c, p in sources.items() if p.exists()}
    shared = [r["item_id"] for r in rows if all(r["item_id"] in e for e in events.values())]
    summary = {"task": ARGS.task, "name": NAME, "items": len(shared), "created_at": engine.utc_now(), "scores": {}}
    # 같은 문항 집합에서 조건별로 채점한다. 형식 실패는 0점(빈 예측)이다.
    for condition, by_id in events.items():
        # 재시도 기록이 있으면 첫 시도 점수를 별도 줄로 낸다(보고하는 무재시도 기준).
        variants = [(condition, "analysis")]
        if any("analysis_first" in e for e in by_id.values()):
            variants = [(f"{condition}[first]", "analysis_first"), (f"{condition}[retry]", "analysis")]
        for label, key in variants:
            items = [item_score(by_id[i].get(key), gold[i], n_words[i]) for i in shared]
            summary["scores"][label] = {k: (round(v, 4) if isinstance(v, float) else v)
                                        for k, v in aggregate(items).items()}
            print(f"task{ARGS.task} {label:16s} n={len(shared)} {summary['scores'][label]}", flush=True)
    summary["split"] = ARGS.split
    (EVAL_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dump_examples() -> None:
    """Write the exact prompts this script will train/evaluate on (one per mode + one dev item)."""
    train_ev, dev_ev = evidence("train"), evidence("dev")
    sft = {r["item_id"]: r for r in read_jsonl(DATA_DIR / "sft_train.jsonl")}
    dev = {r["item_id"]: r for r in read_jsonl(DATA_DIR / "inputs_dev.jsonl")}
    picks = []
    # 모드마다 어절 8개 안팎의 짧은 문장 하나씩.
    for mode in (("none",) if ARGS.baseline else ("own", "distractor", "none")):
        pool = [r for r in train_ev.values() if r["mode"] == mode]
        record = min(pool, key=lambda r: abs(len(sft[r["item_id"]]["eojeols"]) - 8))
        _, completion = make_training_messages(sft[record["item_id"]])
        picks.append((f"train · {mode}", record, build_messages(sft[record["item_id"]]["eojeols"], record["evidence_text"]),
                      completion[0]["content"]))
    record = min(dev_ev.values(), key=lambda r: abs(len(dev[r["item_id"]]["input"]["eojeols"]) - 8))
    picks.append(("dev · own", record, build_messages(dev[record["item_id"]]["input"]["eojeols"], record["evidence_text"]),
                  "(평가: 모델이 생성)"))
    lines = [f"# Task {ARGS.task} 증거 학습 프롬프트 ({NAME})", "",
             "아래 코드 블록 안의 내용만 모델에 들어간다. 코드 블록 밖의 머리글은 설명용이다.", ""]
    for title, record, messages, answer in picks:
        lines += [f"## {title} · {record['item_id']} · 조항 {record['sections']}", "",
                  "### system", "```", messages[0]["content"], "```", "", "### user", "```", messages[1]["content"], "```",
                  "", "### assistant", "```", answer, "```", ""]
    path = RUN_DIR / "prompt_examples.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print("examples ->", path, flush=True)


def check_only() -> None:
    """CPU-only dry run: pretokenize train/dev and run check_alignment with the model's processor."""
    from transformers import AutoProcessor
    snapshot, _ = engine.resolve_snapshot(engine.MODELS[MODEL_KEY])
    try:
        processor = AutoProcessor.from_pretrained(snapshot)
    except Exception:  # 글자 전용 모델은 processor가 없을 수 있다
        from transformers import AutoTokenizer
        processor = AutoTokenizer.from_pretrained(snapshot)
    # 학습과 같은 함수로 토큰화하고 같은 검증을 돈다. GPU는 쓰지 않는다.
    for split in ("train", "dev"):
        pairs = training_pairs(split)
        rows = pretokenize(processor, pairs)
        check_alignment(processor, pairs, rows, RUN_DIR / f"alignment_check_{split}.txt")
        print(f"{split}: longest {max(len(r['input_ids']) for r in rows)} tokens", flush=True)


def main() -> None:
    """Run the requested stages."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    if ARGS.stage == "check":
        check_only()
        return
    if ARGS.stage in ("examples", "all"):
        dump_examples()
    if ARGS.stage in ("train", "all"):
        train()
    if ARGS.stage in ("eval", "all"):
        evaluate()
    if ARGS.stage in ("score", "all"):
        score()


if __name__ == "__main__":
    main()

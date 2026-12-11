"""Shared Task 1 engine with strictly separate Vanilla and SFT phases (v2).

v2 changes, against the archived old/task1_engine.py:
  - Evaluation output is CSV under results/, not JSONL under runs/. The append-only
    raw request/response log in runs/<experiment>/logs/ is unchanged and stays the
    audit record of truth; everything under results/ is a derived, regenerable view.
  - Every finished condition appends one row to the cumulative results table
    (results/task1_results.csv and .xlsx), one row per experiment/model/condition.
  - Error analysis ([A] 이형태 후보, [B] 분절 오류) is written next to the item CSV.
"""

from __future__ import annotations

import gc
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from annotation_experiment import task1_reporting_v2 as reporting
from annotation_experiment.task1_data_v3 import (
    DATA_DIR,
    LIMITS,
    SEED,
    validate_ready_dataset,
)
from annotation_experiment.task1_morphology_v2 import (
    append_jsonl,
    parse_analysis,
    read_jsonl,
    sha256_file,
    write_once,
)
# 증거 검색 설정과 렌더링(task1_retrieval_v3). RAG 조건의 증거는 실행 전에 동결한 파일에서 읽는다.
from annotation_experiment import task1_retrieval_v3 as retrieval
from annotation_experiment.task1_prompt import PROMPT, PROMPT_SHA256, PROMPT_VERSION

# --- Frozen protocol ---------------------------------------------------------
# These constants are the frozen experiment protocol. Change them only together
# with a new EXPERIMENT_NAME so incompatible artifacts cannot be resumed.
ROOT = Path(__file__).resolve().parents[2]
# Minimal prompt, two models, logprobs on every run. The data split is
# data/task1/morphology-written-v3-json-eojeols.
EXPERIMENT_NAME = "task1-morphology-written-v4-minprompt"
# 결과표의 domain 열. 이번 단계는 문어만 돌린다.
DOMAIN = "written"
RUN_DATE = "2026-09-28"
RUN_DIR = ROOT / "runs" / "task1" / RUN_DATE / EXPERIMENT_NAME
MODEL_KEYS = ("gemma4_12b", "qwen38_27b")
MODELS = {
    "gemma4_12b": {"repo": "unsloth/gemma-4-12b-it", "revision": "55cdba0740a9765956f49501f689a66b098feda3"},
    "qwen38_27b": {"repo": "unsloth/Qwen3.8-27B-unsloth-bnb-4bit", "revision": "8aa5f05d26b7205477066e1449e0af13f762a299"},
}
MAX_LENGTH = 2560   # v3 배열 형식의 실측 최장 train 시퀀스가 2140이라 2048로는 부족하다.
MAX_NEW_TOKENS = 768  # test gold 최장이 567토큰이라 512로는 끝까지 쓸 수 없다.
# Answer-channel header for models that separate reasoning and answer channels.
# Not used by the two models of the paper (prefill_channel stays None).
ANSWER_CHANNEL_HEADER = " to=user<|message|>"

# --- Per-model decoding ------------------------------------------------------
# Reasoning mode is off for both models. Measured on the first 5 frozen test items:
#   qwen38_27b   enable_thinking on (default) 0/5 parsed, all 4096 truncated
#                enable_thinking off          4/5 parsed, <=209 completion tokens
#   gemma4_12b   enable_thinking defaults off in its template.
DECODING = {
    "gemma4_12b": {"max_length": MAX_LENGTH, "max_new_tokens": MAX_NEW_TOKENS,
                   "template_extras": {}},
    "qwen38_27b": {"max_length": MAX_LENGTH, "max_new_tokens": MAX_NEW_TOKENS,
                   "template_extras": {"enable_thinking": False}},
}
assert set(DECODING) == set(MODEL_KEYS), "Every model needs an explicit decoding spec"

# --- Conditions --------------------------------------------------------------
# Four cells: Vanilla/SFT x No-RAG/RAG. The No-RAG conditions keep their original
# names so the logs, adapters, and result rows already produced stay valid.
CONDITIONS = ("vanilla", "sft", "vanilla_rag", "sft_rag")
RAG_CONDITIONS = frozenset({"vanilla_rag", "sft_rag"})
# 결과표는 조건 -> 모델 순으로 정렬한다. 그 순서는 reporting 쪽 상수가 정본이므로
# 여기서 어긋나면 바로 막는다(모델·조건을 한쪽에만 추가하는 실수를 잡는다).
assert CONDITIONS == reporting.CONDITION_ORDER, "CONDITIONS must match reporting.CONDITION_ORDER"
# The running models must be the leading entries of MODEL_ORDER, in the same order.
assert MODEL_KEYS == reporting.MODEL_ORDER[:len(MODEL_KEYS)], "MODEL_KEYS must lead reporting.MODEL_ORDER"
# A RAG prompt carries up to RETRIEVAL["max_evidence_chars"] of Korean guideline
# text, roughly 1200-1600 extra tokens, which does not fit the No-RAG budget.
# Only max_length grows: generation settings stay identical so the comparison is
# about the added evidence and nothing else.
#   gemma4/qwen38  No-RAG prompts may reach 2560-768=1792 tokens; plus evidence
#                  that is ~3400, plus the 768 generation budget ~4200, so 4096
#                  would abort in the audit. 5120 leaves real headroom.
# audit_token_lengths measures the real numbers per tokenizer and aborts if these
# estimates are wrong, so a bad guess costs a preflight, never a silent truncation.
RAG_MAX_LENGTH = {"gemma4_12b": 5120, "qwen38_27b": 5120}
DECODING_RAG = {key: {**spec, "max_length": RAG_MAX_LENGTH[key]}
                for key, spec in DECODING.items()}
assert all(DECODING_RAG[key]["max_length"] >= DECODING[key]["max_length"] for key in MODEL_KEYS)

EPOCHS = 3
LEARNING_RATE = 5e-5
MICROBATCH = 1
GRAD_ACCUM = 4
LORA_R = 16
LORA_ALPHA = 16
# Greedy decoding makes a retry reproduce the same output (measured: 0 rescued
# items in preliminary runs). One attempt per item is the measurement.
FORMAT_RETRIES = 0
# Top-k size of the per-token logprobs recorded on every generation. They are read from the raw logits before any logits processor, which under
# greedy decoding equals the distribution the argmax was taken from.
LOGPROB_TOPK = 20
LOGPROB_SOURCE = "raw_logits"
SCORE_NAMES = ("word_seg_accuracy", "word_full_accuracy", "seg_strict", "full_strict", "seg_degree", "full_degree")



def check_protocol() -> None:
    """Refuse to start unless the protocol constants are internally consistent."""
    assert all(MODELS[key]["revision"] for key in MODEL_KEYS), "Pin all Hub commit SHAs"
    assert len(set(MODEL_KEYS)) == 2
    assert LIMITS == {"train": 10_000, "dev": 1_250, "test": 1_250}
    # Adding the RAG conditions must not disturb the No-RAG ones: their logs are
    # already written under these exact settings and stay comparable only if the
    # No-RAG decoding is untouched.
    assert DECODING["gemma4_12b"] == {"max_length": 2560, "max_new_tokens": 768,
                                      "template_extras": {}}, "No-RAG decoding changed"
    assert MAX_LENGTH == 2560 and MAX_NEW_TOKENS == 768, "No-RAG budget changed"
    validate_ready_dataset()


def git_commit() -> str:
    """Return the current source commit for run provenance."""
    try:
        return subprocess.check_output(["git", "-c", f"safe.directory={ROOT}", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (not a git checkout)"


def serialize_eojeols(word_forms: list[str]) -> str:
    """Serialize corpus-provided eojeols as the model's JSON-array input."""
    if not word_forms or any(not isinstance(form, str) or not form for form in word_forms):
        raise ValueError("word_forms must contain nonempty strings")
    return json.dumps(word_forms, ensure_ascii=False)


def decoding_for(model_key: str, condition: str) -> dict[str, object]:
    """Return the decoding spec for one model under one condition.

    Only max_length differs between the No-RAG and RAG variants; see DECODING_RAG.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    return DECODING_RAG[model_key] if condition in RAG_CONDITIONS else DECODING[model_key]


def make_messages(word_forms: list[str], evidence: str | None = None) -> list[dict[str, str]]:
    """Make the two-message task prompt, optionally carrying retrieved evidence.

    The system message stays byte-identical in every condition, so PROMPT_SHA256
    keeps meaning the same thing across the four cells and the SFT adapter trained
    without evidence still sees the instructions it was trained on. Retrieved
    clauses go above the input array in the user message.
    """
    user = serialize_eojeols(word_forms)
    if evidence is not None:
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("evidence must be a nonempty string when given")
        user = f"{evidence}\n\n{user}"
    return [{"role": "system", "content": PROMPT},
            {"role": "user", "content": user}]


def serialize_analyses(analyses: list[str]) -> str:
    """Render native analysis arrays as the JSON string sent to the model."""
    serialized = json.dumps(analyses, ensure_ascii=False)
    parse_analysis(serialized, expected_words=len(analyses))
    return serialized


def make_training_messages(row: dict[str, object]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Render one prompt-independent SFT row into chat prompt and completion."""
    eojeols = row["eojeols"]
    analyses = row["analyses"]
    if not isinstance(eojeols, list) or not all(isinstance(value, str) for value in eojeols):
        raise ValueError(f"Invalid eojeols for {row['item_id']}")
    if not isinstance(analyses, list) or not all(isinstance(value, str) for value in analyses):
        raise ValueError(f"Invalid analyses for {row['item_id']}")
    if len(eojeols) != len(analyses):
        raise ValueError(f"Unaligned SFT row: {row['item_id']}")
    prompt = make_messages(eojeols)
    completion = [{"role": "assistant", "content": serialize_analyses(analyses)}]
    return prompt, completion

# --- 2. GPU preflight --------------------------------------------------------

def gpu_preflight() -> None:
    """Check the visible GPU and the frozen data before any model download."""
    import torch
    assert torch.cuda.is_available(), "CUDA GPU required"
    validate_ready_dataset()
    # Every split manifest must already exist; workers never create them.
    for name in ("train", "dev", "test"):
        assert (DATA_DIR / f"inputs_{name}.jsonl").is_file()
        assert (DATA_DIR / f"gold_{name}.jsonl").is_file()
    if torch.cuda.device_count() != 1:
        # More than one visible device means CUDA_VISIBLE_DEVICES was not applied
        # in time, so two parallel workers would fight over the same card.
        raise RuntimeError(f"Expected exactly 1 visible GPU, saw {torch.cuda.device_count()}; "
                           "set CUDA_VISIBLE_DEVICES before importing torch.")
    print({"gpu": torch.cuda.get_device_name(0),
           "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
           "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version()})


# --- 3. Model loading and inference -----------------------------------------

def resolve_snapshot(spec: dict[str, object]) -> tuple[str, str]:
    """Resolve one immutable snapshot, preferring the persistent local cache."""
    from huggingface_hub import HfApi, snapshot_download
    repo = str(spec["repo"])
    configured_revision = spec["revision"]
    if configured_revision:
        revision = str(configured_revision)
    else:
        try:
            snapshot = snapshot_download(repo_id=repo, local_files_only=True)
            revision = Path(snapshot).name
            assert len(revision) >= 40
            return snapshot, revision
        except (FileNotFoundError, OSError):
            revision = str(HfApi().model_info(repo).sha)
    assert revision and len(str(revision)) >= 40
    snapshot = snapshot_download(repo_id=repo, revision=revision)
    return snapshot, str(revision)


def chat_token_count(processing_class, messages: list[dict[str, str]],
                     add_generation_prompt: bool) -> int:
    """Count one chat sequence for tokenizers and multimodal processors alike."""
    encoded = processing_class.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=add_generation_prompt,
        return_dict=True,
    )
    token_ids = encoded["input_ids"]
    # Multimodal processors return a batch dimension even for one conversation.
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    return len(token_ids)


def processing_eos_token(processing_class) -> str:
    """Return the real EOS token from a tokenizer or its wrapping processor."""
    inner_tokenizer = getattr(processing_class, "tokenizer", processing_class)
    eos_token = getattr(inner_tokenizer, "eos_token", None)
    if not isinstance(eos_token, str) or not eos_token:
        raise ValueError("The processing class does not expose a usable EOS token")
    return eos_token


def audit_token_lengths(tokenizer, model_key: str | None = None, condition: str = "vanilla",
                        evidence_by_id: dict[str, dict[str, object]] | None = None) -> None:
    """Abort before inference if any prompt or target would be silently truncated.

    For a No-RAG condition this audits the SFT targets as well, because those runs
    may train. A RAG condition reuses the adapter trained without evidence and never
    trains, so it audits only the test prompts, but with the evidence included and
    against that condition's own max_length.
    """
    is_rag = condition in RAG_CONDITIONS
    budget = int(decoding_for(model_key, condition)["max_length"]) if model_key else MAX_LENGTH
    new_tokens = int(decoding_for(model_key, condition)["max_new_tokens"]) if model_key else MAX_NEW_TOKENS
    overlong = []
    if not is_rag:
        # Training targets must fit whole, with a small margin for template tokens.
        for split_name in ("train", "dev"):
            for row in read_jsonl(DATA_DIR / f"sft_{split_name}.jsonl"):
                prompt, completion = make_training_messages(row)
                messages = prompt + completion
                token_count = chat_token_count(tokenizer, messages, add_generation_prompt=False)
                if token_count > MAX_LENGTH - 8:
                    overlong.append((split_name, row["item_id"], token_count))
    # Test prompts must leave room for the full generation budget.
    for row in read_jsonl(DATA_DIR / "inputs_test.jsonl"):
        evidence = evidence_by_id[row["item_id"]]["evidence_text"] if is_rag else None
        token_count = chat_token_count(tokenizer, make_messages(row["input"]["eojeols"], evidence),
                                       add_generation_prompt=True)
        if token_count + new_tokens > budget:
            overlong.append((condition, row["item_id"], token_count + new_tokens))
    if overlong:
        raise ValueError(f"Token budget exceeded for {len(overlong)} items; examples: {overlong[:5]}. "
                         "Revise the predeclared length/sampling protocol and use a new RUN_DIR.")


def load_fast_model(snapshot: str, spec: dict[str, object], max_length: int = MAX_LENGTH):
    """Load 4-bit Unsloth model and its own chat template."""
    from unsloth import FastModel
    kwargs = {"model_name": snapshot, "max_seq_length": max_length,
              "load_in_4bit": True, "full_finetuning": False}
    # VRAM feasibility is measured without CPU embedding offload for every model.
    kwargs["offload_embedding"] = False
    return FastModel.from_pretrained(**kwargs)


# Some chat models separate private reasoning from the user-facing answer with
# channel markers: "<|start|>assistant to=self<|message|>...<|eom|>" holds the
# reasoning, "<|start|>assistant to=user<|message|>...<|eot|>" holds the answer.
# Decoding with skip_special_tokens=True would merge both into one blob, so the
# completion is decoded raw and the answer channel is cut out here.
CHANNEL_START = "<|start|>"
CHANNEL_MESSAGE = "<|message|>"
CHANNEL_ENDS = ("<|eot|>", "<|eom|>", "<|end_of_text|>")


def model_special_tokens(processing_class) -> tuple[str, ...]:
    """List one model's special token strings, processor or tokenizer alike."""
    encoder = getattr(processing_class, "tokenizer", processing_class)
    return tuple(getattr(encoder, "all_special_tokens", ()) or ())


def extract_final_channel(raw: str, specials: tuple[str, ...] = ()) -> str:
    """Return the user-facing channel; plain-text models pass through unchanged.

    Completions are decoded with skip_special_tokens=False so the channel markers
    survive, which also leaves each model's own end token in the text (Qwen's
    <|im_end|>, Gemma's <end_of_turn>). Pass model_special_tokens(tokenizer) so
    those are cut too; otherwise a correct answer fails on its very last token.
    """
    ends = CHANNEL_ENDS + tuple(specials)
    # Models without channel markers in the completion emit the answer directly:
    # gemma4/qwen38 always.
    if CHANNEL_MESSAGE not in raw:
        for end in ends:
            raw = raw.split(end)[0]
        return raw.strip()
    # The generation prompt already emitted the opening "<|start|>assistant",
    # so the completion's first segment carries no leading start marker.
    chosen = None
    for segment in raw.split(CHANNEL_START):
        if CHANNEL_MESSAGE not in segment:
            continue
        header, _, body = segment.partition(CHANNEL_MESSAGE)
        if "to=self" in header:
            continue  # private reasoning, never the answer
        chosen = body
    # A truncated completion can stop inside the reasoning channel; return an
    # empty string so the parser records it as an ordinary format failure.
    if chosen is None:
        return ""
    for end in ends:
        chosen = chosen.split(end)[0]
    return chosen.strip()


def token_logprobs(step_logits, completion_ids, topk: int) -> dict[str, list]:
    """Turn per-step raw logits into the chosen-token and top-k logprob record.

    step_logits holds one (1, vocab) tensor per generated token, as returned by
    generate(output_logits=True); completion_ids are the generated token IDs. The
    record keeps token IDs, not decoded strings: a Korean character may span two
    byte-level tokens, so label alignment later decodes incrementally from IDs.
    """
    import torch
    completion = [int(token_id) for token_id in completion_ids]
    if len(step_logits) != len(completion):
        raise ValueError(f"{len(step_logits)} logit steps for {len(completion)} tokens")
    record: dict[str, list] = {"token_ids": completion, "token_logprobs": [],
                               "top_ids": [], "top_logprobs": []}
    # One generated position at a time, so only one vocab-sized row is in float32.
    for token_id, logits in zip(completion, step_logits):
        logprobs = torch.log_softmax(logits[0].float(), dim=-1)
        top = torch.topk(logprobs, k=min(topk, logprobs.numel()))
        record["token_logprobs"].append(round(float(logprobs[token_id]), 5))
        record["top_ids"].append([int(value) for value in top.indices.tolist()])
        record["top_logprobs"].append([round(float(value), 5) for value in top.values.tolist()])
    return record


def generate_once(model, tokenizer, messages: list[dict[str, str]],
                  reasoning_strength: str | None = None,
                  max_new_tokens: int = MAX_NEW_TOKENS,
                  prefill_channel: str | None = None,
                  template_extras: dict[str, object] | None = None) -> tuple[str, dict[str, float | int]]:
    """Generate one raw response without logprobs (probes and previews)."""
    raw, usage, _ = generate_scored(model, tokenizer, messages, reasoning_strength,
                                    max_new_tokens, prefill_channel, template_extras,
                                    logprob_topk=0)
    return raw, usage


def generate_scored(model, tokenizer, messages: list[dict[str, str]],
                    reasoning_strength: str | None = None,
                    max_new_tokens: int = MAX_NEW_TOKENS,
                    prefill_channel: str | None = None,
                    template_extras: dict[str, object] | None = None,
                    logprob_topk: int = LOGPROB_TOPK,
                    ) -> tuple[str, dict[str, float | int], dict[str, list] | None]:
    """Generate one raw response from a fresh two-message conversation.

    With logprob_topk > 0 the third value is the token_logprobs record of the
    whole completion (answer and any reasoning channel alike); otherwise None.
    Decoding itself is identical either way: output_logits only keeps a copy.
    """
    import torch
    template_kwargs = {"tokenize": True, "add_generation_prompt": True,
                       "return_tensors": "pt", "return_dict": True}
    # Only templates that define reasoning_strength read the key.
    if reasoning_strength is not None:
        template_kwargs["reasoning_strength"] = reasoning_strength
    # Per-model template switches, e.g. Qwen3.8's enable_thinking, which defaults
    # to on and otherwise leaves an open <think> block in the generation prompt.
    if template_extras:
        template_kwargs.update(template_extras)
    # Device 0 is this process's only visible GPU (see gpu_preflight).
    inputs = tokenizer.apply_chat_template(messages, **template_kwargs).to("cuda:0")
    # The template ends the prompt at "<|start|>assistant", leaving the model free
    # to open its private "to=self" reasoning channel. Appending the answer-channel
    # header instead means the answer channel is already open, so no reasoning
    # channel can be emitted at all.
    if prefill_channel:
        # A multimodal processor's __call__ takes text as a keyword; its .tokenizer
        # encodes plain text directly.
        encoder = getattr(tokenizer, "tokenizer", tokenizer)
        suffix = encoder(prefill_channel, add_special_tokens=False,
                         return_tensors="pt")["input_ids"].to("cuda:0")
        inputs["input_ids"] = torch.cat([inputs["input_ids"], suffix], dim=1)
        if "attention_mask" in inputs:
            inputs["attention_mask"] = torch.cat(
                [inputs["attention_mask"], torch.ones_like(suffix)], dim=1)
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()
    scored = logprob_topk > 0
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id, use_cache=True,
                                return_dict_in_generate=True, output_logits=scored)
    elapsed = time.perf_counter() - started
    input_tokens = inputs["input_ids"].shape[1]
    completion = output.sequences[0, input_tokens:]
    # Logprobs are computed outside the timed span so latency stays comparable
    # with runs that did not record them.
    logprobs = token_logprobs(output.logits, completion.tolist(), logprob_topk) if scored else None
    # skip_special_tokens=False keeps the channel markers extract_final_channel needs.
    return tokenizer.decode(completion, skip_special_tokens=False).strip(), {
        "prompt_tokens": int(input_tokens), "completion_tokens": int(completion.numel()),
        "latency_seconds": elapsed, "peak_vram_bytes": int(torch.cuda.max_memory_allocated(0))}, logprobs


def utc_now() -> str:
    """One timestamp format for every log field the run writes."""
    return datetime.now(timezone.utc).isoformat()


def logprob_path(run_dir: Path, model_key: str, condition: str) -> Path:
    """Sidecar JSONL holding the per-token logprobs of one model/condition log."""
    return run_dir / "logprobs" / f"{model_key}_{condition}.jsonl"


def logprob_fields() -> dict[str, object]:
    """Logprob provenance that every terminal event carries."""
    from importlib.metadata import PackageNotFoundError, version
    versions = {}
    # Record the serving stack; a missing package is recorded, not fatal.
    for package in ("transformers", "unsloth", "torch"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {"logprob_topk": LOGPROB_TOPK, "logprob_source": LOGPROB_SOURCE,
            "serving": {"engine": "transformers.generate via unsloth", **versions}}


def append_logprobs(path: Path, item_id: str, model_key: str, condition: str,
                    attempt_index: int, record: dict[str, list] | None) -> None:
    """Append one attempt's logprobs to the sidecar, written before its terminal event.

    Writing the sidecar first means a crash can leave a sidecar record without a
    terminal event, never the reverse; the resumed run appends a fresh record for
    that item, so readers keep the last record per (item_id, attempt_index).
    """
    if record is None:
        return
    append_jsonl(path, {"item_id": item_id, "model_key": model_key, "condition": condition,
                        "attempt_index": attempt_index, "logprob_topk": LOGPROB_TOPK,
                        "logprob_source": LOGPROB_SOURCE, **record, "created_at": utc_now()})


def format_hms(seconds: float) -> str:
    """Render a duration as H:MM:SS for progress lines."""
    total = int(seconds)
    return f"{total // 3600}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def retrieval_fields(evidence: dict[str, object] | None) -> dict[str, object]:
    """Render the retrieval provenance that every terminal event carries.

    A No-RAG event records explicit nulls rather than omitting the keys, so the
    absence of retrieval is an asserted fact in the log instead of a missing field.
    """
    if evidence is None:
        return {"retrieval_config_id": None, "retrieval_sha256": None,
                "corpus_version": None, "evidence_sha256": None, "evidence_sources": None}
    return {"retrieval_config_id": evidence["retrieval_config_id"],
            "retrieval_sha256": evidence["retrieval_sha256"],
            "corpus_version": retrieval.corpus_version(),
            "evidence_sha256": evidence["evidence_sha256"],
            "evidence_sources": [hit["section_no"] for hit in evidence["hits"]]}


def run_condition(model, tokenizer, model_key: str, condition: str, revision: str,
                  adapter_dir: Path | None,
                  evidence_by_id: dict[str, dict[str, object]] | None = None) -> Path:
    """Append one terminal event per item; never load the gold manifest."""
    test_rows = read_jsonl(DATA_DIR / "inputs_test.jsonl")
    decoding = decoding_for(model_key, condition)
    # Retrieval applies to every item of a RAG condition and to no item
    # of a No-RAG condition. Both halves are checked before any generation starts.
    item_ids = {row["item_id"] for row in test_rows}
    if condition in RAG_CONDITIONS:
        if evidence_by_id is None:
            raise ValueError(f"{condition} needs frozen evidence; none was passed")
        missing = item_ids - set(evidence_by_id)
        if missing:
            raise ValueError(f"{len(missing)} test items lack evidence (e.g. {sorted(missing)[:3]})")
    elif evidence_by_id is not None:
        raise ValueError(f"{condition} is a No-RAG condition and must not receive evidence")
    run_path = RUN_DIR / "logs" / f"{model_key}_{condition}.jsonl"
    sidecar_path = logprob_path(RUN_DIR, model_key, condition)
    scoring = logprob_fields()
    previous = {row["item_id"]: row for row in read_jsonl(run_path)} if run_path.exists() else {}
    if len(previous) != (len(read_jsonl(run_path)) if run_path.exists() else 0):
        raise ValueError(f"Duplicate terminal events: {run_path}")
    # Appending under different decoding would mix two conditions in one file, and
    # a stale interpreter holding old settings would do exactly that silently.
    expected_decoding = {"do_sample": False, "format_retries": FORMAT_RETRIES, **decoding}
    stale = [row["item_id"] for row in previous.values()
             if row.get("decoding") != expected_decoding]
    if stale:
        raise ValueError(
            f"{len(stale)}/{len(previous)} existing events were written under different "
            f"decoding (e.g. {stale[:3]}). Delete the log or use a new EXPERIMENT_NAME: "
            f"{run_path}\n  current: {expected_decoding}")
    # Progress is counted over the whole frozen manifest, including items a resumed
    # run skips, so the printed position always means the same thing.
    total = len(test_rows)
    # ETA is measured over the items this process actually generates, so a resumed
    # run does not count skipped items as if they had taken time.
    to_run = total - len(previous)
    ran = 0
    condition_started = time.perf_counter()
    print(f"[{utc_now()}] {model_key} {condition} start: {len(previous)}/{total} already "
          f"logged, {to_run} to run, decoding={decoding}", flush=True)
    # One independent run per test item, in frozen manifest order.
    for position, row in enumerate(test_rows, start=1):
        item_id = row["item_id"]
        # A resumed run keeps the earlier terminal event, but only under identical provenance.
        evidence = evidence_by_id[item_id] if evidence_by_id else None
        provenance = retrieval_fields(evidence)
        if item_id in previous:
            old = previous[item_id]
            assert old["revision"] == revision and old["prompt_sha256"] == PROMPT_SHA256
            assert old["condition"] == condition and old["adapter_dir"] == (str(adapter_dir) if adapter_dir else None)
            assert old.get("logprob_topk") == LOGPROB_TOPK, f"{item_id} was logged without the same logprob top-k"
            # A resumed RAG run must continue on the same evidence, not on a rebuild.
            assert all(old.get(name) == value for name, value in provenance.items()), (
                f"{item_id} was logged under different retrieval provenance: "
                f"{ {name: old.get(name) for name in provenance} } != {provenance}")
            continue
        attempts = []
        parsed = None
        answer = None
        item_started_at = utc_now()
        item_started = time.perf_counter()
        messages = make_messages(row["input"]["eojeols"],
                                 evidence["evidence_text"] if evidence else None)
        # Retry only an output format or transport failure, never a wrong prediction.
        for attempt_index in range(FORMAT_RETRIES + 1):
            attempt_started_at = utc_now()
            try:
                raw, usage, logprobs = generate_scored(
                    model, tokenizer, messages,
                    reasoning_strength=decoding.get("reasoning_strength"),
                    max_new_tokens=decoding["max_new_tokens"],
                    template_extras=decoding["template_extras"])
                append_logprobs(sidecar_path, item_id, model_key, condition, attempt_index, logprobs)
                # The full raw completion is logged; only the answer channel is parsed.
                answer = extract_final_channel(raw, model_special_tokens(tokenizer))
                try:
                    parsed = parse_analysis(answer, expected_words=len(row["input"]["eojeols"]))
                    error = None
                except ValueError as exc:
                    error = f"{type(exc).__name__}: {exc}"
                attempts.append({"attempt_index": attempt_index, "request": messages,
                                 "raw_response": raw, "answer": answer, "usage": usage,
                                 "error": error, "started_at": attempt_started_at,
                                 "ended_at": utc_now()})
                if parsed is not None:
                    break
                messages = messages + [
                    {"role": "assistant", "content": answer},
                    {"role": "user", "content": "이전 응답은 출력 형식 오류다. 입력과 길이 및 순서가 같은 JSON 문자열 배열만 출력하라."},
                ]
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
                 **provenance, **scoring,
                 "decoding": {"do_sample": False, "format_retries": FORMAT_RETRIES,
                              **decoding},
                 "status": "parsed" if parsed is not None else "failed", "attempts": attempts,
                 "analysis": answer if parsed is not None else None,
                 "started_at": item_started_at,
                 "item_seconds": round(time.perf_counter() - item_started, 3),
                 "created_at": utc_now()}
        append_jsonl(run_path, event)
        # One progress line per item: where the run is, how fast, and when it ends.
        ran += 1
        elapsed = time.perf_counter() - condition_started
        eta = format_hms(elapsed / ran * (to_run - ran))
        print(f"[{utc_now()}] {model_key} {condition} {position}/{total} "
              f"({position / total * 100:.1f}%) {item_id} {event['status']} "
              f"attempts {len(attempts)} {event['item_seconds']:.1f}s "
              f"elapsed {format_hms(elapsed)} eta {eta}", flush=True)
    print(f"[{utc_now()}] {model_key} {condition} done: {ran} items generated in "
          f"{format_hms(time.perf_counter() - condition_started)}, {total} total -> {run_path}",
          flush=True)
    return run_path


# --- 4. QLoRA SFT ------------------------------------------------------------

def train_one(model, tokenizer, model_key: str, revision: str, dataset_hash: str) -> Path:
    """Train one morphology adapter from this model's unmodified base."""
    import torch
    from importlib.metadata import version
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel
    adapter_dir = adapter_path(model_key)
    meta_path = adapter_dir / "task1_training_metadata.json"
    # Reuse an existing adapter only when it came from the same base and the same data.
    if adapter_dir.exists():
        assert meta_path.is_file(), f"Existing adapter lacks metadata: {adapter_dir}"
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        assert previous["revision"] == revision and previous["dataset_sha256"] == dataset_hash
        assert previous["prompt_sha256"] == PROMPT_SHA256
        return adapter_dir
    train_rows = read_jsonl(DATA_DIR / "sft_train.jsonl")
    dev_rows = read_jsonl(DATA_DIR / "sft_dev.jsonl")
    train_conversations = [make_training_messages(row) for row in train_rows]
    dev_conversations = [make_training_messages(row) for row in dev_rows]
    train_set = Dataset.from_list([
        {"prompt": prompt, "completion": completion}
        for prompt, completion in train_conversations
    ])
    dev_set = Dataset.from_list([
        {"prompt": prompt, "completion": completion}
        for prompt, completion in dev_conversations
    ])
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
    trainer = SFTTrainer(model=model, args=args, train_dataset=train_set, eval_dataset=dev_set,
                         processing_class=tokenizer)
    # Fail before learning if truncation masks away every target token.
    sample = trainer.train_dataset[0]
    mask = sample.get("completion_mask", sample.get("labels"))
    assert mask is not None and any(value != -100 and value != 0 for value in mask), "No assistant target tokens"
    torch.cuda.reset_peak_memory_stats(0)
    started_at = utc_now()
    started = time.perf_counter()
    print(f"[{started_at}] {model_key} sft train start: {len(train_set)} train rows, "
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
    print(f"[{utc_now()}] {model_key} sft train done in {format_hms(elapsed)} -> {adapter_dir}",
          flush=True)
    print(meta, flush=True)
    return adapter_dir


def run_vanilla(model_key: str) -> None:
    """Run only the Vanilla condition for one model."""
    import torch
    spec = MODELS[model_key]
    snapshot, revision = resolve_snapshot(spec)
    # Inference needs room for this model's prompt plus its whole completion.
    model, tokenizer = load_fast_model(snapshot, spec, DECODING[model_key]["max_length"])
    try:
        audit_token_lengths(tokenizer, model_key, "vanilla")
        model.eval()
        run_condition(model, tokenizer, model_key, "vanilla", revision, None)
    finally:
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def run_sft(model_key: str) -> None:
    """Train and run only the SFT condition for one model."""
    import torch
    spec = MODELS[model_key]
    snapshot, revision = resolve_snapshot(spec)
    dataset_hash = sha256_file(DATA_DIR / "dataset_manifest.json")
    model, tokenizer = load_fast_model(snapshot, spec)
    try:
        audit_token_lengths(tokenizer, model_key, "sft")
        adapter_dir = train_one(model, tokenizer, model_key, revision, dataset_hash)
    finally:
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    # Reload saved adapter to verify the exact deployable artifact.
    sft_model, sft_tokenizer = load_fast_model(str(adapter_dir), spec,
                                               DECODING[model_key]["max_length"])
    try:
        sft_model.eval()
        run_condition(sft_model, sft_tokenizer, model_key, "sft", revision, adapter_dir)
    finally:
        del sft_model, sft_tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def adapter_path(model_key: str) -> Path:
    """Path of this model's Task 1 adapter, shared by the sft and sft_rag runs."""
    return ROOT / "models" / "task1_morphology" / EXPERIMENT_NAME / model_key / "adapter"


def load_frozen_evidence() -> dict[str, dict[str, object]]:
    """Load the evidence file, checked against the frozen test manifest."""
    item_ids = {row["item_id"] for row in read_jsonl(DATA_DIR / "inputs_test.jsonl")}
    return retrieval.load_evidence(item_ids)


def run_vanilla_rag(model_key: str) -> None:
    """Run only the Vanilla + RAG condition for one model, on frozen evidence."""
    import torch
    spec = MODELS[model_key]
    snapshot, revision = resolve_snapshot(spec)
    evidence_by_id = load_frozen_evidence()
    model, tokenizer = load_fast_model(snapshot, spec, DECODING_RAG[model_key]["max_length"])
    try:
        audit_token_lengths(tokenizer, model_key, "vanilla_rag", evidence_by_id)
        model.eval()
        run_condition(model, tokenizer, model_key, "vanilla_rag", revision, None, evidence_by_id)
    finally:
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def run_sft_rag(model_key: str) -> None:
    """Run the SFT + RAG condition on the adapter the No-RAG SFT run already trained.

    Nothing is trained here. The RAG condition differs from the SFT condition only in
    the retrieved evidence added to the prompt, so reusing the very same adapter is
    what makes that the single manipulated variable; the assertions below prove in
    the log that it is the same artifact.
    """
    import torch
    spec = MODELS[model_key]
    snapshot, revision = resolve_snapshot(spec)
    adapter_dir = adapter_path(model_key)
    meta_path = adapter_dir / "task1_training_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"No trained adapter for {model_key}: {adapter_dir}. "
            "Run the No-RAG SFT condition (scripts/run_task1_sft_v2.py) first; "
            "sft_rag never trains.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    dataset_hash = sha256_file(DATA_DIR / "dataset_manifest.json")
    assert meta["revision"] == revision, f"Adapter base revision differs: {meta['revision']}"
    assert meta["dataset_sha256"] == dataset_hash, "Adapter was trained on different data"
    assert meta["prompt_sha256"] == PROMPT_SHA256, "Adapter was trained on a different prompt"
    evidence_by_id = load_frozen_evidence()
    model, tokenizer = load_fast_model(str(adapter_dir), spec,
                                       DECODING_RAG[model_key]["max_length"])
    try:
        audit_token_lengths(tokenizer, model_key, "sft_rag", evidence_by_id)
        model.eval()
        run_condition(model, tokenizer, model_key, "sft_rag", revision, adapter_dir, evidence_by_id)
    finally:
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


# --- 5. Condition and paired evaluation -------------------------------------
# Only this section reads gold. It never runs a model, so an evaluation can be
# re-run at any time from the frozen manifests and the append-only log alone.

def evaluate_condition(model_key: str, condition: str) -> tuple[list[dict[str, object]], dict[str, float | int]]:
    """Evaluate one completed condition independently against frozen gold."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    gold_rows = read_jsonl(DATA_DIR / "gold_test.jsonl")
    gold_by_id = {row["item_id"]: serialize_analyses(row["analyses"]) for row in gold_rows}
    assert len(gold_by_id) == len(gold_rows), "Duplicate test gold IDs"
    # The sentence itself comes from the gold-free inference manifest.
    sentences_by_id = {row["item_id"]: " ".join(row["input"]["eojeols"])
                       for row in read_jsonl(DATA_DIR / "inputs_test.jsonl")}
    path = RUN_DIR / "logs" / f"{model_key}_{condition}.jsonl"
    records = read_jsonl(path)
    # A partial or mismatched log must never be scored as if it were the run.
    assert len(records) == len(gold_by_id), f"Incomplete condition: {path}"
    assert {row["item_id"] for row in records} == set(gold_by_id), f"Unpaired IDs: {path}"
    assert len({row["item_id"] for row in records}) == len(records), f"Duplicate events: {path}"
    assert {row["revision"] for row in records} == {MODELS[model_key]["revision"]}
    assert all(row["prompt_sha256"] == PROMPT_SHA256 for row in records)
    # Every item of a RAG condition must have been answered under one and the same
    # retrieval configuration, and a No-RAG condition under none at all.
    configs = {row.get("retrieval_config_id") for row in records}
    if condition in RAG_CONDITIONS:
        assert configs == {retrieval.RETRIEVAL_CONFIG_ID}, f"Mixed retrieval configs: {configs}"
        assert {row.get("retrieval_sha256") for row in records} == {retrieval.RETRIEVAL_SHA256}
        assert len({row.get("corpus_version") for row in records}) == 1, "Mixed corpus versions"
        assert all(row.get("evidence_sha256") for row in records), "An item ran without evidence"
    else:
        assert configs <= {None}, f"A No-RAG condition carries retrieval provenance: {configs}"
    item_rows = reporting.build_item_rows(
        records=records, gold_by_id=gold_by_id, sentences_by_id=sentences_by_id,
        domain=DOMAIN,
        max_new_tokens=int(decoding_for(model_key, condition)["max_new_tokens"]))
    return item_rows, reporting.summarize_item_rows(item_rows)


def condition_provenance(model_key: str, condition: str) -> dict[str, object]:
    """Collect the run settings that the cumulative results table records."""
    decoding = decoding_for(model_key, condition)
    is_rag = condition in RAG_CONDITIONS
    return {"model_id": MODELS[model_key]["repo"], "revision": MODELS[model_key]["revision"],
            "domain": DOMAIN, "max_length": decoding["max_length"],
            "max_new_tokens": decoding["max_new_tokens"], "do_sample": False,
            "format_retries": FORMAT_RETRIES, "git_commit": git_commit(),
            "retrieval_config_id": retrieval.RETRIEVAL_CONFIG_ID if is_rag else "",
            "corpus_version": retrieval.corpus_version() if is_rag else "",
            "retrieval_k": retrieval.RETRIEVAL["k"] if is_rag else "",
            "note": f"{EXPERIMENT_NAME}/{model_key}"}


def save_condition_evaluation(model_key: str, condition: str, quiet: bool = False) -> dict[str, Path]:
    """Export one completed condition as CSV and append it to the results table.

    Writes the per-item CSV, the two error-analysis CSVs, and one row in
    results/task1_results.csv (mirrored to .xlsx). Re-running replaces that row
    rather than adding a duplicate, so the table holds one row per condition.
    """
    item_rows, summary = evaluate_condition(model_key, condition)
    return reporting.export_condition(
        experiment=EXPERIMENT_NAME, model_key=model_key, condition=condition,
        item_rows=item_rows, summary=summary,
        provenance=condition_provenance(model_key, condition), quiet=quiet)


def evaluate_model(model_key: str) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, dict[str, float | int]]]:
    """Pair independently completed Vanilla and SFT evaluations."""
    vanilla_rows, vanilla_summary = evaluate_condition(model_key, "vanilla")
    sft_rows, sft_summary = evaluate_condition(model_key, "sft")
    return vanilla_rows, sft_rows, {"vanilla": vanilla_summary, "sft": sft_summary}


# The four comparisons the 2x2 design asks for. The first one keeps the original
# file name, so existing paired_<model>.csv outputs are not orphaned.
CONDITION_PAIRS = (("vanilla", "sft"), ("vanilla", "vanilla_rag"),
                   ("sft", "sft_rag"), ("vanilla_rag", "sft_rag"))


def condition_is_complete(model_key: str, condition: str) -> bool:
    """True when this condition's log holds exactly one event per frozen test item."""
    path = RUN_DIR / "logs" / f"{model_key}_{condition}.jsonl"
    return path.exists() and len(read_jsonl(path)) == int(LIMITS["test"])


def save_pair_evaluation_if_ready(model_key: str,
                                  conditions: tuple[str, str] = ("vanilla", "sft"),
                                  quiet: bool = False) -> bool:
    """Export one side-by-side CSV once both of the two conditions are complete."""
    left, right = conditions
    # Both conditions must be finished; a running condition is not comparable yet.
    if not (condition_is_complete(model_key, left) and condition_is_complete(model_key, right)):
        return False
    left_rows, left_summary = evaluate_condition(model_key, left)
    right_rows, right_summary = evaluate_condition(model_key, right)
    reporting.export_pair(experiment=EXPERIMENT_NAME, model_key=model_key,
                          left_condition=left, right_condition=right,
                          left_rows=left_rows, right_rows=right_rows, quiet=quiet)
    if not quiet:
        print(f"\n=== {right} - {left} [{model_key}] ===")
        # One line per metric so the paired delta is readable without a spreadsheet.
        for name in SCORE_NAMES:
            left_value = float(left_summary[name]) * 100
            right_value = float(right_summary[name]) * 100
            print(f"  {name:20s} {left} {left_value:6.2f}%  {right} {right_value:6.2f}%  "
                  f"delta {right_value - left_value:+6.2f}p")
    return True


def save_ready_pair_evaluations(model_key: str, quiet: bool = False) -> list[tuple[str, str]]:
    """Export every comparison whose two conditions have both finished."""
    exported = []
    for pair in CONDITION_PAIRS:
        if save_pair_evaluation_if_ready(model_key, pair, quiet=quiet):
            exported.append(pair)
        elif not quiet:
            print(f"paired comparison skipped ({pair[0]} vs {pair[1]}): a log is incomplete",
                  flush=True)
    return exported


def validate_selection(selected_model_keys: tuple[str, ...]) -> None:
    """Reject empty, duplicate, or unknown selections before GPU work."""
    if not selected_model_keys:
        raise ValueError("selected_model_keys must not be empty")
    if len(set(selected_model_keys)) != len(selected_model_keys):
        raise ValueError(f"Duplicate model keys: {selected_model_keys}")
    unknown = set(selected_model_keys) - set(MODEL_KEYS)
    if unknown:
        raise ValueError(f"Unknown model keys: {sorted(unknown)}")


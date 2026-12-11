"""SFT training rows that are token-identical to inference, plus the per-row alignment check.

Used by Task 3 (task3_engine). scripts/train_evidence_sft.py (Tasks 1-2) holds the same logic
in its own pretokenize / check_alignment.

Why: TRL/unsloth build completion_mask = [0] * len(prompt rendered with the
generation prompt) + [1] * the rest of the rendered prompt+completion. Gemma 4's generation
prompt ends with an empty thought channel ('<|channel>thought\\n<channel|>', 4 tokens) that
the rendered prompt+completion lacks, so the first 4 answer tokens never got loss, a short
answer such as '[]' got none, and training saw a prompt the model never sees at inference.

Here a training row is the prompt encoded exactly as task1_engine_v2.generate_scored encodes
it (add_generation_prompt=True plus the model's template_extras) followed by the answer text
and the template's own end-of-turn suffix. check_alignment verifies every row and refuses
to train on any mismatch; it also enforces the no-reasoning rule (no reasoning preamble, only
an empty think block).
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

from annotation_experiment.task1_engine_v2 import processing_eos_token


def text_tokenizer_of(tokenizer):
    """The plain-text tokenizer inside a multimodal processor (or the tokenizer itself)."""
    return getattr(tokenizer, "tokenizer", tokenizer)


def inference_prompt_ids(tokenizer, messages: list[dict[str, str]], template_extras: dict | None) -> list[int]:
    """Prompt token ids exactly as generate_scored builds them (minus tensors/device)."""
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            return_dict=True, **(template_extras or {}))
    ids = encoded["input_ids"]
    return ids[0] if ids and isinstance(ids[0], list) else ids


def turn_suffix(tokenizer, prompt: list[dict[str, str]], completion: list[dict[str, str]],
                template_extras: dict | None) -> str:
    """Text the chat template writes right after the assistant content (e.g. '<turn|>\\n')."""
    rendered = tokenizer.apply_chat_template(prompt + completion, tokenize=False, **(template_extras or {}))
    answer = completion[0]["content"]
    position = rendered.rfind(answer)
    if position < 0:
        raise ValueError("assistant content not found in the rendered conversation")
    return rendered[position + len(answer):]


def pretokenize(tokenizer, pairs: list[dict], template_extras: dict | None) -> list[dict]:
    """Rows {input_ids, completion_mask}: inference prompt ids + answer ids, loss on the answer only."""
    text_tokenizer = text_tokenizer_of(tokenizer)
    rows = []
    # 행마다 추론과 같은 방식으로 프롬프트를 토큰화하고, 정답 + 턴 종료 문자열을 붙인다.
    for pair in pairs:
        prompt_ids = inference_prompt_ids(tokenizer, pair["prompt"], template_extras)
        answer_text = pair["completion"][0]["content"] + turn_suffix(
            tokenizer, pair["prompt"], pair["completion"], template_extras)
        answer_ids = text_tokenizer(answer_text, add_special_tokens=False)["input_ids"]
        rows.append({"input_ids": prompt_ids + answer_ids,
                     "completion_mask": [0] * len(prompt_ids) + [1] * len(answer_ids)})
    return rows


def check_alignment(tokenizer, pairs: list[dict], rows: list[dict], template_extras: dict | None,
                    log_path: Path | None = None) -> dict:
    """Refuse to train unless every row's tokens and mask are exactly what inference and the answer imply.

    Per row: (1) the unmasked prefix equals the inference prompt ids; (2) the masked part decodes
    back to answer + end-of-turn (NFC-only differences are allowed and counted, see below);
    (3) the end-of-turn holds the stop token; (4) mask shape; (5) no reasoning preamble and no
    non-empty think block in the prompt.
    """
    eos = processing_eos_token(tokenizer)
    text_tokenizer = text_tokenizer_of(tokenizer)
    suffixes, nfc_rows = set(), []
    # 모든 행을 검사한다. 하나라도 어긋나면 학습하지 않는다.
    for index, (pair, row) in enumerate(zip(pairs, rows, strict=True)):
        ids, mask = row["input_ids"], row["completion_mask"]
        n_prompt = mask.index(1) if 1 in mask else len(mask)
        problems = []
        if len(ids) != len(mask) or sum(mask) == 0 or not all(mask[n_prompt:]):
            problems.append("mask shape")
        if ids[:n_prompt] != inference_prompt_ids(tokenizer, pair["prompt"], template_extras):
            problems.append("prompt != inference prompt")
        suffix = turn_suffix(tokenizer, pair["prompt"], pair["completion"], template_extras)
        suffixes.add(suffix)
        decoded = text_tokenizer.decode(ids[n_prompt:], skip_special_tokens=False)
        expected = pair["completion"][0]["content"] + suffix
        if decoded != expected:
            # Qwen 토크나이저는 한자 호환 문자(U+F900대)를 NFC로 바꾼다. 정규화만 다르면 허용하고 센다.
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
        lines.append("LOSS TOKENS: " + repr(text_tokenizer.decode(row["input_ids"][n_prompt:],
                                                                skip_special_tokens=False)))
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return {"rows": len(rows), "suffixes": sorted(suffixes), "stop_token": eos, "nfc_normalized_rows": nfc_rows}

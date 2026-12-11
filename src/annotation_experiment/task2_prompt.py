"""Task 2 (NIKL dependency parsing) prompt, serialization and output parsing.

The model receives only the corpus eojeols, numbered, because the NIKL DP
corpus carries no morphology layer; it returns one [head, label] pair per eojeol.
Heads are 1-based eojeol IDs and -1 marks the root, exactly as in the NIKL
corpus, so gold heads are used verbatim. The same PROMPT serves Vanilla
inference and SFT training, so PROMPT_SHA256 identifies both.
"""

from __future__ import annotations

import hashlib
import json

SYNTAX_TAGS = ("NP", "VP", "AP", "VNP", "DP", "IP", "X", "L", "R")
FUNCTION_TAGS = ("SBJ", "OBJ", "MOD", "AJT", "CMP", "CNJ")
LABELS = frozenset(SYNTAX_TAGS) | frozenset(
    f"{syntax}_{function}" for syntax in SYNTAX_TAGS for function in FUNCTION_TAGS)

# Minimal prompt: task, tag set, format and one plain
# example only; guideline rules reach the model through RAG, never through PROMPT.
PROMPT_VERSION = "v2-minimal"

PROMPT = """너는 한국어 의존 구문 분석 전문가다. 입력 어절마다 지배소와 의존 관계 태그를 부착하라.

# 작업 설명
입력은 문장 어절을 원래 순서대로 담은 JSON 배열이다. 각 원소는 [어절 번호, 어절]이며 어절 번호는 1부터 시작한다.
출력은 JSON 배열로 작성하고, 각 원소는 [지배소 어절 번호, 의존 관계 태그]이다.
출력 배열은 입력 배열과 길이 및 순서가 반드시 같아야 한다.
최상위 지배소(ROOT)의 지배소 번호는 -1로 쓴다.
JSON 배열 외의 설명이나 코드 블록은 출력하지 않는다.

# 태그 세트
의존 관계 태그는 구문 태그 단독 또는 `구문 태그_기능 태그`로 쓴다.
[구문 태그] NP 체언·미등재어 | VP 용언 | AP 부사구 | VNP 긍정지정사구(명사+이다) | DP 관형사구 | IP 감탄사구 | X 의사구(조사 단독·기호 등) | L 왼쪽 괄호·따옴표 | R 오른쪽 괄호·따옴표
[기능 태그] SBJ 주어 | OBJ 목적어 | MOD 관형어(체언 수식) | AJT 부사어(용언 수식) | CMP 보어 | CNJ 접속어

# 출력 형식 예
입력: [[1, "철수가"], [2, "책을"], [3, "읽었다."]]
출력: [[3, "NP_SBJ"], [3, "NP_OBJ"], [-1, "VP"]]"""
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()


def serialize_input(eojeols: list[str]) -> str:
    """Serialize corpus eojeols as the model's numbered JSON input."""
    if not eojeols or any(not isinstance(form, str) or not form for form in eojeols):
        raise ValueError("eojeols must contain nonempty strings")
    return json.dumps([[index, form] for index, form in enumerate(eojeols, 1)], ensure_ascii=False)


def make_messages(eojeols: list[str], evidence: str | None = None) -> list[dict[str, str]]:
    """Make the two-message task prompt; evidence (RAG) goes above the input."""
    user = serialize_input(eojeols)
    if evidence is not None:
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("evidence must be a nonempty string when given")
        user = f"{evidence}\n\n{user}"
    return [{"role": "system", "content": PROMPT},
            {"role": "user", "content": user}]


def parse_parse(text: str, expected_words: int | None = None) -> list[tuple[int, str]]:
    """Parse a [[head, label], ...] response, rejecting only format failures.

    Tree-shape errors (a non-final root, crossing arcs, leftward heads) are wrong
    predictions to be scored, not format failures, so they are not rejected here.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty JSON array")
    try:
        pairs = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON parse: {exc.msg}") from exc
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Expected a nonempty JSON array")
    size = len(pairs)
    parsed: list[tuple[int, str]] = []
    # Check each pair's shape, head range and label inventory.
    for index, pair in enumerate(pairs, 1):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"Eojeol {index}: expected [head, label]")
        head, label = pair
        if isinstance(head, bool) or not isinstance(head, int) or not (head == -1 or 1 <= head <= size) or head == index:
            raise ValueError(f"Eojeol {index}: invalid head {head!r}")
        if label not in LABELS:
            raise ValueError(f"Eojeol {index}: invalid label {label!r}")
        parsed.append((head, label))
    if expected_words is not None and size != expected_words:
        raise ValueError(f"Expected {expected_words} eojeol parses, found {size}")
    return parsed


def gold_from_dp(dp: list[dict[str, object]]) -> list[tuple[int, str]]:
    """Convert a NIKL `DP` array (JSON or CSV rows) to [(head, label)]; `dependent` is derivable and dropped."""
    ordered = sorted(dp, key=lambda row: int(row["word_id"]))
    if [int(row["word_id"]) for row in ordered] != list(range(1, len(ordered) + 1)):
        raise ValueError("DP word_ids must be 1..n without gaps")
    # Heads and labels are kept verbatim, including the -1 root.
    return [(int(row["head"]), str(row["label"])) for row in ordered]


def serialize_parse(pairs: list[tuple[int, str]]) -> str:
    """Render gold [(head, label)] as the assistant completion string."""
    serialized = json.dumps([[head, label] for head, label in pairs], ensure_ascii=False)
    parse_parse(serialized, expected_words=len(pairs))
    return serialized


def make_training_messages(row: dict[str, object]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Render one SFT row {item_id, eojeols, heads, labels} into prompt and completion."""
    eojeols, heads, labels = row["eojeols"], row["heads"], row["labels"]
    if not all(isinstance(value, list) for value in (eojeols, heads, labels)):
        raise ValueError(f"Invalid SFT row: {row.get('item_id')}")
    if not len(eojeols) == len(heads) == len(labels):
        raise ValueError(f"Unaligned SFT row: {row.get('item_id')}")
    prompt = make_messages(eojeols)
    completion = [{"role": "assistant", "content": serialize_parse(list(zip(heads, labels)))}]
    return prompt, completion

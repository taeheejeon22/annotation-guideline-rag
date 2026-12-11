"""Format-failure rule v2 used for the reported scores of Tasks 1-3 (applied to the first outputs).

Principle: breaking the output structure or the tag list the prompt gives is a format failure
(the whole sentence scores wrong); a wrong number (Task 2 head, Task 3 start eojeol) is a wrong
unit, not a format failure. A completion that reached the generation cap is a format failure too.

Each check returns every violated type at once (the whole sentence is checked, not up to the first
bad element), so one sentence can carry several flags:
    truncated        completion tokens >= max_new_tokens (a JSON error caused by it is not flagged)
    json_error       empty text, invalid JSON or a top-level value that is not an array
    length_mismatch  array length != number of input eojeols (Tasks 1-2; [] counts here)
    element_format   Task 1: element not a nonempty string, or a token not "form/TAG" with TAG in the prompt's tag set
                     Task 2: element not [int, str] or label outside LABELS
                     Task 3: element not [int, str, str], empty text or label, or label outside the 150 labels
When the text is not readable JSON the other types cannot be checked and stay 0.

Differences from the rule used so far (task1_morphology_v2.parse_analysis, task2_prompt.parse_parse,
task3_prompt.parse_mentions):
    Task 1  the tag must be in the prompt's tag list (was: 1-3 capitals)
    Task 2  a self or out-of-range head is a wrong head, not a format failure
    Task 3  a label outside the list is a format failure (was: a false positive); an out-of-range
            start is a false positive (was: a format failure)
Gold is never read here; scoring functions receive it from the caller.
"""

from __future__ import annotations

import json
import re
from collections import Counter

from annotation_experiment.task1_morphology_v2 import score_words
from annotation_experiment.task1_prompt import PROMPT as TASK1_PROMPT
from annotation_experiment.task2_prompt import LABELS as TASK2_LABELS
from annotation_experiment.task3_prompt import COARSE, LABELS as TASK3_LABELS, align_mention


def _task1_tags() -> frozenset[str]:
    """Tag codes listed under '# 태그 세트' of the Task 1 prompt (47 codes)."""
    section = TASK1_PROMPT.split("# 태그 세트", 1)[1].split("# 출력 형식 예", 1)[0]
    return frozenset(re.findall(r"\b([A-Z]{2,3})\b", section))


TASK1_TAGS = _task1_tags()
assert len(TASK1_TAGS) == 47, "Task 1 prompt tag set changed"
FLAGS = {1: ("truncated", "json_error", "length_mismatch", "element_format"),
         2: ("truncated", "json_error", "length_mismatch", "element_format"),
         3: ("truncated", "json_error", "element_format")}


def _load(text: str | None, truncated: bool) -> tuple[list | None, dict[str, int]]:
    """Decode the top-level JSON array; flags truncated / json_error (never both)."""
    flags = {"truncated": int(truncated), "json_error": 0}
    try:
        value = json.loads(text) if isinstance(text, str) and text.strip() else None
    except json.JSONDecodeError:
        value = None
    if not isinstance(value, list):
        # 잘린 출력이 읽히지 않는 것은 잘림의 결과이므로 JSON 오류로 겹쳐 세지 않는다.
        flags["json_error"] = int(not truncated)
        return None, flags
    return value, flags


def _token_ok(token: str) -> bool:
    """One Task 1 token is "form/TAG": nonempty form before the last slash, TAG in the prompt's tag set."""
    form, slash, tag = token.rpartition("/")
    return bool(slash) and bool(form) and tag in TASK1_TAGS


def check_task1(text: str | None, n_eojeols: int, truncated: bool = False) -> tuple[dict[str, int], list | None]:
    """Task 1 flags and, when no flag is set, the parsed [[(form, tag), ...], ...]."""
    groups, flags = _load(text, truncated)
    flags.update(length_mismatch=0, element_format=0)
    if groups is None:
        return flags, None
    flags["length_mismatch"] = int(len(groups) != n_eojeols)
    parsed = []
    # 어절 문자열마다 모든 토큰을 검사한다(첫 위반에서 멈추지 않는다).
    for group in groups:
        if not isinstance(group, str) or not group.strip():
            flags["element_format"] = 1
            continue
        tokens = group.split()
        if not all(_token_ok(token) for token in tokens):
            flags["element_format"] = 1
            continue
        parsed.append([tuple(token.rsplit("/", 1)) for token in tokens])
    return flags, (None if any(flags.values()) else parsed)


def check_task2(text: str | None, n_eojeols: int, truncated: bool = False) -> tuple[dict[str, int], list | None]:
    """Task 2 flags and, when no flag is set, the parsed [(head, label), ...]; heads are not range-checked."""
    pairs, flags = _load(text, truncated)
    flags.update(length_mismatch=0, element_format=0)
    if pairs is None:
        return flags, None
    flags["length_mismatch"] = int(len(pairs) != n_eojeols)
    # 원소마다 [정수, 목록 안 태그] 꼴인지 본다. 지배소 번호의 범위·자기 지배는 채점에서 오답이 된다.
    for pair in pairs:
        ok = (isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], int)
              and not isinstance(pair[0], bool) and isinstance(pair[1], str) and pair[1] in TASK2_LABELS)
        flags["element_format"] |= int(not ok)
    return flags, (None if any(flags.values()) else [tuple(pair) for pair in pairs])


def check_task3(text: str | None, n_eojeols: int, truncated: bool = False) -> tuple[dict[str, int], list | None]:
    """Task 3 flags and, when no flag is set, the parsed [(start, text, label), ...]; starts are not range-checked.

    n_eojeols is unused (no length rule for Task 3); it keeps the three checks' signatures the same.
    """
    triples, flags = _load(text, truncated)
    flags["element_format"] = 0
    if triples is None:
        return flags, None
    # 원소마다 [정수, 비지 않은 문자열, 목록 안 라벨] 꼴인지 본다.
    for triple in triples:
        ok = (isinstance(triple, list) and len(triple) == 3 and isinstance(triple[0], int)
              and not isinstance(triple[0], bool) and isinstance(triple[1], str) and triple[1].strip() != ""
              and isinstance(triple[2], str) and triple[2] in TASK3_LABELS)
        flags["element_format"] |= int(not ok)
    return flags, (None if any(flags.values()) else [tuple(triple) for triple in triples])


CHECK = {1: check_task1, 2: check_task2, 3: check_task3}


def score_task1(parsed: list | None, gold: list[list[tuple[str, str]]]) -> dict[str, float]:
    """score_words of one item; a format failure (None) scores 0 on every measure."""
    if parsed is None:
        return dict.fromkeys(("word_seg_accuracy", "word_full_accuracy", "seg_strict", "full_strict",
                              "seg_degree", "full_degree"), 0.0)
    return score_words(gold, parsed)


def score_task2(parsed: list | None, gold: list[tuple[int, str]]) -> dict[str, int]:
    """Head / label / both correct counts of one item; a format failure scores every eojeol wrong.

    A self or out-of-range head never equals a gold head, so it is a wrong head (UAS, LAS) while
    its label is still scored for LS.
    """
    counts = {"n_words": len(gold), "head_correct": 0, "label_correct": 0, "both_correct": 0,
              "format_ok": parsed is not None, "invalid_head": 0}
    if parsed is None:
        return counts
    # 어절마다 지배소와 태그를 정답과 비교한다.
    for index, ((head, label), (gold_head, gold_label)) in enumerate(zip(parsed, gold), 1):
        counts["invalid_head"] += head == index or not (head == -1 or 1 <= head <= len(parsed))
        counts["head_correct"] += head == gold_head
        counts["label_correct"] += label == gold_label
        counts["both_correct"] += head == gold_head and label == gold_label
    return counts


def score_task3(parsed: list | None, gold: list, eojeols: list[str]) -> dict[str, object]:
    """Entity counts of one item, keys as task3_evaluation.score_item plus invalid_start.

    A mention whose start is outside 1..n stays in n_pred and matches no gold entity (invalid_start);
    unaligned text is counted as before. invalid_label is always 0 here (a list-external label is a
    format failure under this rule). A format failure is an empty prediction.
    """
    gold = [tuple(span) for span in gold]
    mentions = parsed or []
    in_range = [m for m in mentions if 1 <= m[0] <= len(eojeols)]
    spans = [align_mention(eojeols, m) for m in in_range]
    aligned = [s for s in spans if s is not None]

    def matches(predicted: list[tuple], reference: list[tuple]) -> int:
        """Multiset intersection size."""
        return sum((Counter(predicted) & Counter(reference)).values())

    return {
        "n_gold": len(gold),
        "n_pred": len(mentions),
        "correct": matches(aligned, gold),
        "span_correct": matches([(b, e) for b, e, _ in aligned], [(b, e) for b, e, _ in gold]),
        "coarse_correct": matches([(b, e, COARSE[l]) for b, e, l in aligned], [(b, e, COARSE[l]) for b, e, l in gold]),
        "unaligned": len(spans) - len(aligned),
        "invalid_start": len(mentions) - len(in_range),
        "invalid_label": 0,
        "exact": parsed is not None and len(aligned) == len(mentions) and Counter(aligned) == Counter(gold),
        "format_ok": parsed is not None,
    }

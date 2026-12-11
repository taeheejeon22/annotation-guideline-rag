"""Guideline evidence for Task 2 (dependency parsing): rule-selected chunks vs. the whole guideline.

Two evidence kinds, both built from guideline text only (no corpus statistics):

    full   every chunk of the task's guideline, in document order
    rag    a core set of chunks plus chunks triggered by deterministic rules

The rules read the lower annotation layer: gold NIKL morphology (MP) of the same
sentence, joined by sentence_id. They never read the task's own gold (DP heads and
labels). Task 2 uses the dp2021 guideline chunks. render and sha256 are shared with Task 3.

Why chunk rules: the chatbot's tag routes are unusable here. All 30 DP labels route
to two definition clauses.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
RAG_DIR = ROOT / "RAG"
CHUNK_FILES = {"dp": RAG_DIR / "dp2021_guideline_chunks_enriched_norm.jsonl"}
EVIDENCE_HEADER = "# 참고 지침"

# One eojeol of MP gold: [(form, tag), ...].
Word = list[tuple[str, str]]

QUOTE_MARKS = {"“", "”", "\"", "‘", "’", "'", "「", "」", "『", "』"}
TIME_NOUNS = {"오늘", "어제", "내일", "지금", "현재", "최근", "당시", "올해", "지난해", "내년",
              "작년", "이날", "그날", "그동안", "이후", "앞서", "이번", "지난달", "다음달"}
DEPENDENT_NOUNS_MODAL = {"것", "수", "적", "줄", "터", "듯", "만", "뻔", "법", "리", "바", "셈"}
EXCLUDED_PREDICATES = {"대하", "위하", "관하", "의하", "따르", "통하", "비롯하", "인하"}
ADV_PHRASES = {"마치", "물론", "역시", "특히", "다만", "또한", "사실", "결국", "아마"}
PREDICATE_TAGS = {"VV", "VA", "VX", "VCP", "VCN"}


# --- Guideline chunks --------------------------------------------------------

def load_sections(kind: str) -> list[tuple[str, str, str]]:
    """Return [(section_no, title, text)] in document order; split chunks are joined."""
    sections: dict[str, list] = {}
    # 같은 조항이 -1, -2로 나뉜 청크는 순서대로 이어 붙인다.
    for line in CHUNK_FILES[kind].read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        chunk = json.loads(line)
        entry = sections.setdefault(str(chunk["section_no"]), [str(chunk["title"]), []])
        entry[1].append(str(chunk["text"]).strip())
    return [(section, title, "\n".join(part for part in parts if part))
            for section, (title, parts) in sections.items()]


def render(sections: list[tuple[str, str, str]], wanted: set[str] | None = None) -> str:
    """Render the chosen sections (all when wanted is None) in document order."""
    blocks = []
    # 본문이 빈 표제 조항도 제목은 남겨 계층이 보이게 한다.
    for section, title, text in sections:
        if wanted is not None and section not in wanted:
            continue
        blocks.append(f"[{section}] {title}" + (f"\n{text}" if text else ""))
    if not blocks:
        raise ValueError("no guideline section selected")
    return EVIDENCE_HEADER + "\n" + "\n\n".join(blocks)


def sha256(text: str) -> str:
    """Hash of an exact evidence string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- MP gold of a sentence ---------------------------------------------------

def words_from_mp(sentence: dict) -> list[Word]:
    """Group a NIKL MP sentence's morphemes by word_id into [(form, tag)] per eojeol."""
    words: dict[int, Word] = {}
    # 형태소를 어절 번호별로 모은다. 순서는 형태소 id 순서를 따른다.
    for morpheme in sorted(sentence["morpheme"], key=lambda m: int(m["id"])):
        words.setdefault(int(morpheme["word_id"]), []).append((str(morpheme["form"]), str(morpheme["label"])))
    return [words[word_id] for word_id in sorted(words)]


def _tags(word: Word) -> list[str]:
    return [tag for _, tag in word]


def _has(words: list[Word], tag: str, forms: set[str] | None = None) -> bool:
    """True when some morpheme has this tag (and, if given, one of these forms)."""
    return any(t == tag and (forms is None or f in forms) for word in words for f, t in word)


def _count_words_with(words: list[Word], tag: str) -> int:
    return sum(tag in _tags(word) for word in words)


def _clause_markers(words: list[Word]) -> int:
    """Number of non-final eojeols that close an embedded or linked clause."""
    return sum(any(t in {"EC", "ETN", "ETM"} for t in _tags(word)) for word in words[:-1])


def _any_word(words: list[Word], test: Callable[[Word], bool]) -> bool:
    return any(test(word) for word in words)


def _followed_by(words: list[Word], first: Callable[[Word], bool], second: Callable[[Word], bool]) -> bool:
    """True when an eojeol matching first is directly followed by one matching second."""
    return any(first(a) and second(b) for a, b in zip(words, words[1:]))


def _is_noun_conjunction(word: Word) -> bool:
    """Noun eojeol ending in a comma, e.g. '미국,'."""
    return len(word) >= 2 and word[-1] == (",", "SP") and word[-2][1].startswith("N")


# --- Task 2 (DP) rules -------------------------------------------------------

DP_CORE = {"1", "2", "2.1", "2.2", "3", "3.1"}


def dp_sections(words: list[Word]) -> set[str]:
    """DP guideline sections triggered by a sentence's MP gold."""
    hit = set(DP_CORE)
    tags = [_tags(word) for word in words]
    # 문장 단위 규칙을 차례로 본다. 각 줄이 조항 하나(또는 묶음)를 켠다.
    if any(t in {"EC", "ETN"} for word_tags in tags[:-1] for t in word_tags):
        hit |= {"3.2", "3.2.1", "3.2.1.1", "3.2.1.2", "3.2.1.3"}
    if _has(words, "ETM"):
        hit |= {"3.2", "3.2.2", "3.2.2.1", "3.2.2.2", "4", "4.1"}
    if _clause_markers(words) >= 3:
        hit |= {"3.2", "3.2.3"}
    # 간접 인용: 종결어미 뒤에 인용 조사나 연결어미 '고'가 붙은 어절.
    if _has(words, "JKQ") or _any_word(words, lambda w: any(
            t == "EF" and i + 1 < len(w) and w[i + 1][1] in {"EC", "JKQ"} for i, (_, t) in enumerate(w))):
        hit |= {"3.2", "3.2.4", "3.2.4.1"}
    if _has(words, "SS", QUOTE_MARKS):
        hit |= {"3.2", "3.2.4", "3.2.4.2"}
    if _count_words_with(words, "JKS") >= 2:
        hit |= {"3.2", "3.2.5"}
    if _has(words, "JC") or _has(words, "MAG", {"및"}) or _any_word(words, _is_noun_conjunction):
        hit |= {"4", "4.2"}
    if _followed_by(words, lambda a: bool({"VV", "VA"} & set(_tags(a))) and _tags(a)[-1] == "EC",
                    lambda b: bool({"VV", "VA"} & set(_tags(b)))):
        hit |= {"4", "4.3", "4.3.1"}
    if _has(words, "VX"):
        hit |= {"4", "4.3", "4.3.2"}
    if _any_word(words, lambda w: any(f in DEPENDENT_NOUNS_MODAL and t == "NNB" for f, t in w)) and \
            any(t in PREDICATE_TAGS for word_tags in tags for t in word_tags):
        hit |= {"4", "4.3", "4.3.3"}
    if _any_word(words, lambda w: ("중", "NNB") in w or ("중", "NNG") in w) and _has(words, "VCP"):
        hit |= {"4", "4.3", "4.3.4"}
    # 4.4는 기호가 홀로 어절을 이룰 때(L/R/X)만 다룬다. 기호가 어절에 붙어 있으면 그 어절의
    # 보통 라벨을 따른다. 전체 DP 말뭉치 150,082문장에서 L 14·R 21건뿐이고, 홀로 선 기호
    # 어절(1,397문장)은 대부분 X였다. 그래서 SS 존재만으로 켜지 않는다.
    if _any_word(words, lambda w: all(t.startswith("S") and t not in {"SN", "SL", "SH"} for t in _tags(w))):
        hit |= {"4", "4.4"}
    if _has(words, "SL") or _has(words, "SH"):
        hit |= {"4", "4.5"}
    if _any_word(words, lambda w: any(t == "ETN" and i + 1 < len(w) and w[i + 1][1] in {"JKS", "JKO"}
                                      for i, (_, t) in enumerate(w))):
        hit |= {"5", "5.1", "5.1.1"}
    if _any_word(words, lambda w: any(f in {"즈음", "쯤", "정도"} for f, _ in w)):
        hit |= {"5", "5.1", "5.1.2"}
    if _any_word(words, lambda w: any(t in {"SN", "NR"} for t in _tags(w)) and "JKO" in _tags(w)):
        hit |= {"5", "5.1", "5.1.3"}
    if _has(words, "MAG", {"없이", "같이"}):
        hit |= {"5", "5.2", "5.2.2"}
    if _any_word(words, lambda w: any(f in {"부터", "까지"} and t in {"JX", "JKB"} for f, t in w)):
        hit |= {"5", "5.3"}
    if _followed_by(words, lambda a: ("게", "EC") in a, lambda b: any(f == "하" and t in {"VV", "VX"} for f, t in b)):
        hit |= {"5", "5.4"}
    if any("EF" in word_tags for word_tags in tags[:-1]):
        hit |= {"5", "5.5"}
    if _any_word(words, lambda w: len(w) == 1 and w[0][0] in TIME_NOUNS):
        hit |= {"5", "5.6"}
    if words and not any(t in PREDICATE_TAGS or t == "EF" for t in tags[-1]):
        hit |= {"5", "5.7", "3.2", "3.2.1", "3.2.1.2"}
    return hit


RULES = {"dp": dp_sections}
CORE = {"dp": DP_CORE}


# --- Compact evidence for evidence-aware SFT ---------------------------------

def section_frequency(triggered: list[set[str]]) -> dict[str, float]:
    """Share of sentences that trigger each section (computed on the train split)."""
    counts: dict[str, int] = {}
    # 문장마다 켜진 조항을 센다.
    for sections in triggered:
        for section in sections:
            counts[section] = counts.get(section, 0) + 1
    return {section: count / len(triggered) for section, count in counts.items()}


def compact_sections(kind: str, triggered: set[str], frequency: dict[str, float],
                     sections: list[tuple[str, str, str]], budget: int) -> list[str]:
    """Pick non-core triggered sections, rarest first, whole clauses only, within budget chars.

    Core sections are dropped: they are the same for every sentence, so after training
    they carry no item-specific signal and only cost length. A rare trigger is the most
    specific one (e.g. 5.4 장형 사동 over 3.2.1 내포문), so it goes first. Sections with
    an empty body (headings) are skipped.
    """
    length = {section: len(f"[{section}] {title}\n{text}") for section, title, text in sections if text}
    candidates = sorted((s for s in triggered if s not in CORE[kind] and s in length),
                        key=lambda s: (frequency.get(s, 0.0), [int(x) for x in s.split(".")]))
    chosen, used = [], len(EVIDENCE_HEADER) + 1
    # 예산에 들어가는 조항만 순서대로 담는다. 넘치면 건너뛰고 다음을 본다.
    for section in candidates:
        cost = length[section] + 2
        if used + cost > budget:
            continue
        chosen.append(section)
        used += cost
    return chosen

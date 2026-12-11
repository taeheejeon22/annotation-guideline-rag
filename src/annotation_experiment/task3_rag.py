"""Guideline evidence for Task 3 (named entities): deterministic section selection, frozen offline.

How each task builds RAG evidence (all gold-free, LLM-free, frozen once):
    Task 1        guideline chatbot code at L1, one template-A query per eojeol; Kiwi tags
                  route each eojeol straight to its clause (task1_retrieval_v3)
    Task 2        rules over the gold morphology layer of the same sentence pick clauses
                  (guideline_rag.py); the chatbot routes were unusable there
    Task 3 (here) the Task 2 approach. Template A does not work for named entities: only
                  guideline example forms have a direct route, and the bundle's tfidf search
                  returned the same clause (6.15.16 TM_SPORTS) for every other eojeol at
                  ~11 s per query. These sentences have no gold morphology
                  layer, so the lower layer is Kiwi, as in Task 1.

Source: the parsed 2022 NE guideline (RAG/task_3/el2022_guideline_chunks_enriched_norm.jsonl), 761 sections. Units:
    zone 6   one unit per label: the label's section and its subsections, whole subsections
             only, at most UNIT_CAP characters, kept in the order 정의 및 설명 > 주의 사항 >
             분석 대상 > 예문 (rules before lists) and rendered in document order
    zone 2-5 one unit per section (태깅 대상 / 단위 / 범주 / 특수 항목)
    excluded zone 1 (the tag-set overview table, already in the prompt) and zone 7 (entity
             linking, outside this task)

Per item, in this order, until TOP_K units or BUDGET characters:
    1. number rules    Kiwi numeral (SN) + unit morpheme -> that unit's label (3명 -> QT_MAN_COUNT)
    2. example labels  a guideline example form occurs in the sentence -> the label(s) the
                       guideline gives it in its own <form: LABEL> markup (zones 2-6), longer
                       forms first. RAG/task_3/el2022_example_routes.json maps forms to the
                       sections they appear in, which are often other labels' sections; this
                       table maps them to their own label instead (dev coverage 23% -> 37%)
    3. BM25            Kiwi morphemes (nouns, numerals, units, foreign/Chinese) over the units
Settings were chosen on train gold coverage and checked on dev: share of gold
entities whose label unit is in the evidence: 0.46 on dev at UNIT_CAP 1000 / TOP_K 10 /
BUDGET 4000 (0.51 at 6000, which did not fit TRAIN_MAX_LENGTH).
An item with neither gets FALLBACK (2, 태깅 대상), so every RAG item has evidence. The
evidence of one item is the same string in Vanilla + RAG, SFT + RAG, RAFT + RAG and the
frontier RAG run. RAFT train mix (as Tasks 1-2): own 80% / distractor 10% / none 10%.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from annotation_experiment.guideline_rag import EVIDENCE_HEADER, render, sha256
from annotation_experiment.task3_prompt import LABELS

ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIR = ROOT / "RAG" / "task_3"
CHUNK_FILE = BUNDLE_DIR / "el2022_guideline_chunks_enriched_norm.jsonl"
EVIDENCE_VERSION = "v2"
EXCLUDED_ZONES = frozenset({"1", "7"})
# Kiwi 형태 태그 중 질의어로 쓰는 것: 일반·고유·의존 명사, 수사, 숫자, 외국어, 한자, 명사 파생 접미사, 기타 기호(%, ℃ 등).
QUERY_TAGS = frozenset({"NNG", "NNP", "NNB", "NR", "SN", "SL", "SH", "XSN", "SW"})
# 예시 직통에 쓰는 예시 표현의 최소 길이. 한 글자(예: '시', '도')는 문장 아무 데나 걸린다.
MIN_EXAMPLE_CHARS = 2
# 문항당 증거 상한(글자)과 단위 수 상한, 표지 단위 하나의 상한. 실제 토큰 길이는 audit_lengths가 확인한다.
# train 정답 기준으로 골랐다: 단위 3,000자·6개 0.37 → 1,500·8 0.48 → 1,000·10 0.52 → 700·14 0.57(주의 사항 대부분 탈락).
# 예산 4,000자(v2): 6,000자(v1, 미사용 폐기)는 RAFT 학습 행이 최대 7,010토큰으로 TRAIN_MAX_LENGTH 6,144를 넘었다.
# 증거 토큰/글자 최대 0.741 + 무증거 최장 행 3,005토큰 → 최악 5,974토큰. dev 적중 0.51 → 0.46.
BUDGET = 4000
TOP_K = 10
UNIT_CAP = 1000
# 단위 안에서 남기는 순서: 표지 조항 자신 > 정의 > 주의 사항(규정) > 분석 대상(목록) > 예문.
SUBSECTION_PRIORITY = {"정의 및 설명": 1, "주의 사항": 2, "분석 대상": 3, "예문": 4}
# 숫자(SN) 바로 뒤 형태 -> 표지. 뜻이 갈리는 것(주, 만, 억, 차)은 넣지 않았다.
NUMBER_UNITS = {"명": "QT_MAN_COUNT", "원": "QT_PRICE", "%": "QT_PERCENTAGE", "퍼센트": "QT_PERCENTAGE",
                "년": "DT_YEAR", "월": "DT_MONTH", "일": "DT_DAY", "시": "TI_HOUR", "분": "TI_MINUTE",
                "초": "TI_SECOND", "개": "QT_COUNT", "건": "QT_COUNT", "곳": "QT_COUNT", "회": "QT_COUNT",
                "차례": "QT_COUNT", "가구": "QT_COUNT", "세": "QT_AGE", "살": "QT_AGE", "위": "QT_ORDER",
                "번째": "QT_ORDER", "등": "QT_ORDER", "km": "QT_LENGTH", "m": "QT_LENGTH", "㎞": "QT_LENGTH",
                "㎝": "QT_LENGTH", "cm": "QT_LENGTH", "kg": "QT_WEIGHT", "t": "QT_WEIGHT", "톤": "QT_WEIGHT",
                "g": "QT_WEIGHT", "㎡": "QT_SIZE", "평": "QT_SIZE", "ha": "QT_SIZE", "℃": "QT_TEMPERATURE",
                "도": "QT_TEMPERATURE", "주년": "DT_DURATION", "개월": "DT_DURATION", "시간": "TI_DURATION"}
EXAMPLE_MARK = r"<([^<>]+?)\s*:\s*([A-Z_]+)>"
FALLBACK = "2"
SEED = 20261020
MIX = (("own", 0.8), ("distractor", 0.1), ("none", 0.1))

Section = tuple[str, str, str]


# --- Guideline sections and units --------------------------------------------

def load_sections(path: Path = CHUNK_FILE) -> list[Section]:
    """Return [(section_no, title, text)] in document order; split parts of one section are joined."""
    if not path.is_file():
        raise FileNotFoundError(f"Task 3 guideline chunks are missing: {path} (see RAG/segmentation/)")
    sections: dict[str, list] = {}
    # 같은 조항이 여러 토막으로 나뉘어 있으면 순서대로 이어 붙인다.
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        chunk = json.loads(line)
        entry = sections.setdefault(str(chunk["section_no"]), [str(chunk["title"]), []])
        entry[1].append(str(chunk["text"]).strip())
    return [(section, title, "\n".join(part for part in parts if part))
            for section, (title, parts) in sections.items()]


def rendered_length(section: Section) -> int:
    """Characters one section takes in the evidence block (see guideline_rag.render)."""
    number, title, text = section
    return len(f"[{number}] {title}" + (f"\n{text}" if text else "")) + 2


def unit_of(section_no: str, titles: dict[str, str]) -> str | None:
    """The unit a section belongs to, or None for an excluded zone.

    Zone 6: the longest prefix (at least 6.a.b) whose title is a fine label, e.g. 6.4.7.1.3 ->
    6.4.7.1 (AFA_DOCUMENT); otherwise the 6.a.b prefix (e.g. 6.4.7 AF_ART_WORKS itself) or the
    section itself (6.a, a coarse-class heading). Zones 2-5: the section itself.
    """
    parts = section_no.split(".")
    if parts[0] in EXCLUDED_ZONES:
        return None
    if parts[0] != "6" or len(parts) < 3:
        return section_no
    # 가장 긴 접두사부터 보며 제목이 세분류 표지인 조항을 단위로 삼는다.
    for size in range(len(parts), 2, -1):
        prefix = ".".join(parts[:size])
        if titles.get(prefix) in LABELS:
            return prefix
    return ".".join(parts[:3])


def build_units(sections: list[Section]) -> dict[str, list[str]]:
    """unit id -> member section numbers in document order, capped at UNIT_CAP characters."""
    titles = {number: title for number, title, _ in sections}
    by_number = {number: (number, title, text) for number, title, text in sections}
    members: dict[str, list[str]] = {}
    # 조항을 문서 순서로 돌며 단위에 모은다.
    for number, _, _ in sections:
        unit = unit_of(number, titles)
        if unit is not None:
            members.setdefault(unit, []).append(number)
    capped: dict[str, list[str]] = {}
    # 단위마다 우선순위(표지 조항 > 정의 > 주의 사항 > 분석 대상 > 예문) 순으로 상한 안에 드는 조항만 남기고,
    # 남긴 조항은 문서 순서로 둔다. 첫 조항(표지 조항 자신)은 늘 남긴다.
    for unit, numbers in members.items():
        order = sorted(numbers, key=lambda n: (0 if n == unit else SUBSECTION_PRIORITY.get(titles[n], 5),
                                               numbers.index(n)))
        kept, used = [], 0
        for number in order:
            cost = rendered_length(by_number[number])
            if kept and used + cost > UNIT_CAP:
                continue
            kept.append(number)
            used += cost
        capped[unit] = sorted(kept, key=numbers.index)
    return capped


# --- Retrieval: number rules, example labels, then Kiwi BM25 --------------------

class Retriever:
    """Deterministic unit selection for one sentence; one instance per evidence build."""

    def __init__(self, sections: list[Section], require_all_labels: bool = True):
        from kiwipiepy import Kiwi
        from rank_bm25 import BM25Okapi
        self.kiwi = Kiwi()
        self.sections = sections
        self.by_number = {number: (number, title, text) for number, title, text in sections}
        self.units = build_units(sections)
        self.unit_ids = list(self.units)
        self.order = {unit: index for index, unit in enumerate(self.unit_ids)}
        self.cost = {unit: sum(rendered_length(self.by_number[n]) for n in members)
                     for unit, members in self.units.items()}
        titles = {number: title for number, title, _ in sections}
        self.label_unit = {titles[u]: u for u in self.units if titles.get(u) in LABELS}
        missing = LABELS - set(self.label_unit)
        if missing and require_all_labels:
            raise ValueError(f"labels without a guideline unit: {sorted(missing)}")
        self.example_units = example_label_units(sections, self.label_unit)
        self.example_forms = sorted(self.example_units, key=lambda f: (-len(f), f))
        # 단위의 모든 조항 글(상한 전 전체)을 색인한다.
        corpus = [self.terms(" ".join(f"{titles[n]}\n{self.by_number[n][2]}"
                                      for n in self.all_members(unit))) for unit in self.unit_ids]
        self.bm25 = BM25Okapi(corpus)

    def all_members(self, unit: str) -> list[str]:
        """Every section of a unit (before the UNIT_CAP cut), for indexing."""
        titles = {number: title for number, title, _ in self.sections}
        return [n for n, _, _ in self.sections if unit_of(n, titles) == unit]

    def terms(self, text: str) -> list[str]:
        """Kiwi morphemes with a QUERY_TAGS tag, as surface forms, in order (repeats kept)."""
        return [token.form for token in self.kiwi.tokenize(text) if token.tag in QUERY_TAGS]

    def select(self, eojeols: list[str]) -> dict:
        """Chosen units (document order) with their member sections, query terms and why each was chosen."""
        sentence = " ".join(eojeols)
        query = [token.form for token in self.kiwi.tokenize(sentence) if token.tag in QUERY_TAGS]
        picked: dict[str, str] = {}
        used = len(EVIDENCE_HEADER) + 1

        def take(unit: str, reason: str) -> None:
            # 예산과 개수 상한 안에서만 담는다. 이미 담은 단위는 건너뛴다.
            nonlocal used
            if unit in picked or len(picked) >= TOP_K or used + self.cost[unit] > BUDGET:
                return
            picked[unit] = reason
            used += self.cost[unit]

        # 1. 숫자 + 단위: Kiwi가 숫자(SN) 바로 뒤에 낸 형태가 단위면 그 표지의 단위.
        tokens = self.kiwi.tokenize(sentence)
        for first, second in zip(tokens, tokens[1:]):
            unit = self.label_unit.get(NUMBER_UNITS.get(second.form, ""))
            if first.tag == "SN" and unit:
                take(unit, f"number:{first.form}{second.form}")
        # 2. 예시 표지: 문장에 나온 지침 예시 표현(긴 것부터)에 지침이 붙인 표지의 단위.
        routed = [form for form in self.example_forms if form in sentence]
        for form in routed:
            for unit in self.example_units[form]:
                take(unit, f"example:{form}")
        # 3. BM25: 점수 순으로 채운다(점수 0 이하는 넣지 않는다).
        scores = self.bm25.get_scores(query) if query else [0.0] * len(self.unit_ids)
        for index in sorted(range(len(self.unit_ids)), key=lambda k: (-scores[k], k)):
            if scores[index] <= 0 or len(picked) >= TOP_K:
                break
            take(self.unit_ids[index], f"bm25:{scores[index]:.3f}")
        if not picked:
            take(FALLBACK, "fallback")
        units = sorted(picked, key=self.order.get)
        return {"units": units, "sections": [n for u in units for n in self.units[u]],
                "reasons": {u: picked[u] for u in units}, "query_terms": query, "example_forms": routed}


def example_label_units(sections: list[Section], label_unit: dict[str, str]) -> dict[str, list[str]]:
    """Guideline example form -> units of the labels the guideline gives it, most frequent first.

    Read from the guideline's own <form: LABEL> markup in zones 2-6 only; forms shorter than
    MIN_EXAMPLE_CHARS are dropped (a one-character form such as '시' matches anywhere).
    """
    import re
    from collections import Counter
    labels: dict[str, Counter] = {}
    # 조항 글에서 <표현: 표지> 표시를 모두 모은다.
    for number, _, text in sections:
        if number.split(".")[0] in EXCLUDED_ZONES:
            continue
        for form, label in re.findall(EXAMPLE_MARK, text):
            form = form.strip()
            if label in LABELS and len(form) >= MIN_EXAMPLE_CHARS:
                labels.setdefault(form, Counter())[label] += 1
    return {form: [label_unit[label] for label, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
                   if label in label_unit]
            for form, counts in labels.items()}


# --- Frozen evidence for train/dev/test -------------------------------------

def draw_mode(rng: random.Random) -> str:
    """One RAFT mode for a train item."""
    draw = rng.random()
    # 누적 비율로 own / distractor / none 중 하나를 고른다.
    for name, share in MIX:
        draw -= share
        if draw < 0:
            return name
    return "own"


def build_records(retriever: Retriever, splits: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Evidence records per split. Reads only gold-free inputs (eojeols)."""
    own = {split: [retriever.select(row["input"]["eojeols"]) for row in rows] for split, rows in splits.items()}
    rng = random.Random(SEED)
    out: dict[str, list[dict]] = {}
    # split마다 문항별 증거를 정한다. train만 섞고 dev/test는 늘 자기 증거다.
    for split, rows in splits.items():
        records = []
        for index, row in enumerate(rows):
            chosen = own[split][index]
            mode = draw_mode(rng) if split == "train" else "own"
            if mode == "distractor":
                # 단위가 겹치지 않는 다른 train 문항의 증거를 빌려 온다.
                for _ in range(50):
                    other = own["train"][rng.randrange(len(splits["train"]))]
                    if not set(other["units"]) & set(chosen["units"]):
                        chosen = other
                        break
                else:
                    mode = "none"
            sections = [] if mode == "none" else chosen["sections"]
            text = render(retriever.sections, set(sections)) if sections else None
            records.append({"item_id": row["item_id"], "sentence_id": row["sentence_id"], "mode": mode,
                            "units": [] if mode == "none" else chosen["units"], "sections": sections,
                            "reasons": chosen["reasons"] if mode == "own" else {},
                            "example_forms": own[split][index]["example_forms"],
                            "query_terms": own[split][index]["query_terms"], "evidence_text": text,
                            "evidence_sha256": sha256(text) if text else None,
                            "evidence_chars": len(text) if text else 0})
        out[split] = records
    return out

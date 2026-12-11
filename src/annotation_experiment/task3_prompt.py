"""Task 3 (NIKL named-entity analysis, NIKL_EL_2022) prompt, serialization and output parsing.

The model receives the sentence as numbered eojeols, as in Task 2, and returns one
[start eojeol number, entity text, label] triple per entity mention, in sentence order.
The entity text is copied from the sentence; it starts inside the numbered eojeol and
may run over the following eojeols, joined by single spaces (e.g. "올 한해"). Gold
character offsets are recovered by searching the text from that eojeol, so the start
number only disambiguates repeated strings; it is not a separate prediction.

The label inventory is the 150-label scheme of the 2022 NIKL named-entity guideline
(ver. 2.5), as listed in data/3_NIKL_EL_2022/NIKL_EL_2022_v1.1.pdf. Entity linking
(kid, wikiid, URL) is not part of this task.

The same PROMPT serves every condition (Vanilla, SFT, RAFT, with or without guideline
evidence), so PROMPT_SHA256 identifies all of them.
"""

from __future__ import annotations

import hashlib
import json

# 대분류(영문 이름, 국문 설명) -> 세분류 라벨. 순서는 자료 설명서 표와 같다.
LABEL_GROUPS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "PS": ("PERSON", "인물", ("PS_NAME", "PS_CHARACTER", "PS_PET")),
    "FD": ("STUDY_FIELD", "학문 분야", ("FD_SCIENCE", "FD_SOCIAL_SCIENCE", "FD_MEDICINE", "FD_ART",
                                      "FD_HUMANITIES", "FD_OTHERS")),
    "TR": ("THEORY", "이론", ("TR_SCIENCE", "TR_SOCIAL_SCIENCE", "TR_MEDICINE", "TR_ART",
                            "TR_HUMANITIES", "TR_OTHERS")),
    "AF": ("ARTIFACTS", "인공물", ("AF_BUILDING", "AF_CULTURAL_ASSET", "AF_ROAD", "AF_TRANSPORT",
                               "AF_MUSICAL_INSTRUMENT", "AF_WEAPON", "AFA_DOCUMENT", "AFA_PERFORMANCE",
                               "AFA_VIDEO", "AFA_ART_CRAFT", "AFA_MUSIC", "AFW_SERVICE_PRODUCTS",
                               "AFW_OTHER_PRODUCTS")),
    "OG": ("ORGANIZATION", "기관", ("OGG_ECONOMY", "OGG_EDUCATION", "OGG_MILITARY", "OGG_MEDIA",
                                  "OGG_SPORTS", "OGG_ART", "OGG_MEDICINE", "OGG_RELIGION", "OGG_SCIENCE",
                                  "OGG_LIBRARY", "OGG_LAW", "OGG_POLITICS", "OGG_FOOD", "OGG_HOTEL",
                                  "OGG_OTHERS")),
    "LC": ("LOCATION", "장소", ("LCP_COUNTRY", "LCP_PROVINCE", "LCP_COUNTY", "LCP_CITY", "LCP_CAPITALCITY",
                              "LCG_RIVER", "LCG_OCEAN", "LCG_BAY", "LCG_MOUNTAIN", "LCG_ISLAND",
                              "LCG_CONTINENT", "LC_SPACE", "LC_OTHERS")),
    "CV": ("CIVILIZATION", "문명", ("CV_CULTURE", "CV_TRIBE", "CV_LANGUAGE", "CV_POLICY", "CV_LAW",
                                  "CV_CURRENCY", "CV_TAX", "CV_FUNDS", "CV_ART", "CV_SPORTS",
                                  "CV_SPORTS_POSITION", "CV_SPORTS_INST", "CV_PRIZE", "CV_RELATION",
                                  "CV_OCCUPATION", "CV_POSITION", "CV_FOOD", "CV_DRINK", "CV_FOOD_STYLE",
                                  "CV_CLOTHING", "CV_BUILDING_TYPE")),
    "DT": ("DATE", "날짜", ("DT_DURATION", "DT_DAY", "DT_WEEK", "DT_MONTH", "DT_YEAR", "DT_SEASON",
                          "DT_GEOAGE", "DT_DYNASTY", "DT_OTHERS")),
    "TI": ("TIME", "시간", ("TI_DURATION", "TI_HOUR", "TI_MINUTE", "TI_SECOND", "TI_OTHERS")),
    "QT": ("QUANTITY", "수량", ("QT_AGE", "QT_SIZE", "QT_LENGTH", "QT_COUNT", "QT_MAN_COUNT", "QT_WEIGHT",
                              "QT_PERCENTAGE", "QT_SPEED", "QT_TEMPERATURE", "QT_VOLUME", "QT_ORDER",
                              "QT_PRICE", "QT_PHONE", "QT_SPORTS", "QT_CHANNEL", "QT_ALBUM", "QT_ADDRESS",
                              "QT_OTHERS")),
    "EV": ("EVENT", "사건", ("EV_ACTIVITY", "EV_WAR_REVOLUTION", "EV_SPORTS", "EV_FESTIVAL", "EV_OTHERS")),
    "AM": ("ANIMAL", "동물", ("AM_INSECT", "AM_BIRD", "AM_FISH", "AM_MAMMALIA", "AM_AMPHIBIA", "AM_REPTILIA",
                            "AM_TYPE", "AM_PART", "AM_OTHERS")),
    "PT": ("PLANT", "식물", ("PT_FRUIT", "PT_FLOWER", "PT_TREE", "PT_GRASS", "PT_TYPE", "PT_PART",
                           "PT_OTHERS")),
    "MT": ("MATERIAL", "물질", ("MT_ELEMENT", "MT_METAL", "MT_ROCK", "MT_CHEMICAL")),
    "TM": ("TERM", "용어", ("TM_COLOR", "TM_DIRECTION", "TM_CLIMATE", "TM_SHAPE", "TM_CELL_TISSUE_ORGAN",
                          "TMM_DISEASE", "TMM_DRUG", "TMI_HW", "TMI_SW", "TMI_SITE", "TMI_EMAIL", "TMI_MODEL",
                          "TMI_SERVICE", "TMI_PROJECT", "TMIG_GENRE", "TM_SPORTS")),
}
LABELS = frozenset(label for _, _, labels in LABEL_GROUPS.values() for label in labels)
# 세분류 -> 대분류 코드(AFA_·AFW_는 AF, OGG_는 OG, LCP_·LCG_는 LC, TMM_·TMI_·TMIG_는 TM).
COARSE = {label: code for code, (_, _, labels) in LABEL_GROUPS.items() for label in labels}
assert len(LABELS) == 150, "The 2022 NIKL NE scheme has 150 fine labels"

# Minimal prompt: task, tag set, format and one plain example
# only; guideline rules reach the model through RAG evidence, never through PROMPT.
PROMPT_VERSION = "v2-minimal"
INPUT_HEADER = "# 입력 문장"


def _tagset_lines() -> str:
    """Render the label inventory, one line per coarse class."""
    lines = []
    # 대분류마다 한 줄: [코드 영문 국문] 세분류 나열.
    for code, (english, korean, labels) in LABEL_GROUPS.items():
        lines.append(f"[{code} {english} {korean}] " + " ".join(labels))
    return "\n".join(lines)


PROMPT = f"""너는 한국어 개체명 분석 전문가다. 입력 문장에서 개체명을 모두 찾아 개체명 태그를 부착하라.

# 작업 설명
입력은 문장 어절을 원래 순서대로 담은 JSON 배열이다. 각 원소는 [어절 번호, 어절]이며 어절 번호는 1부터 시작한다.
출력은 JSON 배열로 작성하고, 각 원소는 [시작 어절 번호, 개체 표현, 개체명 태그]이다.
개체 표현은 입력 문장에 나온 글자를 그대로 옮기며, 시작 어절 안에서 시작한다. 여러 어절에 걸치면 어절 사이를 공백 하나로 잇는다.
원소는 문장에 나온 순서대로 쓴다. 개체명이 없으면 []를 출력한다.
JSON 배열 외의 설명이나 코드 블록은 출력하지 않는다.

# 태그 세트
{_tagset_lines()}

# 출력 형식 예
입력: [[1, "철수는"], [2, "부산에서"], [3, "사과"], [4, "두"], [5, "개를"], [6, "샀다."]]
출력: [[1, "철수", "PS_NAME"], [2, "부산", "LCP_CITY"], [3, "사과", "PT_FRUIT"], [4, "두 개", "QT_COUNT"]]"""
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()

# (start eojeol number, entity text, label) as the model writes it.
Mention = tuple[int, str, str]
# (begin, end, label) character span over " ".join(eojeols).
Span = tuple[int, int, str]


def serialize_input(eojeols: list[str]) -> str:
    """Serialize corpus eojeols as the model's numbered JSON input."""
    if not eojeols or any(not isinstance(form, str) or not form or " " in form for form in eojeols):
        raise ValueError("eojeols must contain nonempty strings without spaces")
    return json.dumps([[index, form] for index, form in enumerate(eojeols, 1)], ensure_ascii=False)


def make_messages(eojeols: list[str], evidence: str | None = None) -> list[dict[str, str]]:
    """Make the two-message prompt: [guideline evidence] + '# 입력 문장' + numbered eojeols.

    Every condition uses this one layout, so the only difference between a No-RAG and a
    RAG prompt is the evidence block above the header.
    """
    user = f"{INPUT_HEADER}\n{serialize_input(eojeols)}"
    if evidence is not None:
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("evidence must be a nonempty string when given")
        user = f"{evidence}\n\n{user}"
    return [{"role": "system", "content": PROMPT},
            {"role": "user", "content": user}]


def parse_mentions(text: str, n_eojeols: int) -> list[Mention]:
    """Parse a [[start, text, label], ...] response, rejecting only format failures.

    Two kinds of mention are wrong predictions, not format failures, so they are kept
    here and scored as false positives:
      * text that cannot be found where the mention says (unaligned)
      * a label outside the 150-label inventory (e.g. 'OG_OTHERS' for 'OGG_OTHERS');
        with 150 labels a wrong prefix is a labelling error, and failing the whole
        answer would also throw away the sentence's correct mentions
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a JSON array")
    try:
        triples = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc.msg}") from exc
    if not isinstance(triples, list):
        raise ValueError("Expected a JSON array")
    parsed: list[Mention] = []
    # Check each triple's shape, eojeol range, text and label type (not its inventory).
    for index, triple in enumerate(triples, 1):
        if not isinstance(triple, list) or len(triple) != 3:
            raise ValueError(f"Mention {index}: expected [start, text, label]")
        start, form, label = triple
        if isinstance(start, bool) or not isinstance(start, int) or not 1 <= start <= n_eojeols:
            raise ValueError(f"Mention {index}: invalid start eojeol {start!r}")
        if not isinstance(form, str) or not form.strip():
            raise ValueError(f"Mention {index}: empty entity text")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Mention {index}: label must be a nonempty string")
        parsed.append((start, form, label))
    return parsed


def eojeol_offsets(eojeols: list[str]) -> list[tuple[int, int]]:
    """Character [begin, end) of each eojeol in " ".join(eojeols)."""
    offsets, cursor = [], 0
    # 어절 사이 공백 하나를 건너뛰며 위치를 쌓는다.
    for form in eojeols:
        offsets.append((cursor, cursor + len(form)))
        cursor += len(form) + 1
    return offsets


def align_mention(eojeols: list[str], mention: Mention) -> Span | None:
    """Character span of a mention: first match of its text that starts inside its start eojeol."""
    start, form, label = mention
    text = " ".join(eojeols)
    begin, end = eojeol_offsets(eojeols)[start - 1]
    position = text.find(form, begin)
    if position < 0 or position >= end:
        return None
    return position, position + len(form), label


def mention_of_span(eojeols: list[str], span: Span) -> Mention:
    """Inverse of align_mention for one gold span."""
    begin, end, label = span
    offsets = eojeol_offsets(eojeols)
    # 시작 글자가 들어 있는 어절을 찾는다(공백 위에서 시작하는 개체는 없다).
    for number, (word_begin, word_end) in enumerate(offsets, 1):
        if word_begin <= begin < word_end:
            return number, " ".join(eojeols)[begin:end], label
    raise ValueError(f"Span {span} does not start inside an eojeol")


def serialize_mentions(eojeols: list[str], spans: list[Span]) -> str:
    """Render gold spans as the assistant completion; refuses spans that do not round-trip."""
    ordered = sorted(spans)
    mentions = [mention_of_span(eojeols, span) for span in ordered]
    # The completion must decode back to exactly these spans, or SFT would teach a wrong target.
    if [align_mention(eojeols, mention) for mention in mentions] != [tuple(span) for span in ordered]:
        raise ValueError("Gold spans do not round-trip through the mention format")
    serialized = json.dumps([list(mention) for mention in mentions], ensure_ascii=False)
    parse_mentions(serialized, len(eojeols))
    return serialized


def make_training_messages(row: dict[str, object],
                           evidence: str | None = None) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Render one SFT row {item_id, eojeols, entities} into prompt and completion."""
    eojeols, entities = row["eojeols"], row["entities"]
    if not isinstance(eojeols, list) or not isinstance(entities, list):
        raise ValueError(f"Invalid SFT row: {row.get('item_id')}")
    spans = [(int(begin), int(end), str(label)) for begin, end, label in entities]
    prompt = make_messages(eojeols, evidence)
    completion = [{"role": "assistant", "content": serialize_mentions(eojeols, spans)}]
    return prompt, completion

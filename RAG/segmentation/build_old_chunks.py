#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
(구) 보고서 지침을 조항 단위로 쪼갠다. 2025년 판본 청크와 같은 스키마를 낸다.

2025년 지침은 3.1.1.2 같은 십진식이라 정규식 하나로 끝났다. (구) 보고서는 다르다.
    MP(2019)  1  ->  가  ->  1)  ->  가)  ->  (1)  ->  (가)  ->  ①     (7단계)
    DP(2021)  1. ->  1.1. ->  (1)                                    (3단계)
    SR(2021)  1) ->  가.  ->  ①                                      (3단계)
게다가 MP는 표지 뒤에 점 없이 공백만 오는 제목이 있다("3    표지별 분류 기준").

그래서 과업마다 '제목 사다리'를 따로 두고, 사다리의 단계를 절의 깊이로 삼는다.
번호는 두 가지를 남긴다.
    section_no  1.2.3 형태로 정규화한 번호. 챗봇 인용과 평가에 쓴다.
    native_no   3.가.1).가) 처럼 보고서에 실제로 찍힌 표기. 사람이 원문을 찾을 때 쓴다.
정규화하는 이유는 챗봇의 인용 추출이 [3.2.4] 형태를 전제하기 때문이다.

    python build_old_chunks.py --task MP,DP,SR
    python build_old_chunks.py --task MP --outline      # 목차만 보고 확인
"""
from __future__ import annotations

import argparse, json, os, re, subprocess
from pathlib import Path

W = Path(__file__).parent
# 국립국어원 최종 보고서 PDF가 있는 폴더와 산출 폴더. 환경변수로 바꾼다.
U = Path(os.environ.get("GUIDELINE_PDF_DIR", W / "pdf"))
OUT = Path(os.environ.get("CHUNK_OUT_DIR", W))
MAX_CHARS = 1800
CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"

TASKS = {
    "MP": dict(
        name="형태 분석", year=2019,
        pdf=U / "(구) 최종 보고서_형태 분석 말뭉치 구축.pdf",
        first=76, last=158, offset=8,
        source="2019년 형태 분석 말뭉치 구축 지침 (최종보고서 제3장 2절)",
        ladder=[r"^\s{0,6}(\d{1,2})[.\s](?!\d)\s{0,8}(\S.{1,44})$",
                r"^\s{0,8}([가나다라마바사아자차카타파하])[.\s]\s{0,8}(\S.{1,44})$",
                r"^\s{0,10}(\d{1,2})\)\s*(\S.{1,44})$",
                r"^\s{0,12}([가나다라마바사아자차카타파하])\)\s*(\S.{1,44})$",
                r"^\s{0,14}\((\d{1,2})\)\s*(\S.{1,44})$",
                r"^\s{0,16}\(([가나다라마바사아자차카타파하])\)\s*(\S.{1,44})$",
                rf"^\s{{0,18}}([{CIRCLED}])\s*(\S.{{1,22}})$"]),
    "DP": dict(
        name="구문 분석", year=2021,
        pdf=U / "(구) 구문 분석 말뭉치 구축.pdf",
        first=64, last=90, offset=11,
        source="2021년 구문 분석 말뭉치 구축 지침 (최종보고서 제3장 2절)",
        # DP 는 2025년 지침과 같은 십진식이라 문서의 번호를 그대로 조항 번호로 쓴다.
        decimal=True,
        ladder=[r"^\s{0,4}(\d{1,2})\.(?!\d)\s*(\S.{1,44})$",
                r"^\s{0,6}(\d{1,2}\.\d{1,2})\.(?!\d)\s*(\S.{1,44})$",
                r"^\s{0,8}(\d{1,2}\.\d{1,2}\.\d{1,2})\.(?!\d)\s*(\S.{1,44})$",
                r"^\s{0,10}(\d{1,2}(?:\.\d{1,2}){3})\.\s*(\S.{1,44})$",
                r"^\s{0,12}\((\d{1,2})\)\s*(\S.{1,44})$"]),
    "SR": dict(
        name="의미역 분석", year=2021,
        pdf=U / "(구) 의미역 분석 말뭉치 구축 최종보고서.pdf",
        first=61, last=85, offset=13,
        source="2021년 의미역 분석 말뭉치 구축 지침 (최종보고서 제3장 2절)",
        # SR 은 본문에 "2) ...", "3) ..." 로 이어지는 긴 나열 문장이 많다.
        # 제목 길이를 짧게 제한해야 그것들이 절로 잡히지 않는다(실측: 상위 절 4개가 헛잡힘).
        ladder=[r"^\s{0,4}(\d{1,2})\)\s*(\S.{1,26})$",
                r"^\s{0,6}([가나다라마바사아자차카타파하])\.\s*(\S.{1,30})$",
                rf"^\s{{0,8}}([{CIRCLED}])\s*(\S.{{1,22}})$"]),
}

# 제목이 아닌 줄. 문장으로 끝나거나 예시·도표 줄이면 제목이 아니다.
# 제목이 아닌 줄. 문장으로 끝나거나 예시·도표 줄이면 제목이 아니다.
#   (NP / (VP 같은 표지 괄호는 넣지 않는다. 넣었더니 MP 의 "2) 대명사(NP)" 제목이
#   통째로 사라져 그 아래 절들이 모두 명사 밑으로 잘못 붙었다.
#   DP 의 예시 줄은 문장 끝 마침표와 "쪽)" 표기로 이미 걸러진다.
NOT_HEADING = re.compile(
    r"(?:다|음|임|함|됨|것)\.?\s*$|[.。]\s*$|→|\[예시\]|<그림|<표\s|\d+쪽\)|"
    r"/[A-Z]{2,3}|하였다|한다\)|있다\)")
# 표지 추출
MP_TAGS = (r"NNG|NNP|NNB|NP|NR|VV|VA|VX|VCP|VCN|MMA|MMD|MMN|MAG|MAJ|IC|"
           r"JKS|JKC|JKG|JKO|JKB|JKV|JKQ|JX|JC|EP|EF|EC|ETN|ETM|XPN|XSN|XSV|XSA|XR|"
           r"SF|SP|SS|SE|SO|SW|SL|SH|SN|NA|NF|NV")
DP_TAGS = r"NP|VP|VNP|AP|DP|IP|X|L|R"
DP_FUNC = r"SBJ|OBJ|MOD|AJT|CMP|CNJ|INT|PRN"
SR_TAGS = r"ARG\d|ARGM-\w+|AGT|EXP|THM|LOC|GOL|SRC|INS|CNC|CRT|FNL|MAG"
# 개체명(EL)은 표지가 150개라 손으로 적지 않고 표지 사전에서 읽는다.
# 긴 것부터 늘어놓아야 AF_ART_WORKS 가 AF 로 잘려 잡히지 않는다.
def _el_tags() -> str:
    import json
    f = W / "el2022_tagset.json"
    if not f.exists():
        return r"(?!x)x"                      # 사전이 없으면 아무것도 잡지 않는다
    d = json.loads(f.read_text(encoding="utf-8"))
    ts = {t["tag"] for k in ("tags", "combinations") for t in d.get(k, [])}
    return "|".join(sorted(ts, key=lambda t: (-len(t), t)))

EL_TAGS = _el_tags()
TAG_RE = {"MP": MP_TAGS, "DP": rf"(?:{DP_TAGS})(?:_(?:{DP_FUNC}))?", "SR": SR_TAGS,
          "EL": EL_TAGS}


def pages(cfg) -> list[tuple[int, list[str]]]:
    """(보고서 쪽수, 줄 목록). 쪽 바닥의 쪽번호와 각주 표시는 걷어낸다."""
    out = subprocess.run(
        ["pdftotext", "-layout", "-f", str(cfg["first"]), "-l", str(cfg["last"]),
         str(cfg["pdf"]), "-"], capture_output=True, text=True).stdout
    res = []
    for i, raw in enumerate(out.split("\f")):
        lines = [l.rstrip() for l in raw.splitlines()]
        while lines and (not lines[-1].strip()
                         or re.fullmatch(r"\s*-?\s*\d{1,3}\s*-?\s*", lines[-1])):
            lines.pop()
        res.append((cfg["first"] + i - cfg["offset"], lines))
    return res


def skip_front_toc(flat: list[tuple[int, str]]) -> int:
    """지침 첫머리의 '지침의 구성은 다음과 같다' 뒤 자체 목차를 건너뛴다.

    이 블록은 본문 제목과 형태가 같아서 걸러내지 않으면 모든 절이 두 번 잡힌다.
    블록의 끝은 '들여쓰기가 깊은 짧은 줄'이 끊기는 지점으로 본다.
    """
    for i, (_, l) in enumerate(flat[:60]):
        if re.search(r"구성은\s*다음과\s*같다", l):
            j = i + 1
            seen = 0
            while j < len(flat):
                s = flat[j][1]
                if not s.strip():
                    if seen and j + 1 < len(flat) and flat[j + 1][1].strip() \
                            and len(flat[j + 1][1]) > 46:
                        return j
                else:
                    if len(s.strip()) <= 46 and len(s) - len(s.lstrip()) >= 4:
                        seen += 1
                    elif seen >= 3:
                        return j
                j += 1
            return j
    return 0


def drop_front_toc(hs):
    """지침 첫머리의 자체 목차를 걷어낸다.

    '지침의 구성은 다음과 같다' 뒤에 본문과 똑같은 제목 목록이 한 번 더 나온다.
    들여쓰기로 가려내려 했더니 문서마다 달라 실패했다. 그래서 내용으로 가린다 —
    맨 앞 제목이 뒤에서 다시 나오고 그 뒤가 앞부분과 이어진다면, 앞쪽이 목차다.
    """
    # "2. 형태 분석 말뭉치 구축 지침" 같은 절 전체의 표제는 조항이 아니다.
    hs = [h for h in hs if "말뭉치 구축 지침" not in h[3]]
    if not hs:
        return hs
    key = lambda h: (h[1], h[2], h[3])          # 깊이·표지·제목
    first = key(hs[0])
    for i in range(len(hs) - 1, 0, -1):
        if key(hs[i]) != first:
            continue
        n = min(3, len(hs) - i, i)
        if n and all(key(hs[i + k]) == key(hs[k]) for k in range(n)):
            hs = hs[i:]
            break
    top = next((i for i, h in enumerate(hs) if h[1] == 0), 0)
    return hs[top:]                     # 최상위 절보다 앞의 목차 잔재를 버린다


def headings(task: str, flat: list[tuple[int, str]], start: int):
    """(줄 번호, 깊이, 표지, 제목, 쪽) 목록."""
    ladder = TASKS[task]["ladder"]
    out = []
    for idx in range(start, len(flat)):
        pno, line = flat[idx]
        s = line.strip()
        if not s or NOT_HEADING.search(s):
            continue
        # 제목은 빈 줄 다음에 온다. 이 조건이 없으면 문단 중간의 줄바꿈이
        # 제목으로 잡힌다(실측: "3.그", "3.및" 처럼 음절 하나가 표지로 오인됨).
        if idx > start and flat[idx - 1][1].strip():
            continue
        for depth, pat in enumerate(ladder):
            m = re.match(pat, line)
            if not m:
                continue
            label, title = m.group(1), m.group(2).strip()
            # 본문 문장이 우연히 맞는 것을 막는다
            if len(title) < 2 or title.startswith(("-", "•", "∎")):
                break
            out.append((idx, depth, label, title, pno))
            break
    return out


KO_SEQ = "가나다라마바사아자차카타파하"


def label_num(label: str):
    """표기에서 순번을 뽑는다. 1 / 가 / ① 를 모두 정수로 본다."""
    t = (label or "").strip()
    if not t:
        return None
    if t[0] in CIRCLED:
        return CIRCLED.index(t[0]) + 1
    if t[0] in KO_SEQ:
        return KO_SEQ.index(t[0]) + 1
    m = re.match(r"\d+", t)
    return int(m.group()) if m else None


def fix_restarts(hs):
    """표기가 겹쳐 하위 항목이 상위 깊이로 잘못 올라간 것을 제자리로 내린다.

    (구) 의미역 지침은 최상위도 '1)' 이고 6.바의 하위 항목도 '1)' 이다. 들여쓰기마저
    같아서(실측: 둘 다 0~1칸) 사다리로는 구분할 수 없다. 구분되는 신호는 하나뿐이다 —
    번호가 이어지는가. 최상위 1)~6) 을 다 쓴 뒤에 또 나온 1) 은 최상위일 수 없다.

    이것을 놓치면 1)~5) 가 조항 7~11 로 올라가고, 뒤따르는 사)~타) 가 마지막 최상위
    노드의 하위로 딸려 붙는다. 실제로 「인용절의 처리」가 「'것' 명사절」의 하위 조항이
    되어 있었다. 번호 연속성 검사만으로는 7·8·9·10·11 이 끊김 없이 이어져 통과한다.
    """
    last: dict[int, int] = {}       # 깊이 -> 직전 형제의 순번
    redirect: dict[int, int] = {}   # 사다리 깊이 -> 실제로 내려붙일 깊이
    prev_depth = -1
    out, moved = [], []
    for idx, depth, label, title, pno in hs:
        n = label_num(label)
        eff = None
        if depth in redirect:                       # 내려붙이는 중이던 흐름
            tgt = redirect[depth]
            if n is not None and last.get(tgt) is not None and n == last[tgt] + 1:
                eff = tgt                           # 형제로 이어진다
            else:
                redirect.pop(depth)
        if eff is None:
            if (n is not None and last.get(depth) is not None
                    and n <= last[depth] and prev_depth >= depth):
                eff = prev_depth + 1                # 번호가 역행했다 -> 하위 항목이다
                redirect[depth] = eff
            else:
                eff = depth
                for d in [d for d, t in redirect.items() if t > depth]:
                    redirect.pop(d)                 # 이 깊이가 정상이면 아래 교정은 푼다
        if eff != depth:
            moved.append((label, title, depth, eff))
        for d in [d for d in last if d > eff]:
            last.pop(d)
        last[eff] = n if n is not None else last.get(eff, 0)
        prev_depth = eff
        out.append((idx, eff, label, title, pno))
    for label, title, d0, d1 in moved:
        print(f"    [깊이 교정] {label} {title[:36]}  {d0} -> {d1}")
    return out


def number(hs):
    """깊이 흐름을 정규화 번호로 바꾼다. 깊이가 건너뛰면 그 사이를 메운다."""
    counters: list[int] = []
    native: list[str] = []
    res = []
    for idx, depth, label, title, pno in hs:
        while len(counters) > depth + 1:        # 형제는 같은 깊이의 카운터를 이어받는다
            counters.pop(); native.pop()
        while len(counters) < depth:            # 상위 절이 없으면 가상 절을 만든다
            counters.append(1); native.append("?")
        if len(counters) == depth:
            counters.append(0); native.append("")
        elif len(counters) < depth:
            raise AssertionError("깊이 계산이 어긋났습니다")
        counters[depth] += 1
        native[depth] = label
        nat = label if "." in label else ".".join(native[:depth + 1])
        res.append((idx, depth, ".".join(map(str, counters[:depth + 1])),
                    nat, title, pno))
    return res


def build(task: str, outline_only=False):
    cfg = TASKS[task]
    flat: list[tuple[int, str]] = []
    for pno, lines in pages(cfg):
        for l in lines:
            flat.append((pno, l))
        flat.append((pno, ""))     # 쪽 경계를 빈 줄로 둔다. 쪽 첫 줄의 제목이
                                   # '빈 줄 뒤' 규칙에 걸려 버려지는 것을 막는다.
    hs = drop_front_toc(headings(task, flat, 0))
    if not cfg.get("decimal"):          # 십진식은 표기 자체가 깊이를 담고 있어 교정이 불필요하고,
        hs = fix_restarts(hs)           # '5.1.2' 의 앞 숫자만 읽어 순번으로 오인하면 깊이가 망가진다.
    hs = number(hs)
    if cfg.get("decimal"):
        hs = [(i, d, nat, nat, t, pg) for i, d, sec, nat, t, pg in hs]

    if outline_only:
        print(f"\n{'='*76}\n{task} ({cfg['year']}) · 보고서 "
              f"p.{cfg['first']-cfg['offset']}~{cfg['last']-cfg['offset']} · 절 {len(hs)}개")
        for _, d, sec, nat, title, pno in hs:
            print(f"  {'  '*d}{sec:<12} {nat:<20} {title[:44]:<44} p.{pno}")
        return []

    rows = []
    trail: dict[int, str] = {}
    for i, (idx, depth, sec, nat, title, pno) in enumerate(hs):
        end = hs[i + 1][0] if i + 1 < len(hs) else len(flat)
        body = [flat[j][1] for j in range(idx + 1, end)]
        pnos = sorted({flat[j][0] for j in range(idx, end)})
        text = "\n".join(body).strip("\n")
        text = re.sub(r"\n{3,}", "\n\n", text)

        trail[depth] = f"{nat.split('.')[-1]}. {title}"
        crumb = [trail[d] for d in sorted(trail) if d <= depth]

        tags = sorted(set(re.findall(rf"\b(?:{TAG_RE[task]})\b", text)))
        parts = [text[k:k + MAX_CHARS] for k in range(0, max(len(text), 1), MAX_CHARS)] or [""]
        for p, chunk in enumerate(parts, 1):
            rows.append({
                "id": f"{task}{cfg['year']}-{sec}" + (f"-{p}" if len(parts) > 1 else ""),
                "task": task, "task_name": cfg["name"], "edition": str(cfg["year"]),
                "section_no": sec, "native_no": nat, "orig_section_no": None,
                "part": p, "n_parts": len(parts),
                "title": title, "breadcrumb": crumb, "depth": depth + 1,
                "source": cfg["source"], "report_pages": pnos,
                "text": chunk, "char_len": len(chunk),
                "has_table": chunk.count("  ") > 40,
                "tags": tags, "n_examples": chunk.count("[예시]"), "examples": [],
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="MP,DP")
    ap.add_argument("--outline", action="store_true")
    a = ap.parse_args()
    print(f"{'과업':<6}{'절':>5}{'청크':>6}{'표지':>6}{'평균자수':>9}   산출물")
    print("-" * 64)
    for t in [x.strip().upper() for x in a.task.split(",")]:
        rows = build(t, a.outline)
        if a.outline or not rows:
            continue
        out = OUT / f"{t.lower()}2019_guideline_chunks.jsonl" if t == "MP" else \
              OUT / f"{t.lower()}2021_guideline_chunks.jsonl"
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                       encoding="utf-8")
        nsec = len({r["section_no"] for r in rows})
        print(f"{t:<6}{nsec:>5}{len(rows):>6}"
              f"{sum(1 for r in rows if r['tags']):>6}"
              f"{sum(r['char_len'] for r in rows)//len(rows):>9}   {out.name}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""표지가 박힌 질의를 검색 없이 조항으로 보낸다.

템플릿 query 가운데 B·C 안은 질의에 표지가 들어간다.

    B  "동사파생접미사(XSV)와 동사(VV)의 구분"
    C  "업로드하다의 '하'를 XSV로 분석하는 기준"

표지는 모델이 생각해 낸 말이 아니라 하네스가 채워 넣는 값이다. 그러면 '닮은 조항'을
고를 이유가 없다. 어느 조항 소관인지는 지침이 제목에 적어 두었다 — '동사파생접미사(XSV)'.
표를 만들어 두고 조회하면 된다. 틀릴 구석이 없다.

표지를 하나도 못 찾으면 None 을 돌려준다. 그때는 부르는 쪽이 검색기로 넘어간다
(A 템플릿, 사람이 직접 묻는 경우).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).parent

ROUTE_FILE = {"MP": "mp2019_tag_routes.json",
              "SR": "sr2021_tag_routes.json",
              "DP": "dp2021_tag_routes.json"}

# 표지 문자열이 없을 때 한국어 범주 이름으로 보낼지. 과업마다 다르다.
#
# 템플릿 B 는 '{라벨1}과 {라벨2}의 구분' 이고, 라벨이 '동사파생접미사(XSV)' 처럼
# 표지를 품으면 표지 문자열만으로 충분하다. 그런데 라벨이 한국어 이름만으로 채워질
# 수도 있다('동사파생접미사와 동사의 구분'). 그때 어디로 보낼지가 과업마다 갈린다.
#
#   MP  이름 매칭 실측 12건 발동 · 12건 적중. 검색기는 템플릿 질의에서 58.5%.
#       → 이름으로라도 보내는 편이 낫다.
#   SR  이름 매칭 4건 발동 · 2건 적중. 검색기는 93.9%.
#   DP  이름 매칭 6건 발동 · 1건 적중. 검색기는 91.0%.
#       → 이름으로 보내면 손해다. 검색기에 맡긴다.
#
# 세 과업 모두 켠다. 끈 이유가 사라졌기 때문이다 — 위 실측은 이름 매칭이
# **검색 결과를 지우던** 때의 것이다. 이제 이름으로 맞춘 것은 지우지 않고 앞에 끼운다
# (route() 가 'tag' 와 'name' 을 갈라 돌려주고, 부르는 쪽이 끼워 넣는다).
# 표지 코드 없이 이름만 쓴 질의 335건(template N, tfidf)으로 다시 재니:
#
#        이름 매칭 형태만    세 과업 모두
#   DP      44.2%            82.1%
#   SR      80.0%           100.0%
#   합      77.0%            94.9%
#
# A~E 761건은 99.7% 로 그대로다(E 98.5% 유지, 직통 발동만 31% → 40%). 손해가 없다.
NAME_FALLBACK = {"MP": True, "SR": True, "DP": True}


def category_names(routes: dict) -> dict[str, str]:
    """표지 사전에서 '범주 이름'만 골라 이름 → 표지 표를 만든다.

    사전의 aliases 에는 범주 이름과 형태소 예시가 섞여 있다.

        JKG  관형격조사  ['관형격 조사', '의']          ← '의'는 예시다
        XSV  동사파생접미사 ['동사 파생 접미사', '하다', '되다']

    예시를 이름으로 쓰면 '…의 품사'라는 질의가 관형격조사로 가 버린다(실제로 그랬다).
    예시는 모두 세 글자 이하이거나 괄호·빗금을 쓴다. 네 글자 이상이면서 그런 기호가
    없는 것만 이름으로 본다. 대표 이름(ko)은 길이와 무관하게 쓴다.
    """
    names: dict[str, str] = {}
    for tag, v in routes.items():
        for part in str(v["ko"]).split(","):          # SP 는 ko 가 '쉼표, 가운뎃점, …'
            part = part.strip()
            # 두 글자 이름도 쓴다. 형태 지침의 '동사·수사·어근' 이 두 글자이고,
            # 이름 매칭을 쓰는 과업은 형태뿐이기 때문이다(NAME_FALLBACK).
            # 의미역의 '장소·시간·범위' 같은 일상어 이름이 문제였는데, 그쪽은
            # 이름 매칭 자체를 껐으므로 길이로 막을 필요가 없다.
            if len(part) >= 2:
                names.setdefault(part, tag)
        for a in v.get("aliases") or []:
            a = a.strip()
            if len(a) >= 4 and not set("()/") & set(a):
                names.setdefault(a, tag)
    return names


QUOTED = re.compile(r"['\u2018][^'\u2019]{0,40}['\u2019]|\"[^\"]{0,80}\"")


class TagRouter:
    """표지 → 조항. 읽기만 한다."""

    def __init__(self, routes: dict, names: dict, use_names: bool = False):
        self.routes = routes
        self.use_names = use_names
        # 긴 이름부터 맞춘다. '동사파생접미사'가 '접미사'와 '동사'를 품는다.
        self.names = sorted(names.items(), key=lambda kv: -len(kv[0]))
        tags = sorted(routes, key=len, reverse=True)
        # 표지는 대문자·숫자·붙임표 덩어리다. 앞뒤가 같은 부류면 안 잡는다
        # (NNG 가 NNGX 에, ARG1 이 ARG10 에, ARGM 이 ARGM-LOC 에 걸리지 않게).
        self.tag_re = re.compile(r"(?<![A-Z0-9_-])(" + "|".join(map(re.escape, tags))
                                 + r")(?![A-Z0-9_-])")

    @classmethod
    def load(cls, task="MP", base: Path | None = None, use_names: bool | None = None):
        """use_names 를 켜면 한국어 범주 이름으로도 보낸다. 기본은 끔.

        평가 질의로 확인해 보니 이름 매칭은 과업마다 정확도가 크게 다르다.

            MP  12건 발동 · 12건 적중     '의존명사', '보조용언' 이 곧 조항 제목이다
            SR   4건 발동 ·  2건 적중     '보조용언' 이 ARGM-AUX 로 가는데 정답은 6.5 였다
            DP   6건 발동 ·  1건 적중     '관형어' 가 기능 태그 정의로 가는데 정답은 현상 조항이다

        의미역·구문 지침은 조항 제목이 표지 이름이 아니라 현상 이름이라, 범주 이름이
        본문 곳곳에 일상어로 나온다. 그래서 이름으로 보내면 엉뚱한 데로 간다.
        템플릿 query 는 표지 문자열을 그대로 담으므로 이름 매칭이 없어도 된다.
        표지가 없는 자연어 질의는 검색기가 맡는 편이 낫다.
        """
        base = base or HERE
        name = ROUTE_FILE.get(task)
        if not name:
            return None
        p = base / name
        if not p.exists():
            return None
        routes = json.loads(p.read_text(encoding="utf-8"))
        if use_names is None:
            use_names = NAME_FALLBACK.get(task, False)
        return cls(routes, category_names(routes), use_names=use_names)

    def spans(self, query: str) -> list[tuple[int, str, str]]:
        """(위치, 표지, 어디서 왔나). 어디서: 'tag' 는 표지 문자열, 'name' 은 한국어 이름.

        **코드가 있어도 이름을 본다.** 예전에는 표지 문자열이 하나라도 있으면 이름을
        아예 보지 않았다. 그 바람에 한쪽만 코드를 채운 질의가 통째로 틀렸다 —
        '주어와 목적어(NP_OBJ)의 구분' 이 2.2 만 받고 2.1 을 놓쳤다(실측 M 템플릿 180건
        0.0%, 그런데 같은 질의의 검색은 R@3 97.2% 였다. 직통이 검색을 덮어쓴 것이다).

        섞어 보면 '…의 품사' 가 관형격조사로 가던 오판이 되살아난다. 그래서 **이미 다른
        것이 차지한 글자 자리는 피한다.** 긴 이름부터 자리를 잡으므로 '동사파생접미사'
        안의 '동사' 는 걸리지 않는다.
        """
        out: list[tuple[int, str, str]] = []
        taken: list[tuple[int, int]] = []
        # 따옴표 안의 표지 문자열은 인용된 꼴의 일부다. 표지 요청이 아니다.
        # '‘NP 중이다’ 구문은 어떻게 처리하나요' 가 'NP' 를 표지로 읽고 조항 2.1 을
        # 한 덩어리만 내보냈다(정답 4.3.4). 표지 직통은 검색을 대체하므로 이 오판은
        # 되돌릴 길이 없다. 시험대 1,276건 중 걸리는 것은 그 1건, A~D·M·N 은 0건,
        # 실제 질의 81건도 0건이다. **근거가 한 건뿐인 수정이다** — 고치는 이유는
        # 수치가 아니라, 틀렸을 때 회복 수단이 없는 길이기 때문이다.
        quoted = [(m.start(), m.end()) for m in QUOTED.finditer(query)]
        for m in self.tag_re.finditer(query):
            if any(a < m.start() < b for a, b in quoted):
                continue
            out.append((m.start(), m.group(1), "tag"))
            taken.append((m.start(), m.end()))
        if self.use_names:
            for ko, tag in self.names:          # 긴 이름부터
                start = 0
                while True:
                    i = query.find(ko, start)
                    if i < 0:
                        break
                    j = i + len(ko)
                    start = i + 1
                    if any(i < b and a < j for a, b in taken):
                        continue                # 남이 차지한 자리다
                    out.append((i, tag, "name"))
                    taken.append((i, j))
                    break                       # 한 이름은 한 번만
        return sorted(out)

    def find(self, query: str) -> list[str]:
        """질의에 나온 표지. 나온 순서를 지키고 중복은 뺀다."""
        seen: set[str] = set()
        res: list[str] = []
        for _, t, _ in self.spans(query):
            if t not in seen:
                seen.add(t)
                res.append(t)
        return res

    def route(self, query: str, limit: int = 5):
        """(조항들, 어떻게 맞췄나) — 'tag' 는 표지 문자열만으로, 'name' 은 이름이 섞임.

        왜 가르나. 표지 문자열은 하네스가 채워 넣는 값이라 틀릴 구석이 없어서 검색을
        지워도 된다. 한국어 이름은 조항 제목·본문의 일상어와 겹치므로 지우면 안 된다 —
        형태 과업에서 템플릿 E 질의의 45% 가 이름으로 발동해 검색 결과를 지웠고, 그
        바람에 E 가 R@5 98.3% 인데 맞음 88.3% 로 떨어졌다.

        **이름이 조항을 새로 보탰을 때만 'name' 이다.** 'XSV와 VV의 구분' 처럼 코드가
        양쪽을 다 덮은 질의에서는 이름도 같은 조항을 가리키므로 보태는 것이 없다. 그때
        'name' 으로 돌리면 검색 결과까지 딸려 들어와 근거가 길어진다 — 조항을 5개에서
        2개로 줄이는 것이 어댑터(max_length 1024)에서 가장 큰 실익이었다.
        '주어와 목적어(NP_OBJ)의 구분' 처럼 이름이 새 조항을 들고 올 때만 조심한다.
        """
        # 조항 단위로 본다. 이름이 코드보다 글자 앞에 있는 일이 흔해서
        # ('동사파생접미사(XSV)' — 이름이 0, 코드가 9), 먼저 나온 것만 보면 코드로도
        # 닿는 조항을 이름 몫으로 세게 된다.
        first: dict[str, int] = {}
        by_tag: set[str] = set()
        for pos, t, src in self.spans(query):
            sec = self.routes[t]["section"]
            if sec not in first or pos < first[sec]:
                first[sec] = pos
            if src == "tag":
                by_tag.add(sec)
        if not first:
            return None, None
        got = sorted(first, key=lambda x: first[x])[:limit]
        return got, ("tag" if all(x in by_tag for x in got) else "name")

    def sections(self, query: str, limit: int = 5) -> list[str] | None:
        """질의가 부른 표지의 조항. 표지가 없으면 None."""
        tags = self.find(query)
        if not tags:
            return None
        out: list[str] = []
        for t in tags:
            s = self.routes[t]["section"]
            if s not in out:
                out.append(s)
        return out[:limit] or None

    def explain(self, query: str) -> list[dict]:
        """사람이 로그를 읽을 때를 위한 것. 어느 표지가 어느 조항으로 갔는지."""
        return [{"tag": t, **self.routes[t]} for t in self.find(query)]


def main():
    import argparse
    ap = argparse.ArgumentParser(description="표지 직통표를 질의에 대 본다")
    ap.add_argument("query", nargs="*")
    ap.add_argument("--task", default="MP")
    ap.add_argument("--names", action="store_true", default=None,
                    help="표지가 없을 때 한국어 이름으로도 보낸다. 기본은 과업별 "
                         "NAME_FALLBACK 을 따른다(MP 만 켬)")
    a = ap.parse_args()
    r = TagRouter.load(a.task, use_names=a.names)
    if r is None:
        raise SystemExit(f"{a.task} 직통표가 없습니다. tag_routes.py 를 먼저 돌리십시오")
    qs = a.query or [
        "동사파생접미사(XSV)와 동사(VV)의 구분",
        "업로드하다의 '하'를 XSV로 분석하는 기준",
        "의존명사와 일반명사의 구분",
        "'질질'의 품사 및 형태소 분석",
    ]
    for q in qs:
        hit = r.explain(q)
        print(f"\n{q}")
        if not hit:
            print("   표지 없음 → 검색기로 넘어갑니다")
        for h in hit:
            print(f"   {h['tag']:<9} {h['ko']:<14} → {h['section']:<9}{h['title']}"
                  f"  ({h['subtree_chars']:,}자)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""따옴표 안 어절을 **형태 분석해서** 품사 표지로 조항을 찾는다. 형태 과업 전용.

왜. 템플릿 A("'질질'의 형태 분석 규칙")는 표지가 없다. 예시 직통표를 만들어 봤더니
시험대 A 는 100% 가 됐지만 **실제 질의 88개 어절 중 0개가 걸렸다** — 시험대 A 가
지침의 예시 어절로 만들어졌기 때문에 생긴 허수였다. 주석 모델이 묻는 어절은 자기가
주석하는 말뭉치의 어절이고, 지침의 예시 목록에는 없다.

표지가 질의에 없으면 **어절에서 만들어 낸다.** '질질' → 질질/MAG → MAG 조항.
이건 어절이 지침에 실려 있지 않아도 된다.

고르는 규칙: 한 어절이 여러 형태소로 쪼개지면 조항이 여러 개 나온다. 주석에서
어려운 쪽은 명사가 아니라 **어미·조사·접사·의존명사**다. 그쪽을 앞세운다.

    python morph_route.py "'질질'의 품사 및 형태소 분석"
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).parent
QUOTED = re.compile(r"['\"‘’“”「」『』]([^'\"‘’“”「」『』]{1,14})['\"‘’“”「」『』]")
# 주석에서 다투는 자리를 앞세운다. 작을수록 먼저.
RANK = {"NNB": 0, "XSV": 0, "XSA": 0, "XSN": 0, "XPN": 0, "XR": 0,
        "EP": 1, "EF": 1, "EC": 1, "ETM": 1, "ETN": 1,
        "JKS": 2, "JKC": 2, "JKG": 2, "JKO": 2, "JKB": 2, "JKV": 2, "JKQ": 2,
        "JX": 2, "JC": 2,
        "VX": 1, "VCP": 1, "VCN": 1, "MAJ": 3, "MAG": 3, "MM": 3,
        "NP": 3, "NR": 3, "SN": 4, "SL": 4, "SH": 4, "NNP": 4, "NNG": 5, "VV": 5,
        "VA": 5}
_kiwi = None


def kiwi():
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi()
    return _kiwi


class MorphRouter:
    def __init__(self, routes: dict):
        self.routes = routes

    @classmethod
    def load(cls, task="MP", base: Path | None = None):
        if task != "MP":            # 구문·의미역 표지는 어절에서 만들어 낼 수 없다
            return None
        p = (base or HERE) / "mp2019_tag_routes.json"
        if not p.exists():
            return None
        return cls(json.loads(p.read_text(encoding="utf-8")))

    def tags(self, query: str) -> list[str]:
        out: list[tuple[int, int, str]] = []
        for i, m in enumerate(QUOTED.finditer(query)):
            w = m.group(1).strip()
            if not w or w.isascii():
                continue
            try:
                toks = kiwi().tokenize(w)
            except Exception:
                return []
            for t in toks:
                if t.tag in self.routes:
                    out.append((RANK.get(t.tag, 6), i, t.tag))
        seen, res = set(), []
        for _, _, t in sorted(out):
            if t not in seen:
                seen.add(t)
                res.append(t)
        return res

    def sections(self, query: str, limit: int = 3) -> list[str] | None:
        got: list[str] = []
        for t in self.tags(query):
            s = self.routes[t]["section"]
            if s not in got:
                got.append(s)
        return got[:limit] or None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="*")
    a = ap.parse_args()
    r = MorphRouter.load("MP")
    for q in a.query or ["'질질'의 품사 및 형태소 분석",
                         "접미사 '-씨'의 성격과 기능",
                         "'산업이던'에서 '이던'의 관형사형 어미 기능"]:
        print(f"\n{q}")
        for t in r.tags(q):
            v = r.routes[t]
            print(f"   {t:<6}{v['ko']:<16} → {v['section']:<10}{v['title']}")


if __name__ == "__main__":
    main()

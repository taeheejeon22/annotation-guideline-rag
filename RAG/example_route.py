#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""지침에 예시로 실린 어절을 검색 없이 조항으로 보낸다. 표지 직통표의 짝.

왜 필요한가. 템플릿 A("'질질'의 형태 분석 규칙")는 표지가 없어 직통표가 닿지 않고
검색기로 내려간다. 그런데 **검색으로 풀 문제가 아니다.** A 의 정답은 '그 어절이 예시로
실린 조항'이고, 예시 목록은 세어 둘 수 있는 것이다. 찾기가 아니라 조회다.

    tfidf 기준 A 템플릿 맞음 49.3% (세 과업 136건) ← 시험대의 바닥

조심할 것 둘.

  (1) **흔한 어절은 여러 조항에 실린다.** '하다' 같은 것을 다 보내면 잡음이다.
      조항이 MAXSEC 개를 넘으면 표에서 뺀다.
  (2) **지침에 없는 어절은 이 표로 답할 수 없다.** 그때 표는 잠잠하고 검색기로 간다.
      시험대 A 는 지침에 실린 어절로만 만들어졌으므로 이 표의 성적은 **천장**이다.
      실제 질의에서 몇 할이 표에 걸리는지는 따로 재야 한다(--coverage).

    python example_route.py --build          # {mp2019,dp2021,sr2021}_example_routes.json
    python example_route.py '질질' --task MP
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
STEM = {"MP": "mp2019", "DP": "dp2021", "SR": "sr2021"}
MAXSEC = 3          # 이보다 많은 조항에 실린 어절은 변별력이 없다

# MP: '[예시] 백척간두(百尺竿頭)      [백척간두/NNG]'
MP_COL = re.compile(r"\[예시\]\s*(\S+)\s{2,}\[")
# MP: 표 안의 '어절 | [분석/TAG]' 꼴
MP_ROW = re.compile(r"^\s*\|?\s*([^|\s]{2,14})\s*\|\s*\[", re.M)
# DP·SR: 본문 안의 '어절(라벨)' 주석
INLINE = re.compile(r"([가-힣][가-힣A-Za-z0-9·’‘]*)\((?:ARG[A-Z0-9\-]*|[A-Z]{2,3}(?:_[A-Z]{3})?)\)")
JUNK = re.compile(r"[<>/\[\]{}=]")
# 질의에서 따옴표로 묶인 말
QUOTED = re.compile(r"['\"‘’“”「」『』]([^'\"‘’“”「」『』]{1,14})['\"‘’“”「」『』]")


def category_words(routes) -> set[str]:
    out = set()
    for v in routes.values():
        out.add(str(v.get("ko", "")))
        out.update(v.get("aliases") or [])
    return {w.replace(" ", "") for w in out if w}


def build(task: str) -> dict:
    stem = STEM[task]
    chunks = [json.loads(l) for l in
              (HERE / f"{stem}_guideline_chunks_enriched_norm.jsonl")
              .read_text(encoding="utf-8").splitlines() if l.strip()]
    routes = json.loads((HERE / f"{stem}_tag_routes.json").read_text(encoding="utf-8"))
    bad = category_words(routes)
    secs = defaultdict(str)
    for c in chunks:
        secs[c["section_no"]] += c["text"]

    idx: dict[str, set[str]] = defaultdict(set)
    for sec, text in secs.items():
        toks = set()
        if task == "MP":
            toks |= {t.rstrip(",.·") for t in MP_COL.findall(text)}
            toks |= {t.rstrip(",.·") for t in MP_ROW.findall(text)}
        toks |= set(INLINE.findall(text))
        for t in toks:
            if (2 <= len(t) <= 14 and not JUNK.search(t) and not t.isascii()
                    and t.replace(" ", "") not in bad):
                idx[t].add(sec)
    # 변별력 없는 어절을 뺀다
    out = {w: sorted(s) for w, s in idx.items() if len(s) <= MAXSEC}
    dropped = len(idx) - len(out)
    print(f"{task}: 어절 {len(out):,}개 → 조항  (여러 조항에 걸려 뺀 것 {dropped}개)")
    return out


class ExampleRouter:
    """예시 어절 → 조항. 읽기만 한다."""

    def __init__(self, idx: dict):
        self.idx = idx

    @classmethod
    def load(cls, task="MP", base: Path | None = None):
        p = (base or HERE) / f"{STEM.get(task, '')}_example_routes.json"
        if not STEM.get(task) or not p.exists():
            return None
        return cls(json.loads(p.read_text(encoding="utf-8")))

    def find(self, query: str) -> list[tuple[str, list[str]]]:
        """질의의 **따옴표 안** 말만 본다. 따옴표 없는 말까지 보면 조항 제목의
        일상어가 걸려 엉뚱한 데로 간다."""
        out = []
        for m in QUOTED.finditer(query):
            w = m.group(1).strip()
            for cand in (w, w.rstrip("은는이가을를의에서도만")):
                if cand in self.idx:
                    out.append((cand, self.idx[cand]))
                    break
        return out

    def sections(self, query: str, limit: int = 5) -> list[str] | None:
        got: list[str] = []
        for _, ss in self.find(query):
            for s in ss:
                if s not in got:
                    got.append(s)
        return got[:limit] or None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="*")
    ap.add_argument("--task", default="MP")
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.build:
        for t, stem in STEM.items():
            idx = build(t)
            (HERE / f"{stem}_example_routes.json").write_text(
                json.dumps(idx, ensure_ascii=False, indent=0), encoding="utf-8")
        return
    r = ExampleRouter.load(a.task)
    for q in a.query or ["'질질'의 형태 분석 규칙"]:
        print(f"\n{q}\n   {r.find(q) if r else '표 없음'}")


if __name__ == "__main__":
    main()

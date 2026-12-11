#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""질의에 인용된 어절을 우리말샘에 대 보고 그 사실을 근거로 돌려준다.

왜. (구) 2019 형태 지침은 1.3 분석원칙이 "본분석은 <우리말샘>의 표제어를 기준으로 한다"
이고, 133조항 중 34개가 등재 여부를 요구한다(언급 122회). 조항 원문을 아무리 많이
넣어도 '이 말이 우리말샘에 있나'는 답이 안 나온다. 의미역 논항 구조 조회표와 같은
자리다 — 지침이 규정은 적어 두었으나 데이터를 안 갖고 있다. 구문 3조항 · 의미역 4조항.

지침이 묻는 네 가지를 돌려준다.

    등재 여부      1.3 · 3.1.1.1
    등재 품사      3.1.1.4.1 '원'은 의존명사로만 올라 있나 · 3.2.2 · 3.2.3.1 보조용언 후보
    단어 / 구      3.1.1.3.1~2 한 단어로 등재인가 구로 등재인가
    형태소 경계    3.6.2 '내려받-기' 의 '-' 위치

**못 찾은 것도 답이다.** 예시 직통표는 안 걸리면 침묵했지만(실제 질의 0/88) 이쪽은
'박보람'이 없다는 것이 3.1.1.2(인명) 소관이라는 신호다. 실제 질의 81건에서 어절
89개 중 84개(94.4%)가 걸렸고 질의 단위로 64/81(79.0%) 발동했다.

    from urimal_lookup import UrimalLookup
    lk = UrimalLookup.load()
    print(lk.render(lk.answer("'질질'의 품사 및 형태소 분석")))
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent
DB = HERE / "urimal_index.db"
QUOTED = re.compile(r"['\"‘’“”「」『』]([^'\"‘’“”「」『』]{1,20})['\"‘’“”「」『』]")
VERB = {"VV", "VA", "VX", "VCP", "VCN"}
MAXW = 5          # 한 질의에서 대 볼 어절 수. 근거가 길어지면 손해다.
_kiwi = None


def kiwi():
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi()
    return _kiwi


NOMINAL = {"NNG", "NNP", "NNB", "NP", "NR", "SL", "SH", "SN", "XR"}
ADV = {"MAG", "MAJ", "MM", "IC"}


def candidates(word: str) -> list[tuple[str, str]]:
    """사전에 대 볼 꼴. (문자열, 어떻게 얻었나).

    **어절에 없는 문자열은 만들지 않는다.** 처음에는 어미·조사가 아닌 형태소를 죄다
    이어 붙였는데, Kiwi 가 '이던' 을 이/NP + 이/VCP + 던/EC 로 읽는 탓에 '이이' 가
    만들어져 "'이던' 은 대명사" 라고 답했다. 지정사(VCP)는 체언에 붙은 별개의 서술어다.

    규칙은 둘뿐이다.
      · 앞머리의 체언·부사 덩어리   '산업이던' → '산업' · '셈이기' → '셈'   (어절의 앞토막)
      · 앞머리가 용언이면 기본형     '없어' → '없다'                      (어절에 없는 꼴이나
                                                                      용언은 기본형으로 등재)
    그 밖에는 만들지 않는다. 만든 것이 어절의 앞토막도 아니고 용언 기본형도 아니면 버린다.
    """
    out = [(word, "그대로")]
    try:
        toks = kiwi().tokenize(word)
    except Exception:
        return out
    if not toks:
        return out
    run = []
    for t in toks:
        if t.tag in NOMINAL or t.tag in ADV:
            run.append(t.form)
        else:
            break
    if run:
        stem = "".join(run)
        if stem != word and word.startswith(stem):      # 앞토막이어야 한다
            out.append((stem, f"어절의 앞토막 '{stem}'"))
    elif toks[0].tag in VERB:
        out.append((toks[0].form + "다", f"용언 기본형 '{toks[0].form}다'"))
    return out


def analysis(word: str) -> str:
    try:
        return " + ".join(f"{t.form}/{t.tag}" for t in kiwi().tokenize(word))
    except Exception:
        return ""


@dataclass
class UrimalLookup:
    con: object = None

    @classmethod
    def load(cls, db: Path | str = DB):
        db = Path(db)
        if not db.exists():
            return None
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, check_same_thread=False)
        return cls(con=con)

    def look(self, word: str) -> dict:
        """한 어절. 못 찾아도 돌려준다 — 없다는 것도 지침이 쓰는 사실이다."""
        for cand, how in candidates(word):
            row = self.con.execute(
                "SELECT k,f,p,u,t,n,g FROM w WHERE k=?", (cand,)).fetchone()
            if row:
                k, f, p, u, t, n, g = row
                return {"word": word, "found": True, "key": k, "how": how,
                        "forms": f.split("|") if f else [], "pos": p.split("|") if p else [],
                        "unit": u.split("|") if u else [], "kind": t.split("|") if t else [],
                        "n": n, "g": g,
                        # 어절 그대로가 아니면 형태 분석을 함께 보인다. 무엇을 찾은
                        # 것인지 주석 모델이 판단할 수 있어야 한다.
                        "parse": "" if how == "그대로" else analysis(word)}
        return {"word": word, "found": False, "how": "없음", "parse": analysis(word)}

    def answer(self, query: str) -> list[dict]:
        words, seen = [], set()
        for m in QUOTED.finditer(query):
            w = m.group(1).strip()
            if w and w not in seen and not w.isascii():
                seen.add(w)
                words.append(w)
        return [self.look(w) for w in words[:MAXW]]

    def render(self, rows: list[dict]) -> str:
        if not rows:
            return ""
        L = ["[우리말샘 조회] 지침 1.3 — 본분석은 <우리말샘>의 표제어를 기준으로 한다"]
        for r in rows:
            if not r["found"]:
                L.append(f"  '{r['word']}'  →  표제어로 등재되지 않았습니다"
                         + (f"   [{r['parse']}]" if r.get("parse") else ""))
                continue
            unit = "/".join(r["unit"]) or "?"
            bits = [f"품사 {', '.join(r['pos']) or '없음(구·관용구)'}", f"{unit}"]
            if r["kind"]:
                bits.append("/".join(r["kind"]))
            if r["g"] == 0:
                bits.append("**일반어 뜻풀이 없음 — 방언·북한어·옛말로만 등재**")
            else:
                bits.append(f"뜻풀이 {r['n']}개(일반어 {r['g']})")
            # 앞토막으로 바꿔 찾았는데 품사가 여러 가지면 가려 주는 바가 없다.
            # '이던' → '이' 가 품사 10가지로 올라 있는 식이다. 길게 늘어놓으면
            # 쓸모 없는 글이 근거를 차지하므로 변별력이 없다고 적고 넘어간다.
            if r["how"] != "그대로" and len(r["pos"]) >= 5:
                L.append(f"  '{r['word']}' 의 {r['how']}  →  등재됨 "
                         f"(품사 {len(r['pos'])}가지 · **변별력 없음**)")
                if r.get("parse"):
                    L.append(f"       어절 분석 {r['parse']}")
                continue
            head = (f"  '{r['word']}'  →  등재됨 · " if r["how"] == "그대로"
                    else f"  '{r['word']}' 의 {r['how']}  →  등재됨 · ")
            L.append(head + " · ".join(bits))
            if r.get("parse"):
                L.append(f"       어절 분석 {r['parse']}")
            if r["forms"]:
                L.append(f"       표제어 표기 {', '.join(r['forms'])}"
                         "   (- 는 형태소 경계, ^ 는 어절 경계)")
        L.append("")
        L.append("근거의 성격: 우리말샘 2026-10-04 전체 내려받기에서 뽑은 **사전 사실**입니다"
                 "(표제어 998,476개). 지침 조항이 아니므로 판단은 지침을 따르십시오.")
        return "\n".join(L)


if __name__ == "__main__":
    import sys
    lk = UrimalLookup.load()
    if lk is None:
        raise SystemExit(f"{DB.name} 이 없습니다. build_urimal_index.py 를 먼저 돌리십시오")
    qs = sys.argv[1:] or ["'질질'의 품사 및 형태소 분석",
                          "'산업이던'에서 '이던'의 관형사형 어미 기능",
                          "'박보람'과 'm²'의 분석",
                          "'원'의 의존명사 여부"]
    for q in qs:
        print(f"\n질의: {q}")
        print(lk.render(lk.answer(q)))

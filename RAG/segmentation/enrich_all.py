#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
층위별 청크에 표지 사전을 붙여 한국어 질의로도 검색되게 한다.

MP에서 검증된 규칙을 그대로 적용한다:
  주제 태그(제목·breadcrumb에 등장하거나 본문에 3회 이상)에만 한국어 명칭과
  별칭을 붙인다. 언급된 태그 전부에 별칭을 붙이면 흔한 표지의 별칭이 모든
  청크로 번져 검색이 오히려 나빠진다(MP 실측: Top-3 8/10 -> 6/10).

    python enrich_all.py --task DP,SR
"""
from __future__ import annotations
import argparse, json, os, re
from pathlib import Path

def _dir(kind: str) -> Path:
    """평평한 작업 폴더와 패키지 배포 구조 양쪽에서 데이터 위치를 찾는다.

    kind: "chunks" (지침 청크 jsonl) 또는 "tagsets" (표지 사전 json).
    GUIDELINE_CHATBOT_DATA 가 있으면 청크는 거기를, 표지 사전은 그 옆 tagsets 를 본다.
    """
    env = os.environ.get("GUIDELINE_CHATBOT_DATA")
    if env:
        p = Path(env)
        return p if kind == "chunks" else p.parent / "tagsets"
    here = Path(__file__).resolve().parent
    for cand in (here.parent / "data" / kind, here):      # 패키지 -> 평평한 폴더
        if cand.is_dir():
            return cand
    return here

TASK_NAMES = {"MP": "형태 분석", "DP": "구문 분석", "SR": "의미역 분석",
              "EL": "개체 분석"}

# 판본 -> 과업 -> (표지 사전, 청크 파일)
# 2019/2021 판본은 (구) 최종보고서에서 뽑은 것이다. 층위마다 사업 연도가 달라
# 판본 이름을 'old' 로 묶고 파일 이름에만 실제 연도를 남긴다.
EDITIONS = {
    "2025": {
        "MP": ("mp_tagset.json", "mp_guideline_chunks.jsonl"),
        "DP": ("dp_tagset.json", "dp_guideline_chunks.jsonl"),
        "SR": ("sr_tagset.json", "sr_guideline_chunks.jsonl"),
    },
    "old": {
        "MP": ("mp2019_tagset.json", "mp2019_guideline_chunks.jsonl"),
        "DP": ("dp2021_tagset.json", "dp2021_guideline_chunks.jsonl"),
        "SR": ("sr2021_tagset.json", "sr2021_guideline_chunks.jsonl"),
        "EL": ("el2022_tagset.json", "el2022_guideline_chunks.jsonl"),
    },
}
TAGSETS = EDITIONS["2025"]        # enrich() 가 참조한다. main() 에서 판본에 맞게 바꾼다.

def load_dict(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for key in ("tags", "combinations", "removed_in_2025"):
        for t in d.get(key, []):
            out[t["tag"]] = t
    return out

def lead_sentence(c: dict, task_name: str, names: list[str],
                  n_tags: int = 0, threshold: int = 10**9) -> str:
    """표 중심 조항에 자연어 요약 한 줄을 만든다.

    ── 실패한 시도다. 기본값으로 쓰지 않는다 (--with-lead로만 재현). ──

    가설: 표지 집합·용어 정의 절은 본문이 거의 표라서 임베딩이 자연어 질문과
    맞춰 볼 산문이 없다. 그래서 요약 문장을 붙이면 '목록을 달라'·'뜻이 뭐냐'
    유형 질의의 검색이 나아질 것이다.

    결과(bge-m3, dev 90개, hybrid):
        요약문 포함   R@1 0.711  R@3 0.867  MRR 0.804   실패 12건
        요약문 제외   R@1 0.778  R@3 0.911  MRR 0.844   실패  8건
    겨냥한 유형('용어' 0/1, '표지 집합' 1/3)은 전혀 나아지지 않았고 전체가
    나빠졌다. 같은 문구가 32개 청크에 들어가면서 그 청크들끼리 서로 비슷해져
    변별력이 준 것으로 보인다. 별칭을 남발했을 때와 같은 실패다.
    """
    title = c["title"]
    # 표가 많다는 것만으로는 붙이지 않는다. DP는 의존 관계 도표 때문에 대부분의
    # 절이 표 중심이라, 일반 문구를 전부에 붙이면 변별력이 사라진다(별칭 남발과 같은 실패).
    if re.search(r"집합|목록|일람", title) or n_tags >= threshold:
        # 제목에 '집합'이 없어도 표지를 몰아서 나열하는 절이 있다
        # (예: 의미역 지침 3.1 '필수 의미역'은 본문에 <필수 의미역 표지 집합> 표를 담는다).
        # 기준을 고정 개수로 두면 층위마다 표지 밀도가 달라 DP처럼 대부분의 절이 걸린다.
        # 그래서 해당 과업 청크들의 상위 10% 분위수로 자동 보정한다.
        kind = "전체 목록과 각 표지의 의미·예시를 표로 제시한다"
    elif re.search(r"정의", title):
        kind = "이 지침에서 쓰는 용어와 개념의 뜻을 정의한다"
    else:
        return ""

    path = " ".join(c["breadcrumb"][:-1]) if len(c["breadcrumb"]) > 1 else ""
    bits = [f"{task_name} 지침 {path} '{title}' 조항이다.".replace("  ", " ")]
    if names:
        bits.append("다루는 표지: " + ", ".join(names) + ".")
    bits.append(kind + ".")
    return " ".join(bits)


def enrich(task: str, with_lead: bool = False) -> dict:
    tspath, cpath = TAGSETS[task]
    DIC = load_dict(_dir("tagsets") / tspath)
    src = _dir("chunks") / cpath
    rows, n_primary, n_alias = [], 0, 0

    raw = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    counts = sorted(len([t for t in (c.get("tags") or []) if t in DIC]) for c in raw)
    p90 = counts[int(len(counts) * 0.9)] if counts else 0
    threshold = max(8, p90)

    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        c = json.loads(line)
        head = c["title"] + " " + " ".join(c["breadcrumb"])
        cand = c.get("tags") or c.get("pos_tags") or []

        primary, mentioned = [], []
        for t in cand:
            if t not in DIC: continue
            pat = r"(?<![A-Za-z\-])" + re.escape(t) + r"(?![A-Za-z\-])"
            (primary if re.search(pat, head) else mentioned).append(t)
        if not primary:
            primary = [t for t in mentioned
                       if len(re.findall(r"(?<![A-Za-z\-])" + re.escape(t) + r"(?![A-Za-z\-])",
                                         c["text"])) >= 3]
            mentioned = [t for t in mentioned if t not in primary]

        names = [f"{t} {DIC[t].get('ko','')}".strip() for t in primary]
        alias = sorted({a for t in primary for a in DIC[t].get("aliases", []) if a})
        kinds = sorted({DIC[t].get("kind") or DIC[t].get("category") for t in primary
                        if DIC[t].get("kind") or DIC[t].get("category")})

        c["primary_tags"], c["mentioned_tags"] = primary, mentioned
        c["tag_names"], c["tag_kinds"], c["tag_aliases"] = names, kinds, alias
        n_tags = len([t for t in (c.get("tags") or []) if t in DIC])
        lead = lead_sentence(c, TASK_NAMES.get(task, task), names or
                             [f"{t} {DIC[t].get('ko','')}".strip() for t in (c.get("tags") or [])
                              if t in DIC][:20], n_tags, threshold)
        c["lead"] = lead          # 기록용으로만 남긴다. 기본 색인에는 넣지 않는다.
        c["search_text"] = "\n".join(filter(None, [
            " > ".join(c["breadcrumb"]), lead if with_lead else "",
            " ".join(names), " ".join(alias), c["text"]]))
        n_primary += len(primary); n_alias += len(alias)
        rows.append(c)

    out = _dir("chunks") / cpath.replace("_chunks.jsonl", "_chunks_enriched.jsonl")
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    n = len(rows)
    return {"task": task, "chunks": n, "tagged": sum(1 for r in rows if r["tag_names"]),
            "avg_primary": n_primary / n, "avg_alias": n_alias / n,
            "lead": sum(1 for r in rows if r.get("lead")), "out": out.name}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="MP,DP,SR")
    ap.add_argument("--edition", default="2025", choices=list(EDITIONS),
                    help="2025 = 2025년 결과보고서 붙임, old = (구) 최종보고서 2019·2021")
    ap.add_argument("--with-lead", action="store_true",
                    help="목록 조항 요약문을 색인에 포함 (실패한 시도의 재현용)")
    a = ap.parse_args()
    global TAGSETS
    TAGSETS = EDITIONS[a.edition]
    rs = [enrich(t.strip().upper(), a.with_lead) for t in a.task.split(",")]
    print(f"{'과업':<6}{'청크':>6}{'표지부착':>9}{'요약문*':>8}{'주제태그':>9}{'별칭':>7}   산출물")
    print("-" * 82)
    for r in rs:
        print(f"{r['task']:<6}{r['chunks']:>6}{r['tagged']:>9}{r['lead']:>8}"
              f"{r['avg_primary']:>9.1f}{r['avg_alias']:>7.1f}   {r['out']}")
    print("\n* 요약문은 생성만 하고 색인에는 넣지 않습니다(실측에서 성능을 떨어뜨림). "
          "--with-lead 로 재현할 수 있습니다.")

if __name__ == "__main__":
    main()

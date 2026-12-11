#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""수정용 md 에서 청크를 처음부터 다시 만든다. dump_authoring_md.py 의 반대편이다.

조항 번호·제목·본문·깊이·경로를 md 만 보고 새로 만들고, 표지 부착은
enrich_all.enrich() 를 그대로 불러서 한다 — 색인 글을 만드는 규칙이 두 군데로
갈라지면 측정값을 믿을 수 없게 된다.

원본(_norm)은 건드리지 않는다. 산출물은 '_rev' 판본으로 따로 쓴다.

    python build_chunks_from_md.py --task SR --dry-run
    python build_chunks_from_md.py --task SR
    python build_chunks_from_md.py --task SR --verify   # 처음 상태를 되살리는지 본다
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).parent

SPEC = {
    "MP": ("형태 분석", "mp2019"),
    "DP": ("구문 분석", "dp2021"),
    "SR": ("의미역 분석", "sr2021"),
    "EL": ("개체 분석", "el2022"),
}

HEADING = re.compile(r"^#{1,6}\s+(\d+(?:\.\d+)*)\s+(\S.*?)\s*$")
COMMENT = re.compile(r"<!--.*?-->", re.S)
FENCE = re.compile(r"^```.*$")


def key(sec: str):
    return [int(x) for x in sec.split(".")]


def parse(path: Path) -> list[dict]:
    """md → [{"section_no","title","text"}]. 번호순으로 돌려준다."""
    text = COMMENT.sub("", path.read_text(encoding="utf-8"))
    out: list[dict] = []
    cur = None
    for ln, line in enumerate(text.splitlines(), 1):
        m = HEADING.match(line)
        if m:
            cur = {"section_no": m.group(1), "title": m.group(2), "lines": [], "ln": ln}
            out.append(cur)
            continue
        if cur is None:
            continue                      # 첫 제목 줄 앞의 머리말은 버린다
        if FENCE.match(line):
            continue                      # 울타리를 쓰셨으면 걷어낸다
        cur["lines"].append(line)

    if not out:
        raise SystemExit(f"{path.name}: 조항 제목 줄('## 1.2 제목')을 하나도 못 찾았습니다")

    seen: dict[str, int] = {}
    for c in out:
        if c["section_no"] in seen:
            raise SystemExit(f"{path.name} {c['ln']}행: 번호 {c['section_no']} 가 "
                             f"{seen[c['section_no']]}행에서 이미 쓰였습니다")
        seen[c["section_no"]] = c["ln"]
        c["text"] = "\n".join(c["lines"]).strip("\n")
        del c["lines"], c["ln"]

    out.sort(key=lambda c: key(c["section_no"]))
    return out


def check_tree(secs: list[dict]) -> list[str]:
    """부모 없는 조항을 찾는다. **알림일 뿐 막지 않는다.**

    처음에는 거부했다. 경로(breadcrumb)를 상위 조항 제목으로 만들기 때문에 상위가
    없으면 못 만든다고 보았다. 그런데 **원본 지침이 그렇게 매겨져 있다** — 형태 지침에
    3.2.4.1.1~4 가 있는데 3.2.4.1 이 없다. 원래 빌더(build_old_chunks.py)는 depth 별
    trail 을 들고 다녀서 빈 단계를 그냥 넘겼다. 내 빌더만 더 깐깐해서, 고칠 수 없는
    것을 고치라고 사람에게 돌려주고 있었다. 있는 상위만으로 경로를 만든다.
    """
    have = {c["section_no"] for c in secs}
    bad = []
    for c in secs:
        parts = c["section_no"].split(".")
        for i in range(1, len(parts)):
            parent = ".".join(parts[:i])
            if parent not in have:
                bad.append(f"{c['section_no']} 의 상위 {parent} 가 없습니다")
    return bad


def split_text(text: str, cap: int, by_line: bool = False) -> list[str]:
    """조항 본문을 cap 자 토막으로 자른다.

    기본은 **글자 수로** 자른다. 옛 측정값을 재현해야 하므로 형태·구문·의미역의
    자르는 자리를 바꾸지 않는다.

    by_line=True 면 **줄 경계에서만** 자른다. 글자로 자르면 토막이 문장 중간에서
    시작한다 — 조항 3.2.1 의 3번째 토막이 " 않으나, '축구 선수'…" 로 시작했다.
    L1 에서는 이 본문이 곧 주석 모델에게 가는 글이므로 그대로 둘 수 없다.
    한 줄이 cap 보다 길면 그 줄만 어쩔 수 없이 글자로 자른다(표가 그렇다).
    """
    if not by_line:
        return [text[k:k + cap] for k in range(0, max(len(text), 1), cap)] or [""]
    out: list[str] = []
    cur: list[str] = []
    n = 0
    for ln in text.split("\n"):
        if len(ln) > cap:
            if cur:
                out.append("\n".join(cur)); cur, n = [], 0
            out += [ln[k:k + cap] for k in range(0, len(ln), cap)]
            continue
        add = len(ln) + (1 if cur else 0)
        if cur and n + add > cap:
            out.append("\n".join(cur)); cur, n = [], 0
            add = len(ln)
        cur.append(ln); n += add
    if cur:
        out.append("\n".join(cur))
    return out or [""]


def make_raw(task: str, secs: list[dict], tagset: dict) -> list[dict]:
    """조항 → 청크. **긴 조항은 build_old_chunks 와 같은 길이로 쪼갠다.**

    쪼개는 것을 빼먹었다가 세 가지가 어긋났다.
      · 검색 단위가 굵어졌다 — 형태 145청크 → 132청크(쪼개진 23개가 사라졌다).
        긴 조항 하나를 통째로 임베딩하면 벡터가 묽어져 bge-m3 검색이 떨어진다
        (형태 C 템플릿 R@3 100% → 91.7%, N R@5 98.3% → 93.3%).
      · 가장 긴 청크가 1,909자 → 4,249자가 되어 Ollama 문맥(4096)을 넘겼다.
      · 측정값을 옛 수치와 견줄 수 없게 됐다.

    표지는 **조항 전체 글**에서 뽑아 모든 토막에 같이 붙인다(저쪽과 같다).
    """
    import build_old_chunks as boc
    name, stem = SPEC[task]
    titles = {c["section_no"]: c["title"] for c in secs}
    rows = []
    for i, c in enumerate(secs):
        sec, parts_no = c["section_no"], c["section_no"].split(".")
        # 있는 상위만 모은다. 빠진 단계는 건너뛴다 (원본 지침의 번호가 그렇다).
        crumb = [f"{'.'.join(parts_no[:j+1])} {titles['.'.join(parts_no[:j+1])]}"
                 for j in range(len(parts_no)) if '.'.join(parts_no[:j+1]) in titles]
        # 표지 뽑는 식을 build_old_chunks 에서 **가져다 쓴다**. 베껴 쓰면 갈라진다 —
        # 실제로 갈라졌다. 저쪽은 \b...\b 로 **본문에서만** 뽑는데, \b 는 '_' 를 글자로
        # 보므로 'NP_SBJ' 안의 'SBJ' 가 걸리지 않는다.
        # 개체명(EL)은 조항 제목이 표지 그 자체다(예 '6.1.1 PS_NAME'). 본문만 보면
        # 소분류 조항 143개가 자기 표지를 못 들고, enrich() 가 primary_tags 를 비운다.
        # 그래서 EL 에서만 제목을 함께 본다. 다른 과업의 왕복 검증은 건드리지 않는다.
        tag_src = c["text"] if task != "EL" else c["title"] + "\n" + c["text"]
        tags = sorted(set(re.findall(rf"\b(?:{boc.TAG_RE[task]})\b", tag_src)))
        tags = sorted((t for t in tags if t in tagset), key=lambda t: (-len(t), t))
        text = c["text"]
        # 개체(EL)만 줄 경계에서 자른다. 다른 과업은 옛 자리를 그대로 둔다.
        pieces = split_text(text, boc.MAX_CHARS, by_line=(task == "EL"))
        for pi, piece in enumerate(pieces, 1):
            rows.append({
                "id": f"{stem}_rev_{i:04d}" + (f"-{pi}" if len(pieces) > 1 else ""),
                "task": task, "task_name": name, "edition": "old_rev",
                "source": f"{stem}_rev", "section_no": sec, "native_no": sec,
                "orig_section_no": sec,
                "title": c["title"], "breadcrumb": crumb, "depth": len(parts_no),
                "report_pages": None, "part": pi, "n_parts": len(pieces),
                "text": piece, "char_len": len(piece), "tags": tags,
                "has_table": bool(re.search(r"\S\s{3,}\S", piece)),
                "examples": re.findall(r"\[(?:예시|참고)\][^\n]*", piece),
                "n_examples": len(re.findall(r"\[(?:예시|참고)\]", piece)),
            })
    return rows


def enrich(task: str, raw_name: str) -> Path:
    """enrich_all 의 enrich() 를 그대로 쓴다. 규칙을 베껴 쓰면 반드시 갈라진다."""
    import enrich_all
    stem = SPEC[task][1]
    enrich_all.TAGSETS = {task: (f"{stem}_tagset.json", raw_name)}
    r = enrich_all.enrich(task)
    return HERE / r["out"]


def load_tagset(task: str) -> dict:
    d = json.loads((HERE / f"{SPEC[task][1]}_tagset.json").read_text(encoding="utf-8"))
    out = {}
    for k in ("tags", "combinations", "removed_in_2025"):
        for t in d.get(k, []):
            out[t["tag"]] = t
    return out


def verify(task: str, new_path: Path) -> None:
    """처음 상태를 되살리는지 본다. 고치기 전에 형식을 믿을 수 있는지 확인하는 단계다."""
    stem = SPEC[task][1]
    old = [json.loads(l) for l in (HERE / f"{stem}_guideline_chunks_enriched_norm.jsonl")
           .read_text(encoding="utf-8").splitlines() if l.strip()]
    new = [json.loads(l) for l in new_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    om: dict[str, dict] = {}
    for c in old:
        o = om.setdefault(c["section_no"], {"text": "", "primary": set(), "alias": set()})
        o["text"] += c["text"]
        o["primary"].update(c["primary_tags"])
        o["alias"].update(c["tag_aliases"])
    nm = {c["section_no"]: c for c in new}

    print(f"\n[검증] 조항 {len(om)} → {len(nm)}")
    bad = 0
    for sec in sorted(om, key=key):
        if sec not in nm:
            print(f"   사라짐 {sec}"); bad += 1; continue
        n = nm[sec]
        if n["text"].strip() != om[sec]["text"].strip():
            a, b = len(om[sec]["text"]), len(n["text"])
            print(f"   본문 다름 {sec}: {a:,} → {b:,}자"); bad += 1
        if set(n["primary_tags"]) != om[sec]["primary"]:
            print(f"   주제표지 다름 {sec}: {sorted(om[sec]['primary'])} → {n['primary_tags']}")
            bad += 1
        if set(n["tag_aliases"]) != om[sec]["alias"]:
            print(f"   별칭 다름 {sec}: {len(om[sec]['alias'])} → {len(n['tag_aliases'])}개")
            bad += 1
    for sec in sorted(set(nm) - set(om), key=key):
        print(f"   새로 생김 {sec} {nm[sec]['title']}")
        bad += 1
    print("   다른 곳 없음 — 왕복이 됩니다" if not bad else f"   어긋난 곳 {bad}군데")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="SR", choices=list(SPEC))
    ap.add_argument("--md", default=None, help="기본값은 지침원본_{과업}.md")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true", help="처음 상태를 되살리는지 본다")
    ap.add_argument("--promote", action="store_true",
                    help="만든 청크를 _norm 자리에 올린다 (챗봇이 실제로 읽는 자리). "
                         "먼저 _pre_edit 로 백업하고, 쪽수는 옛 청크에서 물려받는다")
    a = ap.parse_args()

    name, stem = SPEC[a.task]
    md = Path(a.md) if a.md else HERE / f"지침원본_{name.replace(' ', '')}.md"
    if not md.exists():
        raise SystemExit(f"{md.name} 이 없습니다. dump_authoring_md.py --task {a.task} 먼저")

    secs = parse(md)
    if bad := check_tree(secs):
        print(f"알림: 상위 조항이 없는 번호가 {len(bad)}개 있습니다 "
              f"(원본 지침의 번호입니다. 있는 상위만으로 경로를 만듭니다)")
        for m in bad[:10]:
            print("   ·", m)
    rows = make_raw(a.task, secs, load_tagset(a.task))
    ch = sum(len(r["text"]) for r in rows)
    print(f"{md.name} → 조항 {len(rows)}개 · 본문 {ch:,}자 · "
          f"가장 긴 조항 {max(len(r['text']) for r in rows):,}자 · "
          f"본문 없음 {sum(1 for r in rows if not r['text'].strip())}개")

    if a.dry_run:
        print("--dry-run 이라 파일을 쓰지 않았습니다")
        return

    raw_name = f"{stem}_rev_guideline_chunks.jsonl"
    (HERE / raw_name).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    out = enrich(a.task, raw_name)
    print(f"→ {raw_name} · {out.name}")
    if a.verify:
        verify(a.task, out)
    if a.promote:
        promote(a.task, out)


def promote(task: str, new_path: Path) -> None:
    """만든 청크를 _norm 자리에 올린다.

    쪽수(report_pages)를 옛 청크에서 물려받는다. 새로 만든 청크는 md 만 보고 만들어서
    쪽수가 없는데, 챗봇이 근거 머리글에 '보고서 p.…' 를 찍으므로 비워 두면 주석 모델이
    받는 글에 'p.None' 이 들어간다. 조항 번호가 같으면 그대로, 새 조항이면 상위에서
    물려받는다.
    """
    stem = SPEC[task][1]
    live = HERE / f"{stem}_guideline_chunks_enriched_norm.jsonl"
    old = [json.loads(l) for l in live.read_text(encoding="utf-8").splitlines() if l.strip()]
    pages: dict[str, list] = {}
    for c in old:
        if c.get("report_pages"):
            pages.setdefault(c["section_no"], c["report_pages"])

    def inherit(sec: str):
        parts = sec.split(".")
        for i in range(len(parts), 0, -1):
            p = ".".join(parts[:i])
            if p in pages:
                return pages[p]
        return None

    new = [json.loads(l) for l in new_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    filled = 0
    for c in new:
        if not c.get("report_pages"):
            c["report_pages"] = inherit(c["section_no"])
            filled += 1
        # 옛 청크와 같은 이름을 쓴다. 하류에서 source·edition 으로 가르는 곳은 없지만,
        # 로그를 읽을 때 판본이 섞여 보이면 혼란스럽다.
        c["edition"], c["source"] = "old_norm", stem

    bak = HERE / f"{stem}_guideline_chunks_enriched_norm_pre_edit.jsonl"
    if not bak.exists():
        bak.write_text(live.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"   백업 {bak.name}")
    live.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in new),
                    encoding="utf-8")
    print(f"   → {live.name} 로 올렸습니다 (조항 {len(new)}개 · 쪽수 물려받음 {filled}개)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Write a tiny invented corpus in the NIKL JSON layouts, so the pipeline can be run without the licensed data.

Two invented sentence templates; only the number changes, so every sentence is distinct (the data
preparation removes duplicate sentences) and each sentence is its own document (100 documents):

    A  민수가 도서관에서 책 {n}권을 읽었다.     (n = 1, 3, 5, ...)
    B  민수가 읽은 책은 {n}권이다.             (n = 2, 4, 6, ...)

Template B carries a relative clause (ETM), so the dependency-parsing rules select different guideline
clauses for A and B, which the RAFT distractor mix needs. The same sentence ids are used in all three
files, as in the real corpora, because the Task 2 clause rules read the morphology layer of the same sentence.

Written under <root> at the paths the code expects for the real corpora, plus fake guideline chunk files
(invented clause texts) for the Task 1 and Task 2 clause selection:

    data/1_NIKL_MP/written/NXMP1902008040.json
    data/2_NIKL_DP/NXDP1902103231.json
    data/3_NIKL_EL_2022/NLEL2202211219.json
    RAG/dp2021_guideline_chunks_enriched_norm.jsonl   (구문 분석, 가상 조항)
    RAG/mp2019_guideline_chunks_enriched_norm.jsonl   (형태 분석, 대응표의 조항 번호·제목 + 가상 본문)

    python sample_data/make_sample.py <root>

The real corpora and guideline files have the same names, so it stops if any of these files already
exists under <root>; run it in a fresh working folder (as scripts/smoke_test.sh and the notebook do).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

N_SENTENCES = 100


def template(n: int) -> dict:
    """Eojeols, morphemes per eojeol, dependency (head, label) per eojeol, entities (text, label)."""
    if n % 2:
        return {"eojeols": ["민수가", "도서관에서", "책", f"{n}권을", "읽었다."],
                "morphs": [[("민수", "NNP"), ("가", "JKS")], [("도서관", "NNG"), ("에서", "JKB")], [("책", "NNG")],
                           [(str(n), "SN"), ("권", "NNB"), ("을", "JKO")],
                           [("읽", "VV"), ("었", "EP"), ("다", "EF"), (".", "SF")]],
                "dp": [(5, "NP_SBJ"), (5, "NP_AJT"), (4, "NP"), (5, "NP_OBJ"), (-1, "VP")],
                "ne": [("민수", "PS_NAME"), (f"{n}권", "QT_COUNT")]}
    return {"eojeols": ["민수가", "읽은", "책은", f"{n}권이다."],
            "morphs": [[("민수", "NNP"), ("가", "JKS")], [("읽", "VV"), ("은", "ETM")], [("책", "NNG"), ("은", "JX")],
                       [(str(n), "SN"), ("권", "NNB"), ("이", "VCP"), ("다", "EF"), (".", "SF")]],
            "dp": [(2, "NP_SBJ"), (3, "VP_MOD"), (4, "NP_SBJ"), (-1, "VNP")],
            "ne": [("민수", "PS_NAME"), (f"{n}권", "QT_COUNT")]}


def words(eojeols: list[str]) -> list[dict]:
    """Word records with character offsets in the space-joined sentence."""
    out, begin = [], 0
    for index, form in enumerate(eojeols, 1):
        out.append({"id": index, "form": form, "begin": begin, "end": begin + len(form)})
        begin += len(form) + 1
    return out


OUTPUTS = ("data/1_NIKL_MP/written/NXMP1902008040.json", "data/2_NIKL_DP/NXDP1902103231.json",
           "data/3_NIKL_EL_2022/NLEL2202211219.json", "RAG/dp2021_guideline_chunks_enriched_norm.jsonl",
           "RAG/mp2019_guideline_chunks_enriched_norm.jsonl")


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    # 실제 말뭉치·지침 파일과 이름이 같으므로, 하나라도 있으면 덮어쓰지 않고 멈춘다.
    existing = [rel for rel in OUTPUTS if (root / rel).exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite existing files under {root}: {', '.join(existing)}\n"
                         "run make_sample.py in a fresh working folder")
    mp_docs, dp_docs, ne_docs = [], [], []
    for n in range(1, N_SENTENCES + 1):
        t = template(n)
        doc_id, sent_id = f"SAMPLE{n:04d}", f"SAMPLE{n:04d}.1.1"
        form = " ".join(t["eojeols"])
        morphemes, mid = [], 0
        for word_id, morphs in enumerate(t["morphs"], 1):
            for position, (m_form, label) in enumerate(morphs, 1):
                mid += 1
                morphemes.append({"id": mid, "form": m_form, "label": label, "word_id": word_id, "position": position})
        mp_docs.append({"id": doc_id, "sentence": [{"id": sent_id, "form": form, "word": words(t["eojeols"]),
                                                     "morpheme": morphemes}]})
        heads = [head for head, _ in t["dp"]]
        dp = [{"word_id": i, "word_form": w, "head": head, "label": label,
               "dependent": [child for child, parent in enumerate(heads, 1) if parent == i]}
              for i, (w, (head, label)) in enumerate(zip(t["eojeols"], t["dp"]), 1)]
        dp_docs.append({"id": doc_id, "sentence": [{"id": sent_id, "form": form, "DP": dp}]})
        ne, search_from = [], 0
        for text, label in t["ne"]:
            begin = form.index(text, search_from)
            ne.append({"id": len(ne) + 1, "form": text, "label": label, "begin": begin, "end": begin + len(text)})
            search_from = begin + len(text)
        ne_docs.append({"id": doc_id, "sentence": [{"id": sent_id, "form": form, "word": words(t["eojeols"]), "NE": ne}]})
    files = {"data/1_NIKL_MP/written/NXMP1902008040.json": mp_docs,
             "data/2_NIKL_DP/NXDP1902103231.json": dp_docs,
             "data/3_NIKL_EL_2022/NLEL2202211219.json": ne_docs}
    for rel, docs in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"id": "SAMPLE", "document": docs}, ensure_ascii=False), encoding="utf-8")
    # 가상 구문 분석 지침 조항(실제 지침 문장이 아니다). 규칙이 켜는 조항 번호만 갖춘다.
    sections = ["1", "2", "2.1", "2.2", "3", "3.1", "3.2", "3.2.2", "3.2.2.1", "3.2.2.2", "4", "4.1"]
    chunks = [{"section_no": s, "title": f"가상 조항 {s}", "text": f"(가상 조항 {s}의 본문. 표본 자료 확인용.)"} for s in sections]
    path = root / "RAG/dp2021_guideline_chunks_enriched_norm.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n", encoding="utf-8")
    write_fake_mp_guideline(root)
    print(f"wrote {N_SENTENCES} invented sentences under {root}")


def write_fake_mp_guideline(root: Path) -> None:
    """Fake morphology guideline for the Task 1 retriever: the clause numbers and titles of the public route
    tables (RAG/mp2019_tag_routes.json, mp2019_example_routes.json) with invented one-line bodies."""
    routes = json.loads((root / "RAG/mp2019_tag_routes.json").read_text(encoding="utf-8"))
    examples = json.loads((root / "RAG/mp2019_example_routes.json").read_text(encoding="utf-8"))
    titles = {spec["section"]: (spec.get("title") or tag, tag) for tag, spec in routes.items() if spec.get("section")}
    numbers = set(titles) | {s for value in examples.values() for s in (value if isinstance(value, list) else [value])}
    numbers |= {".".join(n.split(".")[:k]) for n in list(numbers) for k in range(1, n.count(".") + 1)}
    chunks = []
    for number in sorted(numbers, key=lambda n: [int(p) for p in n.split(".")]):
        title, tag = titles.get(number, (f"가상 조항 {number}", None))
        crumbs = [titles.get(".".join(number.split(".")[:k]), (f"가상 조항 {'.'.join(number.split('.')[:k])}", None))[0]
                  for k in range(1, number.count(".") + 2)]
        text = f"(가상 조항 {number}의 본문. 표본 자료 확인용이며 실제 지침 문장이 아니다.)"
        chunks.append({"id": f"MP-{number}", "task": "MP", "section_no": number, "native_no": number, "title": title,
                       "breadcrumb": crumbs, "depth": number.count(".") + 1, "report_pages": [], "text": text,
                       "primary_tags": [tag] if tag else [], "lead": "",
                       "search_text": " > ".join(crumbs) + "\n" + text})
    path = root / "RAG/mp2019_guideline_chunks_enriched_norm.jsonl"
    path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

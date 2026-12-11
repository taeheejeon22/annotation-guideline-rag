#!/usr/bin/env python3
"""Kiwi baseline for morphological analysis (seed-22 SFT; kiwi_seedmean.py gives Table 9 with the seed mean).

Two stages, run with two different Python environments:

    analyze  Kiwi only, in the separate environment that pins kiwipiepy 0.23.2 (the version frozen in
             the Task 1 retrieval config), so the baseline uses the same analyzer as clause selection:
                 <venv with kiwipiepy==0.23.2>/bin/python scripts/analysis/kiwi_baseline.py --stage analyze
             -> runs/additional/kiwi_baseline/kiwi_tokens_test.jsonl (no gold is read)
    score    repository environment: map Kiwi tags to the corpus tag set, score Kiwi and the two local
             SFT models with the same rules, paired bootstrap SFT - Kiwi:
                 PYTHONPATH=src .venv/bin/python scripts/analysis/kiwi_baseline.py --stage score

Scoring rules (fixed before scoring):
    - Kiwi -R/-I conjugation suffixes are dropped (VV-I -> VV); SSO, SSC -> SS; UN -> NA.
    - Kiwi tags with no corpus counterpart (XSM, SB, Z_*, W_*, USER*) are kept, so those morphemes mismatch.
    - Corpus determiners MMA, MMD, MMN are merged into MM, in the gold and in every prediction scored here.
    - Gold eojeols containing NF or NV are excluded (Kiwi cannot output these tags).
    - Metrics as in the paper (3.5): an eojeol is correct for segmentation when its morpheme forms match
      in order, and for segmentation+tag when forms and tags all match. Ratios are over all scored eojeols.
    - Form notation (added after the first scoring): Kiwi writes final-consonant endings with
      conjoining jamo (ᆫ U+11AB) where the corpus uses compatibility jamo (ㄴ U+3134), and writes the
      vowel-harmony ending 아/어 always as 어 (위하/VV 어/EC) where the corpus keeps the surface form (아).
      Three levels are scored and reported side by side, applied to gold and every system alike:
          strict   no form normalization (the rules agreed before scoring)
          jamo     conjoining final jamo -> compatibility jamo
          jamo_ao  jamo, and an ending (EP/EC/EF/ETN/ETM) beginning with 아/았 is read as 어/었
    - SFT scores use the first attempt of the reported sftfix-e3 test runs; a format failure makes all
      eojeols of that sentence wrong. These rescored SFT values are only for the Kiwi comparison; the
      paper's SFT scores are not changed.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/task1/morphology-written-v3-json-eojeols"
OUT = ROOT / "runs/additional/kiwi_baseline"
EXPECTED_KIWI = "0.23.2"
DIRECT = {"SSO": "SS", "SSC": "SS", "UN": "NA"}
MERGE_MM = {"MMA": "MM", "MMD": "MM", "MMN": "MM"}
EXCLUDE_GOLD_TAGS = {"NF", "NV"}
SFT_EVENTS = {m: ROOT / f"runs/task1/evidence_sft/sftfix-e3/{m}/test/sft_events.jsonl" for m in ("gemma4_12b", "qwen38_27b")}


def read_jsonl(path: Path) -> list[dict]:
    """All records of a JSONL file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def analyze() -> None:
    """Tokenize every test sentence with Kiwi (default model and options) and save tokens with offsets."""
    import kiwipiepy
    from kiwipiepy import Kiwi
    assert kiwipiepy.__version__ == EXPECTED_KIWI, f"kiwipiepy {kiwipiepy.__version__} != {EXPECTED_KIWI}"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "kiwi_tokens_test.jsonl"
    if path.exists():
        print("exists, kept:", path)
        return
    kiwi = Kiwi()
    rows = read_jsonl(DATA / "inputs_test.jsonl")
    with path.open("w", encoding="utf-8") as handle:
        # 문장을 어절 사이 공백 하나로 이어 Kiwi에 넣고, 형태소마다 글자 위치를 남긴다.
        for row in rows:
            sentence = " ".join(row["input"]["eojeols"])
            tokens = [[t.form, t.tag, t.start, t.len] for t in kiwi.tokenize(sentence)]
            handle.write(json.dumps({"item_id": row["item_id"], "sentence": sentence, "tokens": tokens},
                                    ensure_ascii=False) + "\n")
    meta = {"kiwipiepy": kiwipiepy.__version__, "options": "Kiwi() defaults; tokenize() defaults",
            "items": len(rows)}
    try:
        import kiwipiepy_model
        meta["kiwipiepy_model"] = kiwipiepy_model.__version__
    except ImportError:
        pass
    (OUT / "kiwi_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("wrote", path, meta)


def kiwi_words(record: dict, eojeols: list[str]) -> tuple[list[list[tuple[str, str]]], Counter]:
    """Kiwi morphemes grouped by eojeol (by character offset), tags mapped; also counts of unmapped tags."""
    starts, position = [], 0
    for eojeol in eojeols:
        starts.append(position)
        position += len(eojeol) + 1
    words: list[list[tuple[str, str]]] = [[] for _ in eojeols]
    unmapped: Counter = Counter()
    # 형태소의 시작 글자가 속한 어절에 넣는다.
    for form, tag, start, _length in record["tokens"]:
        index = max(k for k, s in enumerate(starts) if s <= start)
        base = tag.split("-")[0] if tag.endswith(("-R", "-I")) else tag
        base = DIRECT.get(base, base)
        if base in ("XSM", "SB") or base.startswith(("Z_", "W_", "USER")):
            unmapped[base] += 1
        words[index].append((form, base))
    return words, unmapped


def merge_mm(word: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Determiner subclasses merged into MM."""
    return [(form, MERGE_MM.get(tag, tag)) for form, tag in word]


FINALS = "ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"
JAMO = {chr(0x11A8 + k): FINALS[k] for k in range(27)}
ENDING_TAGS = {"EP", "EC", "EF", "ETN", "ETM"}
LEVELS = ("strict", "jamo", "jamo_ao")


def normalize(word: list[tuple[str, str]], level: str) -> list[tuple[str, str]]:
    """MM merge, then the form normalization of one level (see the module docstring)."""
    out = []
    for form, tag in merge_mm(word):
        if level in ("jamo", "jamo_ao"):
            form = "".join(JAMO.get(ch, ch) for ch in form)
        if level == "jamo_ao" and tag in ENDING_TAGS:
            # 모음조화로 갈리는 어미 첫 음절만 하나로 읽는다(아→어, 았→었). 나머지 글자는 그대로 비교한다.
            if form.startswith("았"):
                form = "었" + form[1:]
            elif form.startswith("아"):
                form = "어" + form[1:]
        out.append((form, tag))
    return out


def score() -> None:
    """Score Kiwi and both SFT models with the same rules, then paired bootstrap SFT - Kiwi."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from annotation_experiment.task1_morphology_v2 import parse_analysis
    inputs = {r["item_id"]: r["input"]["eojeols"] for r in read_jsonl(DATA / "inputs_test.jsonl")}
    order = [r["item_id"] for r in read_jsonl(DATA / "inputs_test.jsonl")]
    gold = {r["item_id"]: parse_analysis(json.dumps(r["analyses"], ensure_ascii=False), expected_words=len(inputs[r["item_id"]]))
            for r in read_jsonl(DATA / "gold_test.jsonl")}
    kiwi = {r["item_id"]: r for r in read_jsonl(OUT / "kiwi_tokens_test.jsonl")}
    # 채점 대상 어절: 정답에 NF·NV가 없는 어절.
    keep = {i: [k for k, w in enumerate(gold[i]) if not any(tag in EXCLUDE_GOLD_TAGS for _, tag in w)] for i in order}
    excluded = sum(len(gold[i]) - len(keep[i]) for i in order)
    systems: dict[str, dict[str, list[tuple[int, int]]]] = {}
    unmapped_total: Counter = Counter()
    unmapped_eojeols: Counter = Counter()
    # 시스템마다 문장별 (분절 정답 어절 수, 분절·태그 정답 어절 수)를 모은다.
    predictions = {"kiwi": {}}
    for i in order:
        words, unmapped = kiwi_words(kiwi[i], inputs[i])
        predictions["kiwi"][i] = words
        unmapped_total.update(unmapped)
        for k in keep[i]:
            for tag in {t for _, t in words[k] if t in ("XSM", "SB") or t.startswith(("Z_", "W_", "USER"))}:
                unmapped_eojeols[tag] += 1
    format_failures = {}
    for model, path in SFT_EVENTS.items():
        events = {e["item_id"]: e for e in read_jsonl(path)}
        predictions[model] = {}
        format_failures[model] = 0
        for i in order:
            try:
                predictions[model][i] = parse_analysis(events[i].get("analysis_first") or "", expected_words=len(inputs[i]))
            except ValueError:
                predictions[model][i] = None
                format_failures[model] += 1
    n_words = sum(len(keep[i]) for i in order)
    result = {"items": len(order), "scored_eojeols": n_words, "excluded_eojeols_nf_nv": excluded,
              "kiwi_unmapped_morphemes": dict(unmapped_total), "kiwi_unmapped_eojeols_scored": dict(unmapped_eojeols),
              "sft_format_failures": format_failures, "levels": {}}
    # 표기 정규화 단계마다 세 시스템을 같은 규칙으로 채점하고 SFT − Kiwi를 검정한다.
    for level in LEVELS:
        for name, preds in predictions.items():
            per_item = {}
            for i in order:
                pred = preds[i]
                seg = full = 0
                for k in keep[i]:
                    if pred is None:
                        continue
                    g, p = normalize(gold[i][k], level), normalize(pred[k], level)
                    seg += [f for f, _ in g] == [f for f, _ in p]
                    full += g == p
                per_item[i] = (seg, full, len(keep[i]))
            systems[name] = per_item
        line = {"scores": {}, "bootstrap": {}}
        for name, per_item in systems.items():
            line["scores"][name] = {"word_seg_accuracy": round(sum(v[0] for v in per_item.values()) / n_words * 100, 2),
                                    "word_full_accuracy": round(sum(v[1] for v in per_item.values()) / n_words * 100, 2)}
        # 대응 부트스트랩: 문장 1,250개를 복원 추출, 어절 수 가중, 2,000회, 시드 0(본 논문과 같은 절차).
        rng = random.Random(0)
        for model in SFT_EVENTS:
            for metric, slot in (("word_seg_accuracy", 0), ("word_full_accuracy", 1)):
                diffs = []
                for _ in range(2000):
                    sample = [order[rng.randrange(len(order))] for _ in order]
                    words = sum(systems["kiwi"][i][2] for i in sample)
                    a = sum(systems[model][i][slot] for i in sample) / words
                    b = sum(systems["kiwi"][i][slot] for i in sample) / words
                    diffs.append((a - b) * 100)
                diffs.sort()
                point = line["scores"][model][metric] - line["scores"]["kiwi"][metric]
                low, high = diffs[int(0.025 * 2000)], diffs[int(0.975 * 2000) - 1]
                line["bootstrap"][f"{model} - kiwi {metric}"] = {"diff_pp": round(point, 2), "ci95": [round(low, 2), round(high, 2)],
                                                                "significant": not (low <= 0 <= high)}
        result["levels"][level] = line
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("analyze", "score"), required=True)
    {"analyze": analyze, "score": score}[parser.parse_args().stage]()

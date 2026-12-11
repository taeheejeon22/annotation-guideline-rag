"""Task 1 결과 내보내기 (v2).

append-only JSONL 로그는 감사용 원본으로 그대로 두고, 이 모듈이 그것을 사람이 바로
열어볼 수 있는 형태로 옮긴다.

- item별 예측/점수 → CSV (`results/task1/<experiment>/items_*.csv`)
- 오류 분석 → CSV 두 종([A] 이형태 후보, [B] 분절 오류)
- 조건별 요약 한 줄 → 누적 결과표 `results/task1_results.csv` / `.xlsx`

조건마다 한 줄씩 누적한다. 모델 의존성이 없고
gold는 채점 단계에서만 읽으므로, 추론 경로에서는 이 모듈을 import하지 않는다.
"""

from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from annotation_experiment.task1_morphology_v2 import lcs_length, parse_analysis, score_words

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
# 누적 결과표. CSV가 정본이고 XLSX는 openpyxl이 있을 때만 같은 내용을 미러링한다.
RESULTS_CSV = RESULTS_DIR / "task1_results.csv"
RESULTS_XLSX = RESULTS_DIR / "task1_results.xlsx"

# 0점 처리에 쓰는 점수 이름. 형식 실패 item도 분모에 남기므로 결측이 아니라 0으로 채운다.
SCORE_NAMES = ("word_seg_accuracy", "word_full_accuracy",
               "seg_strict", "full_strict", "seg_degree", "full_degree")

# [A] 이형태 후보를 수집할 태그. 활용형 이형태가 실제로 나타나는 어미류만 본다.
ALLOMORPH_TAGS = ("EC", "EF", "EP", "ETN", "ETM")

# item CSV 컬럼 순서. 문장·정답·예측을 앞에 두어 스프레드시트에서 바로 비교하게 한다.
ITEM_COLUMNS = (
    "item_id", "model_key", "model_id", "condition", "domain",
    "status", "parse_success", "truncated",
    "sentence", "gold", "pred_answer", "pred_raw",
    "n_gold_words", "n_pred_words", "n_gold_morphemes", "n_pred_morphemes",
    "word_seg_accuracy", "word_full_accuracy",
    "seg_strict", "full_strict", "seg_lcs", "full_lcs", "seg_degree", "full_degree",
    "n_attempts", "prompt_tokens", "completion_tokens", "latency_seconds",
    "item_seconds", "error", "started_at",
    # RAG 조건에서만 채워진다. No-RAG 행은 빈 값이라 열 하나로 두 조건을 구분할 수 있다.
    "retrieval_config_id", "evidence_sources",
)

# 누적 결과표 컬럼 순서. 조건 하나가 한 행이다.
SUMMARY_COLUMNS = (
    "created_at", "experiment", "model_key", "model_id", "revision",
    "condition", "n_shots", "domain",
    "n_items", "n_format_failure", "n_truncated",
    "word_seg_accuracy", "word_full_accuracy",
    "seg_strict", "full_strict", "seg_degree", "full_degree",
    "max_length", "max_new_tokens", "do_sample", "format_retries",
    # RAG 조건의 검색 설정. No-RAG 행에서는 빈 값이다.
    "retrieval_config_id", "corpus_version", "retrieval_k",
    "total_latency_seconds", "mean_item_seconds", "git_commit", "note",
)

# 누적 결과표에서 같은 행으로 취급할 기준. 같은 조건을 다시 평가하면 행이 늘지 않고 갱신된다.
SUMMARY_KEY = ("experiment", "model_key", "condition")

# 누적 결과표(CSV/XLSX)와 비교표의 행 순서. 조건이 바깥, 모델이 안쪽이다.
# 즉 Vanilla -> SFT -> Vanilla+RAG -> SFT+RAG 순으로 묶이고, 각 조건 안에서
# 모델이 gemma -> qwen -> 제3 모델 순으로 나열된다. 가나다/알파벳 순이 아니라
# 이 실험 설계의 순서를 그대로 쓰므로 표를 열면 바로 대조할 수 있다.
# task1_engine_v2의 CONDITIONS/MODEL_KEYS와 같은 순서여야 하고, 엔진 쪽에서
# import 시 assert로 검증한다(엔진이 reporting을 import하므로 방향은 한쪽뿐이다).
CONDITION_ORDER = ("vanilla", "sft", "vanilla_rag", "sft_rag")
MODEL_ORDER = ("gemma4_12b", "qwen38_27b")

ALLOMORPH_COLUMNS = (
    "item_id", "model_key", "condition", "domain", "sentence",
    "word_index", "gold_form", "gold_tag", "pred_form", "pred_tag",
)

SEGMENTATION_COLUMNS = (
    "item_id", "model_key", "condition", "domain", "sentence", "gold", "pred_answer",
    "n_gold_words", "n_pred_words", "word_diff",
    "n_gold_morphemes", "n_pred_morphemes", "morpheme_diff",
    "seg_degree", "full_degree",
)


def utc_now() -> str:
    """로그와 같은 UTC ISO 8601 형식의 timestamp를 반환한다."""
    return datetime.now(timezone.utc).isoformat()


# --- 1. 로그 -> item 행 -------------------------------------------------------

def _flatten(words: Sequence[Sequence[tuple[str, str]]]) -> list[tuple[str, str]]:
    """어절 단위 분석을 형태소 단위 평면 리스트로 펼친다."""
    return [pair for word in words for pair in word]


def _last_usage(record: dict[str, Any]) -> dict[str, Any]:
    """마지막 attempt의 usage를 반환한다. transport 실패만 남았으면 빈 dict."""
    # attempt는 append-only이므로 마지막 것이 terminal event를 만든 시도다.
    for attempt in reversed(record.get("attempts") or []):
        usage = attempt.get("usage")
        if usage:
            return usage
    return {}


def _total_latency(record: dict[str, Any]) -> float | str:
    """한 item이 쓴 생성 시간의 합을 반환한다.

    형식 실패로 재시도가 있었던 item은 attempt가 여러 개이므로 전부 더한다.
    usage가 하나도 없으면(순수 transport 실패) 빈 문자열을 반환한다.
    """
    latencies = [float(attempt["usage"]["latency_seconds"])
                 for attempt in record.get("attempts") or []
                 if attempt.get("usage") and "latency_seconds" in attempt["usage"]]
    return round(sum(latencies), 3) if latencies else ""


def _last_error(record: dict[str, Any]) -> str:
    """마지막 attempt의 오류 메시지를 반환한다. 성공이면 빈 문자열."""
    attempts = record.get("attempts") or []
    if not attempts:
        return ""
    return str(attempts[-1].get("error") or "")


def build_item_rows(
    *,
    records: Iterable[dict[str, Any]],
    gold_by_id: dict[str, str],
    sentences_by_id: dict[str, str],
    domain: str,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    """terminal event 로그와 frozen gold를 합쳐 item별 CSV 행을 만든다.

    형식 실패 item은 분모에서 빼지 않고 모든 점수를 0으로 채운 채 남긴다. 이렇게 해야
    CSV 행 수가 frozen test manifest 수와 항상 같다.
    """
    rows: list[dict[str, Any]] = []
    for record in records:
        item_id = record["item_id"]
        gold_text = gold_by_id[item_id]
        gold_words = parse_analysis(gold_text)
        gold_flat = _flatten(gold_words)
        # status가 parsed일 때만 예측을 파싱한다. 그 외에는 예측 없음으로 둔다.
        answer = record.get("analysis")
        pred_words = parse_analysis(answer) if record.get("status") == "parsed" and answer else None
        if pred_words is None:
            pred_words, pred_flat = [], []
            scores = {name: 0.0 for name in SCORE_NAMES}
            seg_lcs = full_lcs = 0
        else:
            pred_flat = _flatten(pred_words)
            scores = score_words(gold_words, pred_words)
            seg_lcs = lcs_length([form for form, _ in gold_flat], [form for form, _ in pred_flat])
            full_lcs = lcs_length(gold_flat, pred_flat)
        # 토큰 수와 truncation 판정은 terminal event를 만든 마지막 attempt 기준이다.
        usage = _last_usage(record)
        completion_tokens = usage.get("completion_tokens")
        # 생성 예산을 모두 쓴 응답은 잘렸을 가능성이 높으므로 따로 센다.
        truncated = bool(completion_tokens is not None and completion_tokens >= max_new_tokens)
        # 마지막 attempt의 raw_response를 그대로 싣는다. 원본은 JSONL 로그에 남아 있다.
        attempts = record.get("attempts") or []
        pred_raw = (attempts[-1].get("raw_response") if attempts else None) or ""
        rows.append({
            "item_id": item_id,
            "model_key": record.get("model_key", ""),
            "model_id": record.get("model_id", ""),
            "condition": record.get("condition", ""),
            "domain": domain,
            "status": record.get("status", ""),
            "parse_success": record.get("status") == "parsed",
            "truncated": truncated,
            "sentence": sentences_by_id.get(item_id, ""),
            "gold": gold_text,
            "pred_answer": answer or "",
            "pred_raw": pred_raw,
            "n_gold_words": len(gold_words),
            "n_pred_words": len(pred_words),
            "n_gold_morphemes": len(gold_flat),
            "n_pred_morphemes": len(pred_flat),
            **{name: scores[name] for name in SCORE_NAMES},
            "seg_lcs": seg_lcs,
            "full_lcs": full_lcs,
            "n_attempts": len(attempts),
            "prompt_tokens": usage.get("prompt_tokens", ""),
            "completion_tokens": completion_tokens if completion_tokens is not None else "",
            # attempt가 여러 개인 item은 모든 attempt의 생성 시간을 합친 값이다.
            "latency_seconds": _total_latency(record),
            "item_seconds": record.get("item_seconds", ""),
            "error": _last_error(record),
            "started_at": record.get("started_at", ""),
            # 어떤 조항이 이 item의 프롬프트에 들어갔는지 CSV만 보고도 추적할 수 있게 한다.
            "retrieval_config_id": record.get("retrieval_config_id") or "",
            "evidence_sources": " ".join(record.get("evidence_sources") or ()),
        })
    return rows


def summarize_item_rows(item_rows: Sequence[dict[str, Any]]) -> dict[str, float | int]:
    """item 행에서 조건 하나의 요약 지표를 계산한다.

    `word_*`는 gold 어절 수로 가중한 micro 평균이고, 나머지는 item 단순 평균이다.
    JSONL summary와 같은 정의이므로 값이 일치한다.
    """
    n_items = len(item_rows)
    if not n_items:
        raise ValueError("빈 item 목록은 요약할 수 없다")
    total_words = sum(int(row["n_gold_words"]) for row in item_rows)
    summary: dict[str, float | int] = {
        "n_items": n_items,
        "n_format_failure": sum(not row["parse_success"] for row in item_rows),
        "n_truncated": sum(bool(row["truncated"]) for row in item_rows),
    }
    for name in SCORE_NAMES:
        if name.startswith("word_"):
            summary[name] = sum(float(row[name]) * int(row["n_gold_words"]) for row in item_rows) / total_words
        else:
            summary[name] = sum(float(row[name]) for row in item_rows) / n_items
    summary["total_latency_seconds"] = round(
        sum(float(row["latency_seconds"]) for row in item_rows if row["latency_seconds"] != ""), 3)
    # item_seconds는 현행 로그에만 있다. 옛 판본 로그에는 없으므로 있는 값으로만 평균낸다.
    item_seconds = [float(row["item_seconds"]) for row in item_rows if row["item_seconds"] != ""]
    summary["mean_item_seconds"] = round(sum(item_seconds) / len(item_seconds), 3) if item_seconds else ""
    return summary


# --- 2. 오류 분석 -------------------------------------------------------------

def collect_allomorph_candidates(
    gold_words: Sequence[Sequence[tuple[str, str]]],
    pred_words: Sequence[Sequence[tuple[str, str]]],
) -> list[tuple[int, tuple[str, str], tuple[str, str]]]:
    """어미 태그에서 태그는 같고 형태만 다른 쌍을 이형태 후보로 모은다.

    이형태 대응표 없이 확정 판별은 불가하므로 후보만 모은다(질적 분석용).
    어절 수가 다르거나 해당 어절의 형태소 수가 다르면 위치 대응이 성립하지 않으므로
    그 어절은 분절 오류로 넘기고 건너뛴다.

    반환: [(어절 index, gold 쌍, pred 쌍), ...]
    """
    if len(gold_words) != len(pred_words):
        return []
    candidates: list[tuple[int, tuple[str, str], tuple[str, str]]] = []
    for word_index, (gold_word, pred_word) in enumerate(zip(gold_words, pred_words)):
        # 어절 안에서 형태소 수가 다르면 밀림 때문에 위치 비교가 무의미하다.
        if len(gold_word) != len(pred_word):
            continue
        for (gold_form, gold_tag), (pred_form, pred_tag) in zip(gold_word, pred_word):
            if gold_tag in ALLOMORPH_TAGS and gold_tag == pred_tag and gold_form != pred_form:
                candidates.append((word_index, (gold_form, gold_tag), (pred_form, pred_tag)))
    return candidates


def error_analysis_rows(
    item_rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """완전정답이 아닌 item만 훑어 [A] 이형태 후보와 [B] 분절 오류 행을 만든다.

    [C] 태그 오류는 분절 밀림에 의한 연쇄 오류와 구분할 수 없으므로 집계하지 않고,
    LCS 기반 degree 지표로 대신한다.
    """
    allomorph_rows: list[dict[str, Any]] = []
    segmentation_rows: list[dict[str, Any]] = []
    for row in item_rows:
        # 완전정답 item은 오류 분석 대상이 아니다.
        # 기준은 full_strict가 아니라 word_full_accuracy다. strict 지표는 형태소 평면
        # 비교라서 어절 경계만 틀린 예측도 1.0이 되며, 그것이야말로 [B] 분절 오류다.
        if float(row["word_full_accuracy"]) == 1.0:
            continue
        gold_words = parse_analysis(row["gold"])
        # 형식 실패는 예측 자체가 없으므로 분절 오류로만 잡힌다.
        pred_words = parse_analysis(row["pred_answer"]) if row["parse_success"] else []
        common = {"item_id": row["item_id"], "model_key": row["model_key"],
                  "condition": row["condition"], "domain": row["domain"],
                  "sentence": row["sentence"]}
        # [B] 분절 오류: 어절 수 또는 형태소 수가 gold와 다른 경우.
        n_gold_morphemes = int(row["n_gold_morphemes"])
        n_pred_morphemes = int(row["n_pred_morphemes"])
        if len(gold_words) != len(pred_words) or n_gold_morphemes != n_pred_morphemes:
            segmentation_rows.append({
                **common,
                "gold": row["gold"],
                "pred_answer": row["pred_answer"],
                "n_gold_words": len(gold_words),
                "n_pred_words": len(pred_words),
                # 양수는 과분절, 음수는 미분절이다.
                "word_diff": len(pred_words) - len(gold_words),
                "n_gold_morphemes": n_gold_morphemes,
                "n_pred_morphemes": n_pred_morphemes,
                "morpheme_diff": n_pred_morphemes - n_gold_morphemes,
                "seg_degree": row["seg_degree"],
                "full_degree": row["full_degree"],
            })
        # [A] 이형태 후보: 후보 하나당 행 하나. 한 문장에서 여러 개가 나올 수 있다.
        for word_index, (gold_form, gold_tag), (pred_form, pred_tag) in collect_allomorph_candidates(gold_words, pred_words):
            allomorph_rows.append({
                **common,
                "word_index": word_index,
                "gold_form": gold_form, "gold_tag": gold_tag,
                "pred_form": pred_form, "pred_tag": pred_tag,
            })
    return allomorph_rows, segmentation_rows


def print_error_analysis(
    item_rows: Sequence[dict[str, Any]],
    allomorph_rows: Sequence[dict[str, Any]],
    segmentation_rows: Sequence[dict[str, Any]],
    n_allomorph_examples: int = 15,
    n_segmentation_examples: int = 5,
) -> None:
    """오류 분석 집계와 예시를 콘솔에 출력한다. CSV에는 전체가 저장된다."""
    total = len(item_rows)
    # error_analysis_rows와 같은 기준(어절 단위 완전일치)으로 센다.
    n_error = sum(float(row["word_full_accuracy"]) != 1.0 for row in item_rows)
    print("=" * 72)
    print("=== 오류 분석 ===")
    print(f"  오류 문장 수:    {n_error} / {total} ({n_error / total * 100:.1f}%)")
    print(f"  [A] 이형태 후보: {len(allomorph_rows)}건 (집계 아님, 질적 분석용)")
    print(f"  [B] 분절 오류:   {len(segmentation_rows)}개 문장 ({len(segmentation_rows) / total * 100:.1f}%)")
    print("  [C] 태그 오류:   집계 안 함 (LCS degree로 대체)")

    print()
    print(f"--- [A] 이형태 후보 예시 (어미 태그 한정, 중복 제거 후 최대 {n_allomorph_examples}개) ---")
    print("    ※ 이형태가 아닌 경우도 섞일 수 있다. 논문 기술 시 수동 선별이 필요하다.")
    seen: set[tuple[str, str, str, str]] = set()
    shown = 0
    for row in allomorph_rows:
        key = (row["gold_form"], row["gold_tag"], row["pred_form"], row["pred_tag"])
        if key in seen:
            continue
        seen.add(key)
        print(f"  gold: {row['gold_form']}/{row['gold_tag']}  ->  pred: {row['pred_form']}/{row['pred_tag']}")
        print(f"    예) {row['sentence'][:80]}")
        shown += 1
        if shown >= n_allomorph_examples:
            break
    if not shown:
        print("  (후보 없음)")

    print()
    print(f"--- [B] 분절 오류 예시 (최대 {n_segmentation_examples}개) ---")
    for row in segmentation_rows[:n_segmentation_examples]:
        print(f"  sentence: {row['sentence'][:80]}")
        print(f"  gold ({row['n_gold_words']}어절 / {row['n_gold_morphemes']}형태소): {row['gold'][:160]}")
        print(f"  pred ({row['n_pred_words']}어절 / {row['n_pred_morphemes']}형태소): {row['pred_answer'][:160]}")
        print(f"  diff: 어절 {row['word_diff']:+d} / 형태소 {row['morpheme_diff']:+d}")
        print()
    if not segmentation_rows:
        print("  (분절 오류 없음)")


# --- 3. CSV 쓰기 --------------------------------------------------------------

def write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> Path:
    """행을 UTF-8 BOM CSV로 쓴다. Excel이 한글을 깨지 않게 utf-8-sig를 쓴다.

    이 파일은 append-only 원본 로그에서 언제든 다시 만들 수 있는 파생물이므로
    frozen artifact와 달리 덮어쓰기를 허용한다.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    """CSV를 dict 리스트로 읽는다. 없으면 빈 리스트."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


# --- 4. 누적 결과표 -----------------------------------------------------------

def _mirror_xlsx(rows: Sequence[dict[str, Any]], path: Path = RESULTS_XLSX) -> Path | None:
    """누적 CSV와 같은 내용을 xlsx로 미러링한다. openpyxl이 없으면 건너뛴다."""
    try:
        from openpyxl import Workbook
    except ImportError:
        return None
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "task1"
    sheet.append(list(SUMMARY_COLUMNS))
    for row in rows:
        sheet.append([row.get(column, "") for column in SUMMARY_COLUMNS])
    # 첫 행 고정과 자동 필터로 열어서 바로 정렬·비교할 수 있게 한다.
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path


def _order_index(value: str, order: Sequence[str]) -> tuple[int, str]:
    """고정 순서에서의 위치. 목록에 없는 값(옛 실험명·미정 모델 등)은 뒤로 밀고 이름순으로 둔다."""
    try:
        return (order.index(value), "")
    except ValueError:
        return (len(order), value)


def summary_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """누적 결과표 정렬 키: experiment -> condition -> model_key.

    experiment를 가장 바깥에 두어 서로 다른 실행의 행이 섞이지 않게 하고, 그 안에서
    CONDITION_ORDER, MODEL_ORDER 순으로 정렬한다.
    """
    return (str(row.get("experiment", "")),
            _order_index(str(row.get("condition", "")), CONDITION_ORDER),
            _order_index(str(row.get("model_key", "")), MODEL_ORDER))


def upsert_summary_row(row: dict[str, Any], path: Path = RESULTS_CSV) -> list[dict[str, Any]]:
    """조건 한 줄을 누적 결과표에 넣는다.

    같은 (experiment, model_key, condition) 행이 있으면 갱신하고 없으면 추가한다.
    재평가가 같은 조건을 중복 적재하지 않으면서, 모델·조건·실험이 늘어나면 행이 쌓인다.
    """
    existing = read_csv(path)
    key = tuple(str(row.get(name, "")) for name in SUMMARY_KEY)
    merged = [old for old in existing if tuple(str(old.get(name, "")) for name in SUMMARY_KEY) != key]
    merged.append({column: row.get(column, "") for column in SUMMARY_COLUMNS})
    # 실험 -> 조건 -> 모델 순으로 정렬해 조건별로 모델이 나란히 보이게 한다.
    merged.sort(key=summary_sort_key)
    write_csv(path, merged, SUMMARY_COLUMNS)
    _mirror_xlsx(merged, RESULTS_XLSX if path == RESULTS_CSV else path.with_suffix(".xlsx"))
    return merged


# --- 5. 조건 하나를 내보내는 진입점 -------------------------------------------

def condition_dir(experiment: str) -> Path:
    """실험별 CSV 출력 디렉터리."""
    return RESULTS_DIR / "task1" / experiment


def export_condition(
    *,
    experiment: str,
    model_key: str,
    condition: str,
    item_rows: Sequence[dict[str, Any]],
    summary: dict[str, Any],
    provenance: dict[str, Any],
    quiet: bool = False,
) -> dict[str, Path]:
    """조건 하나의 item CSV, 오류 분석 CSV, 누적 결과표 한 줄을 모두 쓴다.

    인자:
        experiment:  RUN_DIR 이름. CSV 하위 폴더와 누적표 키에 쓰인다.
        item_rows:   build_item_rows가 만든 행
        summary:     summarize_item_rows가 만든 요약
        provenance:  model_id, revision, domain, decoding, git_commit 등 실행 이력
    반환:
        쓰인 파일들의 경로 dict
    """
    out_dir = condition_dir(experiment)
    stem = f"{model_key}_{condition}"
    written = {"items": write_csv(out_dir / f"items_{stem}.csv", item_rows, ITEM_COLUMNS)}

    allomorph_rows, segmentation_rows = error_analysis_rows(item_rows)
    written["errors_allomorph"] = write_csv(
        out_dir / f"errors_allomorph_{stem}.csv", allomorph_rows, ALLOMORPH_COLUMNS)
    written["errors_segmentation"] = write_csv(
        out_dir / f"errors_segmentation_{stem}.csv", segmentation_rows, SEGMENTATION_COLUMNS)

    summary_row = {
        "created_at": utc_now(),
        "experiment": experiment,
        "model_key": model_key,
        "condition": condition,
        # SFT와 Vanilla 모두 few-shot 없이 같은 prompt를 쓴다.
        "n_shots": 0,
        **{name: provenance.get(name, "") for name in
           ("model_id", "revision", "domain", "max_length", "max_new_tokens",
            "do_sample", "format_retries", "retrieval_config_id", "corpus_version",
            "retrieval_k", "git_commit", "note")},
        **summary,
    }
    upsert_summary_row(summary_row)
    written["results_csv"] = RESULTS_CSV
    if RESULTS_XLSX.exists():
        written["results_xlsx"] = RESULTS_XLSX

    if not quiet:
        print_condition_summary(model_key, condition, summary)
        print_error_analysis(item_rows, allomorph_rows, segmentation_rows)
        print()
        for name, path in written.items():
            print(f"  {name:20s} -> {path}")
        if "results_xlsx" not in written:
            print("  (xlsx 미러링 생략: openpyxl 미설치. `pip install openpyxl`)")
    return written


def print_condition_summary(model_key: str, condition: str, summary: dict[str, Any]) -> None:
    """조건 하나의 요약 지표를 출력한다."""
    n_items = int(summary["n_items"])
    print("=" * 72)
    print(f"=== 결과 요약 [{model_key} / {condition}] ===")
    print(f"  샘플 수:            {n_items}")
    print(f"  parse_fail:         {summary['n_format_failure']} "
          f"({int(summary['n_format_failure']) / n_items * 100:.1f}%)")
    print(f"  truncated:          {summary['n_truncated']} "
          f"({int(summary['n_truncated']) / n_items * 100:.1f}%)")
    print("\n  [어절 단위: 어절 내부 형태 분석]")
    print(f"    Morph Seg Acc:    {float(summary['word_seg_accuracy']) * 100:.2f}%")
    print(f"    Morph+Tag Acc:    {float(summary['word_full_accuracy']) * 100:.2f}%")
    print("\n  [Strict: 문장 전체 일치]")
    print(f"    Morph Seg Strict: {float(summary['seg_strict']) * 100:.2f}%")
    print(f"    Morph+Tag Strict: {float(summary['full_strict']) * 100:.2f}%")
    print("\n  [Degree: 형태소 LCS 부분 점수]")
    print(f"    Morph Seg Degree: {float(summary['seg_degree']) * 100:.2f}%")
    print(f"    Morph+Tag Degree: {float(summary['full_degree']) * 100:.2f}%")


def pair_filename(model_key: str, left_condition: str, right_condition: str) -> str:
    """짝 비교 CSV 파일 이름.

    Vanilla/SFT 짝은 paired_<model>.csv, 나머지 짝은 paired_<model>_<A>_vs_<B>.csv.
    """
    if (left_condition, right_condition) == ("vanilla", "sft"):
        return f"paired_{model_key}.csv"
    return f"paired_{model_key}_{left_condition}_vs_{right_condition}.csv"


def export_pair(
    *,
    experiment: str,
    model_key: str,
    left_condition: str,
    right_condition: str,
    left_rows: Sequence[dict[str, Any]],
    right_rows: Sequence[dict[str, Any]],
    quiet: bool = False,
) -> Path:
    """같은 item ID에 대한 두 조건의 예측을 한 행에 나란히 놓은 CSV를 쓴다.

    네 조건 모두 같은 frozen test ID를 쓰므로 어느 두 조건이든 item 단위로 대응한다.
    delta는 right − left이고, transition 열은 문항 단위 Wrong→Correct / Correct→Wrong
    전이를 그대로 담아 짝지은 비교를 바로 집계할 수 있게 한다.
    """
    by_id = {row["item_id"]: row for row in left_rows}
    assert {row["item_id"] for row in right_rows} == set(by_id), "두 조건의 item ID가 다르다"
    columns = ["item_id", "sentence", "gold",
               f"{left_condition}_pred", f"{right_condition}_pred", "transition"]
    # 조건별 점수를 같은 행에 붙여 right−left 차이를 바로 볼 수 있게 한다.
    for name in SCORE_NAMES:
        columns += [f"{left_condition}_{name}", f"{right_condition}_{name}", f"delta_{name}"]
    rows = []
    for right_row in right_rows:
        left_row = by_id[right_row["item_id"]]
        # 전이 판정 기준은 문장 전체가 어절 정렬까지 포함해 완전히 맞았는지다.
        # full_strict는 형태소를 평면화해 비교하므로 어절 경계 오류를 정답으로 센다.
        # word_full_accuracy == 1.0 이어야 어절 수·순서·태그가 모두 맞은 것이다.
        left_correct = float(left_row["word_full_accuracy"]) == 1.0
        right_correct = float(right_row["word_full_accuracy"]) == 1.0
        transition = {(False, True): "wrong_to_correct", (True, False): "correct_to_wrong",
                      (True, True): "correct_to_correct",
                      (False, False): "wrong_to_wrong"}[(left_correct, right_correct)]
        row = {"item_id": right_row["item_id"], "sentence": right_row["sentence"],
               "gold": right_row["gold"], f"{left_condition}_pred": left_row["pred_answer"],
               f"{right_condition}_pred": right_row["pred_answer"], "transition": transition}
        for name in SCORE_NAMES:
            row[f"{left_condition}_{name}"] = left_row[name]
            row[f"{right_condition}_{name}"] = right_row[name]
            row[f"delta_{name}"] = float(right_row[name]) - float(left_row[name])
        rows.append(row)
    path = write_csv(condition_dir(experiment) / pair_filename(model_key, left_condition, right_condition),
                     rows, columns)
    if not quiet:
        counts = Counter(row["transition"] for row in rows)
        print(f"  paired CSV           -> {path}")
        print(f"    {left_condition} -> {right_condition}: "
              f"W→C {counts['wrong_to_correct']} / C→W {counts['correct_to_wrong']} / "
              f"C→C {counts['correct_to_correct']} / W→W {counts['wrong_to_wrong']}")
    return path


# --- 6. 표시 도우미 ----------------------------------------------------

def load_items(experiment: str, model_key: str, condition: str):
    """내보낸 item CSV를 DataFrame으로 읽는다(확인용)."""
    import pandas as pd
    return pd.read_csv(condition_dir(experiment) / f"items_{model_key}_{condition}.csv",
                       encoding="utf-8-sig")


def load_results_table(path: Path = RESULTS_CSV):
    """누적 결과표를 DataFrame으로 읽는다. 없으면 빈 DataFrame.

    옛 버전이 알파벳 순으로 써 둔 CSV도 있으므로, 읽을 때 summary_sort_key로 다시
    정렬한다. 표를 어떤 경로로 열든 조건 -> 모델 순서가 같게 보장된다.
    """
    import pandas as pd
    if not path.exists():
        return pd.DataFrame(columns=list(SUMMARY_COLUMNS))
    table = pd.read_csv(path, encoding="utf-8-sig")
    if table.empty:
        return table
    # DataFrame 행을 dict로 보고 CSV 쓰기와 같은 키를 쓴다(정렬 기준을 한 곳에 둔다).
    order = sorted(range(len(table)), key=lambda i: summary_sort_key(table.iloc[i].to_dict()))
    return table.iloc[order].reset_index(drop=True)


def comparison_table(path: Path = RESULTS_CSV):
    """누적 결과표에서 지표 열만 골라 백분율로 바꾼 비교표를 만든다."""
    table = load_results_table(path)
    if table.empty:
        return table
    view = table[["experiment", "model_key", "condition", "n_items",
                  "n_format_failure", "n_truncated", *SCORE_NAMES]].copy()
    # 지표는 0~1 비율로 저장되어 있으므로 읽기 쉽게 백분율로 바꾼다.
    for name in SCORE_NAMES:
        view[name] = (view[name].astype(float) * 100).round(2)
    return view


def sample_predictions(item_rows_or_frame, n: int = 5, only_errors: bool = True):
    """gold와 예측을 나란히 둔 표본을 DataFrame으로 만든다(눈으로 확인용)."""
    import pandas as pd
    frame = (item_rows_or_frame if isinstance(item_rows_or_frame, pd.DataFrame)
             else pd.DataFrame(list(item_rows_or_frame)))
    if only_errors:
        # 어절 단위로 완전정답이 아닌 item만 남긴다. 실제로 볼 가치가 있는 것은 이쪽이다.
        frame = frame[frame["word_full_accuracy"].astype(float) < 1.0]
    columns = ["item_id", "sentence", "gold", "pred_answer", "status",
               "word_full_accuracy", "seg_degree", "full_degree"]
    return frame[columns].head(n)

"""OpenAI Batch run of the frontier comparison: Vanilla vs RAG on the full test split of Tasks 1-2.

Frozen prompts and the same RAG evidence as the local models, sent through the Batch API.
Task 3 (named entities) runs through scripts/task3_frontier_batch.py.

Stages (each is idempotent and appends to the run's state log):
    build    write requests.jsonl (one line per task x condition x item) and freeze config.json
    split    cut requests.jsonl into parts under the org's enqueued-token limit
    drive    submit parts one at a time; wait for each to complete and download it (resumable)
split and drive first check that requests.jsonl equals what the code builds now, and drive checks
that the split record and each part file belong to that requests.jsonl; otherwise they stop.
    collect  merge part outputs, write per task/condition events, one progress line per item
    score    score against test gold and write summary.json

Why parts: a single batch exceeds the enqueued-token limit ("Enqueued token limit reached for
gpt-5.6-sol ... Limit: 1,350,000 enqueued tokens"). The queue limit counts input tokens of pending
batches (https://developers.openai.com/api/docs/guides/rate-limits), so parts are sized to at most
PART_TOKEN_LIMIT estimated input tokens and submitted one after another.

    PYTHONPATH=src python scripts/frontier_batch.py --stage build
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment import task1_engine_v2 as engine1  # noqa: E402
from annotation_experiment import task2_evaluation as eval2  # noqa: E402
from annotation_experiment import task2_prompt as prompt2  # noqa: E402
from annotation_experiment.task1_morphology_v2 import (  # noqa: E402
    append_jsonl, parse_analysis, read_jsonl, score_words, sha256_file,
)

# --model=astra: GPT-6 Astra. 추론을 끌 수 없어 effort low(최소), temperature는 받지 않아
# API 기본값. 추론 토큰이 출력 상한에 들어가므로 상한을 넉넉히 둔다.
MODEL_KEY = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--model=")), "sol")
SPLIT = "test"
TASKS = (1, 2)
CONDITIONS = ("vanilla", "rag")
if MODEL_KEY == "astra":
    MODEL, EFFORT, TEMPERATURE = "gpt-6-astra", "low", None
    MAX_OUTPUT_TOKENS = {1: 8192, 2: 8192}
    # Batch 단가(1M 토큰당 USD). 출처: https://developers.openai.com/api/docs/pricing (2026-10-25 조회)
    PRICE = {"input": 5.00, "cached_input": 0.50, "output": 25.00}
else:
    MODEL, EFFORT, TEMPERATURE = "gpt-5.6-sol", "none", 0
    MAX_OUTPUT_TOKENS = {1: 768, 2: 768}
    # Batch 단가(1M 토큰당 USD). 출처: https://developers.openai.com/api/docs/pricing (2026-10-11 조회)
    PRICE = {"input": 2.00, "cached_input": 0.20, "output": 10.00}
API = "https://api.openai.com/v1"
# 묶음당 입력 토큰 상한(추정). 한도 1,350,000보다 여유를 둔다.
PART_TOKEN_LIMIT = 1_100_000
# 글자 → 토큰 환산. 실측(입력 토큰/프롬프트 글자)의 최댓값 0.644에 여유를 더했다.
TOKENS_PER_CHAR = 0.66
REQUEST_OVERHEAD_TOKENS = 16
POLL_SECONDS = 300
# --repeat=N: 같은 요청을 다시 보내는 반복 실행. 폴더 이름에 _r<N>이 붙고, 주지 않으면 첫 회 폴더다.
# 결정적 출력이 보장되지 않는 GPT-6 Astra의 회차 간 변동을 재는 데 쓴다.
REPEAT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--repeat=")), "")
RUN_DIR = (ROOT / "runs" / "frontier_batch" / (f"{MODEL}-{EFFORT}" + (f"-t{TEMPERATURE}" if TEMPERATURE is not None else ""))
           / (SPLIT + (f"_r{REPEAT}" if REPEAT else "")))
STATE = RUN_DIR / "batch_state.jsonl"

# 과업별 데이터·프롬프트·형식 확인·증거(gold 없이 만든 동결 파일).
TASK = {
    1: {"data": ROOT / "data/task1/morphology-written-v3-json-eojeols", "make": engine1.make_messages,
        "check": lambda a, n: parse_analysis(a, expected_words=n),
        "evidence": ROOT / "runs/task1/evidence_sft/v4/evidence_test.jsonl",
        "prompt_sha": engine1.PROMPT_SHA256},
    2: {"data": ROOT / "data/task2/dependency-written-v1", "make": prompt2.make_messages,
        "check": lambda a, n: prompt2.parse_parse(a, expected_words=n),
        "evidence": ROOT / "runs/task2/evidence_sft/v3/evidence_test.jsonl", "prompt_sha": prompt2.PROMPT_SHA256},
}


def api_key() -> str:
    """OPENAI_API_KEY from .env; never printed or logged."""
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("OPENAI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    raise RuntimeError("OPENAI_API_KEY not found in .env")


def headers() -> dict:
    return {"Authorization": f"Bearer {api_key()}"}


def log_state(event: str, **fields) -> None:
    """Append one UTC-stamped record to the batch state log."""
    append_jsonl(STATE, {"event": event, "created_at": engine1.utc_now(), **fields})


def last_state(event: str) -> dict | None:
    """Most recent state record of one kind."""
    rows = [r for r in read_jsonl(STATE) if r["event"] == event] if STATE.exists() else []
    return rows[-1] if rows else None


def rows_and_evidence(task: int) -> tuple[list[dict], dict[str, str]]:
    """Gold-free test inputs and their frozen evidence; every item must have evidence."""
    rows = read_jsonl(TASK[task]["data"] / f"inputs_{SPLIT}.jsonl")
    evidence = {r["item_id"]: r["evidence_text"] for r in read_jsonl(TASK[task]["evidence"])}
    missing = [r["item_id"] for r in rows if not evidence.get(r["item_id"])]
    assert not missing, f"task{task}: {len(missing)} items lack evidence"
    return rows, evidence


def request_text() -> tuple[str, int]:
    """The requests.jsonl text this code builds from the frozen inputs and evidence, and its line count."""
    lines = []
    # 과업 × 조건 × 문항마다 요청 한 줄. custom_id로 결과를 되찾는다.
    for task in TASKS:
        rows, evidence = rows_and_evidence(task)
        for condition in CONDITIONS:
            for row in rows:
                messages = TASK[task]["make"](row["input"]["eojeols"],
                                              evidence[row["item_id"]] if condition == "rag" else None)
                body = {"model": MODEL, "input": messages, "reasoning": {"effort": EFFORT},
                        "max_output_tokens": MAX_OUTPUT_TOKENS[task], "store": False}
                # 추론을 켠 모델은 temperature를 받지 않는다(HTTP 400).
                if TEMPERATURE is not None:
                    body["temperature"] = TEMPERATURE
                lines.append({"custom_id": f"task{task}|{condition}|{row['item_id']}", "method": "POST",
                              "url": "/v1/responses", "body": body})
    return "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), len(lines)


def check_requests() -> str:
    """Stop unless requests.jsonl equals what this code builds now; returns its SHA-256.

    split and drive call this, so a requests file left from another input or another code version
    is never split or submitted, whichever stage is run on its own."""
    path = RUN_DIR / "requests.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found; run --stage build first")
    if path.read_bytes() != request_text()[0].encode("utf-8"):
        raise SystemExit(f"{path} differs from the requests this code builds now; use a new run folder")
    return sha256_file(path)


def split_record(requests_sha256: str) -> dict:
    """The split record of this run; stop unless it was made from this requests.jsonl."""
    rows = [r for r in read_jsonl(STATE) if r["event"] == "split"] if STATE.exists() else []
    if not rows:
        raise SystemExit("no split record; run --stage split first")
    if rows[-1].get("requests_sha256") != requests_sha256:
        raise SystemExit("the split record does not belong to this requests.jsonl; use a new run folder")
    return rows[-1]


def check_part(path: Path, index: int) -> None:
    """Stop unless a part file is the one written by the split of this requests.jsonl."""
    record = split_record(sha256_file(RUN_DIR / "requests.jsonl"))
    if sha256_file(path) != record["part_sha256"][index]:
        raise SystemExit(f"{path} differs from the part written by split; use a new run folder")


def build() -> None:
    """Write requests.jsonl and config.json once (an existing requests.jsonl must equal what this code builds)."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / "requests.jsonl"
    text, n_requests = request_text()
    # 폴더에 요청 파일이 이미 있으면, 지금 코드·입력·제시 조항으로 만든 요청과 바이트까지 같을 때만 그대로 쓴다.
    # 다르면(예: 다른 제시 조항 파일로 만든 예전 요청) 멈춘다. 새 실행은 새 폴더에서 한다.
    if path.exists():
        if path.read_bytes() != text.encode("utf-8"):
            raise SystemExit(f"{path} differs from the requests this code builds now; use a new run folder")
        print("requests already built (identical):", path)
        return
    path.write_text(text, encoding="utf-8")
    config = {"model": MODEL, "effort": EFFORT, "temperature": TEMPERATURE, "split": SPLIT, "tier": "batch",
              "price_per_1m": PRICE, "max_output_tokens": MAX_OUTPUT_TOKENS, "n_requests": n_requests,
              "requests_sha256": sha256_file(path),
              "prompt_sha256": {t: s["prompt_sha"] for t, s in TASK.items() if t in TASKS},
              "evidence_sha256": {t: sha256_file(s["evidence"]) for t, s in TASK.items() if t in TASKS},
              "git_commit": engine1.git_commit()}
    (RUN_DIR / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log_state("built", n_requests=n_requests, bytes=path.stat().st_size)
    print(f"built {n_requests} requests, {path.stat().st_size / 1e6:.1f} MB -> {path}")


def submit() -> None:
    """Upload requests.jsonl and create the batch. Refuses to create a second batch."""
    if last_state("created"):
        print("batch already created:", last_state("created")["batch_id"])
        return
    path = RUN_DIR / "requests.jsonl"
    # 파일 업로드 → 배치 생성. 응답 원문을 상태 로그에 남긴다(키는 남기지 않는다).
    with path.open("rb") as handle:
        r = requests.post(f"{API}/files", headers=headers(), files={"file": (path.name, handle)},
                          data={"purpose": "batch"}, timeout=600)
    upload = r.json()
    log_state("uploaded", status_code=r.status_code, response=upload)
    r.raise_for_status()
    r = requests.post(f"{API}/batches", headers=headers(), timeout=120,
                      json={"input_file_id": upload["id"], "endpoint": "/v1/responses", "completion_window": "24h",
                            "metadata": {"run": RUN_DIR.relative_to(ROOT).as_posix()}})
    batch = r.json()
    log_state("created", status_code=r.status_code, batch_id=batch.get("id"), response=batch)
    r.raise_for_status()
    print("batch created:", batch["id"], batch.get("status"))


def status() -> dict:
    """Fetch and log the batch object."""
    batch_id = last_state("created")["batch_id"]
    batch = requests.get(f"{API}/batches/{batch_id}", headers=headers(), timeout=120).json()
    log_state("status", batch_id=batch_id, status=batch.get("status"), request_counts=batch.get("request_counts"))
    print(f"[{engine1.utc_now()}] {batch_id} {batch.get('status')} {batch.get('request_counts')}")
    return batch


def estimated_tokens(line: dict) -> int:
    """Conservative input-token estimate of one request line."""
    chars = sum(len(m["content"]) for m in line["body"]["input"])
    return int(chars * TOKENS_PER_CHAR) + REQUEST_OVERHEAD_TOKENS


def parts_dir() -> Path:
    return RUN_DIR / "parts"


def split() -> None:
    """Write parts/part_NNN.jsonl, each under PART_TOKEN_LIMIT estimated input tokens."""
    requests_sha256 = check_requests()
    if last_state("split"):
        print("already split:", split_record(requests_sha256)["n_parts"], "parts")
        return
    parts_dir().mkdir(exist_ok=True)
    parts, current, used = [], [], 0
    # 요청을 순서대로 담다가 상한을 넘기면 새 묶음을 연다.
    for line in read_jsonl(RUN_DIR / "requests.jsonl"):
        cost = estimated_tokens(line)
        if current and used + cost > PART_TOKEN_LIMIT:
            parts.append((current, used))
            current, used = [], 0
        current.append(line)
        used += cost
    if current:
        parts.append((current, used))
    # 묶음 파일을 쓰고, 묶음별 요청 수와 추정 토큰을 상태 로그에 남긴다.
    part_sha256 = []
    for index, (lines, used) in enumerate(parts):
        path = parts_dir() / f"part_{index:03d}.jsonl"
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
        part_sha256.append(sha256_file(path))
    log_state("split", n_parts=len(parts), sizes=[{"requests": len(l), "est_tokens": u} for l, u in parts],
              requests_sha256=requests_sha256, part_sha256=part_sha256)
    print(f"split into {len(parts)} parts:", [len(l) for l, _ in parts])


def part_state(index: int, event: str) -> dict | None:
    rows = [r for r in read_jsonl(STATE) if r["event"] == event and r.get("part") == index] if STATE.exists() else []
    return rows[-1] if rows else None


def post_with_retry(url: str, resend_unanswered: bool, tries: int = 6, **kwargs) -> requests.Response:
    """POST that retries when the server answered 429/5xx or a non-JSON body.

    A request that got no answer (connection drop, timeout) is resent only if resend_unanswered:
    true for file uploads (a duplicate is an unused file), false for batch creation, where a
    duplicate batch would be billed twice.
    """
    # 서버가 거절했다고 답한 경우만 다시 보낸다. 무응답은 resend_unanswered일 때만 다시 보낸다.
    for attempt in range(1, tries + 1):
        try:
            r = requests.post(url, headers=headers(), **kwargs)
            if r.status_code != 429 and r.status_code < 500:
                r.json()  # 본문이 JSON이 아니면 ValueError로 아래에서 다시 보낸다
                return r
            error = f"HTTP {r.status_code}"
        except ValueError:
            error = f"HTTP {r.status_code} non-JSON body"
        except (requests.ConnectionError, requests.Timeout) as exc:
            if not resend_unanswered:
                raise
            error = f"{type(exc).__name__}: {exc}"
        if attempt == tries:
            raise RuntimeError(f"POST {url} failed after {tries} tries: {error}")
        print(f"[{engine1.utc_now()}] POST retry {attempt}/{tries - 1} after {error}", flush=True)
        time.sleep(30 * attempt)


def create_part(index: int) -> str | None:
    """Upload one part and create its batch; returns the batch id, or None when the queue is full."""
    path = parts_dir() / f"part_{index:03d}.jsonl"
    check_part(path, index)
    r = post_with_retry(f"{API}/files", resend_unanswered=True, timeout=600,
                        files={"file": (path.name, path.read_bytes())}, data={"purpose": "batch"})
    upload = r.json()
    log_state("part_uploaded", part=index, status_code=r.status_code, response=upload)
    r.raise_for_status()
    r = post_with_retry(f"{API}/batches", resend_unanswered=False, timeout=120,
                        json={"input_file_id": upload["id"], "endpoint": "/v1/responses", "completion_window": "24h",
                              "metadata": {"run": RUN_DIR.relative_to(ROOT).as_posix(), "part": str(index)}})
    batch = r.json()
    log_state("part_created", part=index, status_code=r.status_code, batch_id=batch.get("id"), response=batch)
    r.raise_for_status()
    return batch["id"]


def get_with_retry(url: str, timeout: int, tries: int = 6) -> requests.Response:
    """GET with transport retries only (429, 5xx, connection errors); raises after the last try.

    A 503 while downloading a completed part would otherwise stop the run.
    """
    # 전송 오류만 대기 후 다시 받는다. 마지막 시도도 실패하면 예외를 올린다.
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, headers=headers(), timeout=timeout)
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
                return r
            error = f"HTTP {r.status_code}"
        except requests.ConnectionError as exc:
            error = f"{type(exc).__name__}: {exc}"
        except requests.Timeout as exc:
            error = f"{type(exc).__name__}: {exc}"
        if attempt == tries:
            raise RuntimeError(f"GET {url} failed after {tries} tries: {error}")
        print(f"[{engine1.utc_now()}] GET retry {attempt}/{tries - 1} after {error}", flush=True)
        time.sleep(30 * attempt)


def drive() -> None:
    """Submit parts one at a time and wait for each; download outputs. Safe to restart."""
    n_parts = split_record(check_requests())["n_parts"]
    # 묶음을 차례로 처리한다. 이미 끝난 묶음은 건너뛰고, 진행 중인 묶음은 이어서 기다린다.
    for index in range(n_parts):
        if part_state(index, "part_done"):
            continue
        created = part_state(index, "part_created")
        failed_ids = {r["batch_id"] for r in read_jsonl(STATE) if r["event"] == "part_failed" and r.get("part") == index}
        batch_id = created["batch_id"] if created and created.get("batch_id") and created["batch_id"] not in failed_ids else create_part(index)
        # 완료·실패가 날 때까지 기다린다. 대기열 한도로 실패하면 잠시 뒤 같은 묶음을 다시 만든다.
        while True:
            batch = get_with_retry(f"{API}/batches/{batch_id}", 120).json()
            state = batch.get("status")
            print(f"[{engine1.utc_now()}] part {index + 1}/{n_parts} {batch_id} {state} {batch.get('request_counts')}",
                  flush=True)
            if state == "completed":
                for key, name in (("output_file_id", f"output_{index:03d}.jsonl"), ("error_file_id", f"errors_{index:03d}.jsonl")):
                    if batch.get(key):
                        r = get_with_retry(f"{API}/files/{batch[key]}/content", 600)
                        (parts_dir() / name).write_bytes(r.content)
                log_state("part_done", part=index, batch_id=batch_id, request_counts=batch.get("request_counts"))
                break
            if state in ("failed", "expired", "cancelled"):
                log_state("part_failed", part=index, batch_id=batch_id, status=state, errors=batch.get("errors"))
                codes = [e.get("code") for e in (batch.get("errors") or {}).get("data", [])]
                if state == "failed" and codes == ["token_limit_exceeded"]:
                    time.sleep(POLL_SECONDS)
                    batch_id = create_part(index)
                    continue
                raise SystemExit(f"part {index} {state}: {batch.get('errors')}")
            time.sleep(POLL_SECONDS)
    log_state("all_parts_done", n_parts=n_parts)
    print("all parts done", flush=True)


def download(file_id: str, name: str) -> Path:
    """Save one batch output/error file under RUN_DIR."""
    r = requests.get(f"{API}/files/{file_id}/content", headers=headers(), timeout=600)
    r.raise_for_status()
    path = RUN_DIR / name
    path.write_bytes(r.content)
    return path


def output_text(response_body: dict) -> str | None:
    texts = [c.get("text", "") for item in response_body.get("output", []) if item.get("type") == "message"
             for c in item.get("content", []) if c.get("type") == "output_text"]
    return "".join(texts) if texts else None


def collect() -> None:
    """Download results and write per task/condition attempts + events, one progress line per item."""
    if not last_state("all_parts_done"):
        raise SystemExit("parts not all done; run --stage drive first")
    results = {}
    # 모든 묶음의 성공·실패 파일을 읽어 custom_id별로 모은다.
    for path in sorted(parts_dir().glob("output_*.jsonl")) + sorted(parts_dir().glob("errors_*.jsonl")):
        for line in read_jsonl(path):
            results.setdefault(line["custom_id"], line)
    log_state("collected", n_results=len(results))
    for task in TASKS:
        rows, _ = rows_and_evidence(task)
        for condition in CONDITIONS:
            events_path = RUN_DIR / f"task{task}_{condition}_events.jsonl"
            if events_path.exists():
                continue
            # 문항마다 응답을 형식 확인하고 기록한다. 형식 실패는 재시도하지 않는다.
            for position, row in enumerate(rows, start=1):
                line = results.get(f"task{task}|{condition}|{row['item_id']}", {})
                response = line.get("response") or {}
                body = response.get("body") or {}
                append_jsonl(RUN_DIR / f"task{task}_{condition}_attempts.jsonl",
                             {"item_id": row["item_id"], "task": task, "condition": condition, "attempt": 1,
                              "batch_line": line, "created_at": engine1.utc_now()})
                answer = output_text(body)
                try:
                    TASK[task]["check"](answer or "", len(row["input"]["eojeols"]))
                    status_, error = "parsed", None
                except ValueError as exc:
                    status_, error = "failed", f"{type(exc).__name__}: {exc}"
                if not line:
                    status_, error = "failed", "missing from batch output"
                append_jsonl(events_path, {"item_id": row["item_id"], "task": task, "condition": condition,
                                           "status": status_, "analysis": answer if status_ == "parsed" else None,
                                           "raw_answer": answer, "error": error, "http_status": response.get("status_code"),
                                           "usage": body.get("usage", {}), "created_at": engine1.utc_now()})
                print(f"[{engine1.utc_now()}] task{task} {condition} {position}/{len(rows)} {row['item_id']} {status_}",
                      flush=True)


def score() -> None:
    """Task metrics on the test split (reads gold here only) plus token cost."""
    out = []
    for task in TASKS:
        rows, _ = rows_and_evidence(task)
        gold = {r["item_id"]: r for r in read_jsonl(TASK[task]["data"] / f"gold_{SPLIT}.jsonl")}
        for condition in CONDITIONS:
            events = {e["item_id"]: e for e in read_jsonl(RUN_DIR / f"task{task}_{condition}_events.jsonl")}
            line = {"task": task, "condition": condition, "items": len(events),
                    "format_fail": sum(e["status"] != "parsed" for e in events.values())}
            # 과업별 지표. 형식 실패는 빈 예측(0점)이다.
            if task == 1:
                words = full = 0.0
                for r in rows:
                    n = len(r["input"]["eojeols"])
                    g = parse_analysis(json.dumps(gold[r["item_id"]]["analyses"], ensure_ascii=False), expected_words=n)
                    a = events[r["item_id"]].get("analysis")
                    s = score_words(g, parse_analysis(a, expected_words=n)) if a else {"word_full_accuracy": 0.0}
                    words += n
                    full += s["word_full_accuracy"] * n
                line["word_full_accuracy"] = round(full / words, 4)
            else:
                agg = eval2.aggregate([eval2.score_item(events[r["item_id"]].get("analysis") or "",
                                                        list(zip(gold[r["item_id"]]["heads"], gold[r["item_id"]]["labels"])))
                                       for r in rows])
                line.update({k: round(agg[k], 4) for k in ("uas", "las", "exact_match")})
            usage = [e.get("usage") or {} for e in events.values()]
            tin = sum(u.get("input_tokens", 0) for u in usage)
            cached = sum((u.get("input_tokens_details") or {}).get("cached_tokens", 0) for u in usage)
            tout = sum(u.get("output_tokens", 0) for u in usage)
            line.update({"input_tokens": tin, "cached_tokens": cached, "output_tokens": tout,
                         "cost_usd": round(((tin - cached) * PRICE["input"] + cached * PRICE["cached_input"]
                                            + tout * PRICE["output"]) / 1e6, 2)})
            out.append(line)
            print(line, flush=True)
    (RUN_DIR / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("total cost USD", round(sum(r["cost_usd"] for r in out), 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("build", "split", "drive", "collect", "score"), required=True)
    parser.add_argument("--model", choices=("sol", "astra"), default="sol")
    parser.add_argument("--repeat", default="")
    args = parser.parse_args()
    # --model, --repeat은 모듈 맨 위에서 '--model=astra' 꼴로 이미 읽었다. 띄어 쓴 꼴은 거기서 읽히지 않으므로 막는다.
    if (args.model, args.repeat) != (MODEL_KEY, REPEAT):
        raise SystemExit("write --model=astra / --repeat=N with '=' (the space form is not read)")
    stage = args.stage
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    {"build": build, "split": split, "drive": drive, "collect": collect, "score": score}[stage]()


if __name__ == "__main__":
    main()

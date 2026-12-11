#!/usr/bin/env python3
"""OpenAI Batch run of the Task 3 (named entities) frontier comparison: Vanilla vs RAG on the test split.

Same settings as the Tasks 1-3 frontier run (scripts/frontier_batch.py): gpt-5.6-sol, reasoning
none, temperature 0, Batch API (cheapest tier), the frozen Task 3 prompt and the same frozen
evidence the local RAG conditions read. One attempt per item (no format retry), as before.

Stages (idempotent; state appended to batch_state.jsonl):
    build    write requests.jsonl (condition x item) and freeze config.json
    split    cut requests.jsonl into parts under the enqueued-token limit
    drive    submit parts one at a time, wait, download outputs (resumable)
    collect  write per-condition attempts/events, one progress line per item
    score    score against test gold (reads gold here only) and token cost -> summary.json
split and drive first check that requests.jsonl equals what the code builds now, and drive checks
that the split record and each part file belong to that requests.jsonl; otherwise they stop.

    PYTHONPATH=src .venv/bin/python scripts/task3_frontier_batch.py --stage build --condition=vanilla
    (then --stage split / drive / collect / score with the same --condition=...)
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

from annotation_experiment import task3_evaluation as evaluation  # noqa: E402
from annotation_experiment.task1_engine_v2 import git_commit, utc_now  # noqa: E402
from annotation_experiment.task1_morphology_v2 import append_jsonl, read_jsonl, sha256_file  # noqa: E402
from annotation_experiment.task3_data import DATA_DIR  # noqa: E402
from annotation_experiment.task3_engine import EVIDENCE_DIR, EXPERIMENT_NAME, load_evidence, load_gold  # noqa: E402
from annotation_experiment.task3_prompt import PROMPT_SHA256, make_messages, parse_mentions  # noqa: E402

# --model=astra: GPT-6 Astra 참고 칸. 추론을 끌 수 없어 effort low(최소), temperature는
# 받지 않아 API 기본값. 추론 토큰이 출력 상한에 들어가므로 상한을 넉넉히 둔다.
MODEL_KEY = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--model=")), "sol")
if MODEL_KEY == "astra":
    MODEL, EFFORT, TEMPERATURE = "gpt-6-astra", "low", None
else:
    MODEL, EFFORT, TEMPERATURE = "gpt-5.6-sol", "none", 0
SPLIT = "test"
# 조건마다 별도 배치 run(폴더)으로 돈다. vanilla_rag는 지침 증거가 동결된 뒤에만 가능하다.
CONDITION = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--condition=")), "vanilla")
assert CONDITION in ("vanilla", "vanilla_rag"), CONDITION
CONDITIONS = (CONDITION,)
MAX_OUTPUT_TOKENS = 8192 if MODEL_KEY == "astra" else 1536
# Batch 단가(1M 토큰당 USD). 출처: https://developers.openai.com/api/docs/pricing (Sol 2026-10-11, Astra 2026-10-25 조회)
PRICE = ({"input": 5.00, "cached_input": 0.50, "output": 25.00} if MODEL_KEY == "astra"
         else {"input": 2.00, "cached_input": 0.20, "output": 10.00})
API = "https://api.openai.com/v1"
PART_TOKEN_LIMIT = 1_100_000
TOKENS_PER_CHAR = 0.66
REQUEST_OVERHEAD_TOKENS = 16
POLL_SECONDS = 300
# --repeat=N: 같은 요청을 다시 보내는 반복 실행. 폴더 이름에 _r<N>이 붙고, 주지 않으면 첫 회 폴더다.
# 결정적 출력이 보장되지 않는 GPT-6 Astra의 회차 간 변동을 재는 데 쓴다.
REPEAT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--repeat=")), "")
RUN_DIR = (ROOT / "runs" / "task3" / EXPERIMENT_NAME / "frontier"
           / (f"{MODEL}-{EFFORT}" + (f"-t{TEMPERATURE}" if TEMPERATURE is not None else ""))
           / (SPLIT + (f"_r{REPEAT}" if REPEAT else "")) / CONDITION)
STATE = RUN_DIR / "batch_state.jsonl"


def api_key() -> str:
    """OPENAI_API_KEY from .env; never printed or logged."""
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("OPENAI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    raise RuntimeError("OPENAI_API_KEY not found in .env")


def headers() -> dict:
    """Authorization header for one request."""
    return {"Authorization": f"Bearer {api_key()}"}


def log_state(event: str, **fields) -> None:
    """Append one UTC-stamped record to the batch state log."""
    append_jsonl(STATE, {"event": event, "created_at": utc_now(), **fields})


def states(event: str, part: int | None = None) -> list[dict]:
    """All state records of one kind (optionally of one part), oldest first."""
    rows = read_jsonl(STATE) if STATE.exists() else []
    return [r for r in rows if r["event"] == event and (part is None or r.get("part") == part)]


def request_text() -> tuple[str, list[dict]]:
    """The requests.jsonl text this code builds from the frozen inputs and evidence, and its lines."""
    rows = read_jsonl(DATA_DIR / f"inputs_{SPLIT}.jsonl")
    evidence = load_evidence(SPLIT) if CONDITION.endswith("_rag") else None
    lines = []
    # 조건 × 문항마다 요청 한 줄. custom_id로 결과를 되찾는다.
    for condition in CONDITIONS:
        for row in rows:
            text = evidence[row["item_id"]]["evidence_text"] if condition.endswith("_rag") else None
            body = {"model": MODEL, "input": make_messages(row["input"]["eojeols"], text),
                    "reasoning": {"effort": EFFORT}, "max_output_tokens": MAX_OUTPUT_TOKENS, "store": False}
            # 추론을 켠 모델은 temperature를 받지 않는다(HTTP 400).
            if TEMPERATURE is not None:
                body["temperature"] = TEMPERATURE
            lines.append({"custom_id": f"task3|{condition}|{row['item_id']}", "method": "POST",
                          "url": "/v1/responses", "body": body})
    return "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), lines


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
    path = RUN_DIR / "requests.jsonl"
    evidence = CONDITION.endswith("_rag")
    text, lines = request_text()
    # 폴더에 요청 파일이 이미 있으면, 지금 코드·입력·제시 조항으로 만든 요청과 바이트까지 같을 때만 그대로 쓴다.
    # 다르면(예: 다른 제시 조항 파일로 만든 예전 요청) 멈춘다. 새 실행은 새 폴더에서 한다.
    if path.exists():
        if path.read_bytes() != text.encode("utf-8"):
            raise SystemExit(f"{path} differs from the requests this code builds now; use a new run folder")
        print("requests already built (identical):", path)
        return
    path.write_text(text, encoding="utf-8")
    config = {"model": MODEL, "effort": EFFORT, "temperature": TEMPERATURE, "split": SPLIT, "tier": "batch",
              "price_per_1m": PRICE, "max_output_tokens": MAX_OUTPUT_TOKENS, "n_requests": len(lines),
              "requests_sha256": sha256_file(path), "prompt_sha256": PROMPT_SHA256,
              "evidence_manifest_sha256": sha256_file(EVIDENCE_DIR / "manifest.json") if evidence else None,
              "condition": CONDITION, "git_commit": git_commit()}
    (RUN_DIR / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    est = sum(int(sum(len(m["content"]) for m in l["body"]["input"]) * TOKENS_PER_CHAR) for l in lines)
    log_state("built", n_requests=len(lines), est_input_tokens=est)
    print(f"built {len(lines)} requests; estimated input {est:,} tokens "
          f"(~${est * PRICE['input'] / 1e6:.2f} before output and caching) -> {path}")


def split() -> None:
    """Write parts/part_NNN.jsonl, each under PART_TOKEN_LIMIT estimated input tokens."""
    requests_sha256 = check_requests()
    if states("split"):
        print("already split:", split_record(requests_sha256)["n_parts"], "parts")
        return
    (RUN_DIR / "parts").mkdir(exist_ok=True)
    parts, current, used = [], [], 0
    # 요청을 순서대로 담다가 상한을 넘기면 새 묶음을 연다.
    for line in read_jsonl(RUN_DIR / "requests.jsonl"):
        cost = int(sum(len(m["content"]) for m in line["body"]["input"]) * TOKENS_PER_CHAR) + REQUEST_OVERHEAD_TOKENS
        if current and used + cost > PART_TOKEN_LIMIT:
            parts.append(current)
            current, used = [], 0
        current.append(line)
        used += cost
    if current:
        parts.append(current)
    part_sha256 = []
    for index, lines in enumerate(parts):
        path = RUN_DIR / "parts" / f"part_{index:03d}.jsonl"
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
        part_sha256.append(sha256_file(path))
    log_state("split", n_parts=len(parts), sizes=[len(lines) for lines in parts],
              requests_sha256=requests_sha256, part_sha256=part_sha256)
    print(f"split into {len(parts)} parts:", [len(lines) for lines in parts])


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
        print(f"[{utc_now()}] POST retry {attempt}/{tries - 1} after {error}", flush=True)
        time.sleep(30 * attempt)


def create_part(index: int) -> str:
    """Upload one part and create its batch; returns the batch id."""
    path = RUN_DIR / "parts" / f"part_{index:03d}.jsonl"
    check_part(path, index)
    with path.open("rb") as handle:
        r = post_with_retry(f"{API}/files", resend_unanswered=True, timeout=600,
                            files={"file": (path.name, handle.read())}, data={"purpose": "batch"})
    log_state("part_uploaded", part=index, status_code=r.status_code, response=r.json())
    r.raise_for_status()
    r = post_with_retry(f"{API}/batches", resend_unanswered=False, timeout=120,
                        json={"input_file_id": r.json()["id"], "endpoint": "/v1/responses", "completion_window": "24h",
                              "metadata": {"run": RUN_DIR.relative_to(ROOT).as_posix(), "part": str(index)}})
    log_state("part_created", part=index, status_code=r.status_code, batch_id=r.json().get("id"), response=r.json())
    r.raise_for_status()
    return r.json()["id"]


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
        print(f"[{utc_now()}] GET retry {attempt}/{tries - 1} after {error}", flush=True)
        time.sleep(30 * attempt)


def drive() -> None:
    """Submit parts one at a time and wait for each; download outputs. Safe to restart."""
    n_parts = split_record(check_requests())["n_parts"]
    # 묶음을 차례로 처리한다. 끝난 묶음은 건너뛰고, 진행 중인 묶음은 이어서 기다린다.
    for index in range(n_parts):
        if states("part_done", index):
            continue
        failed = {r["batch_id"] for r in states("part_failed", index)}
        created = [r for r in states("part_created", index) if r.get("batch_id") and r["batch_id"] not in failed]  # 거절된 생성(batch_id 없음)은 뺀다
        batch_id = created[-1]["batch_id"] if created else create_part(index)
        while True:
            batch = get_with_retry(f"{API}/batches/{batch_id}", 120).json()
            state = batch.get("status")
            print(f"[{utc_now()}] part {index + 1}/{n_parts} {batch_id} {state} {batch.get('request_counts')}",
                  flush=True)
            if state == "completed":
                # 성공·오류 파일을 내려받아 묶음 폴더에 둔다.
                for key, name in (("output_file_id", f"output_{index:03d}.jsonl"),
                                  ("error_file_id", f"errors_{index:03d}.jsonl")):
                    if batch.get(key):
                        r = get_with_retry(f"{API}/files/{batch[key]}/content", 600)
                        (RUN_DIR / "parts" / name).write_bytes(r.content)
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


def output_text(body: dict) -> str | None:
    """Concatenated output_text of a Responses API body."""
    texts = [c.get("text", "") for item in body.get("output", []) if item.get("type") == "message"
             for c in item.get("content", []) if c.get("type") == "output_text"]
    return "".join(texts) if texts else None


def collect() -> None:
    """Write per-condition attempts + events from the downloaded parts, one progress line per item."""
    if not states("all_parts_done"):
        raise SystemExit("parts not all done; run --stage drive first")
    results = {}
    # 모든 묶음의 성공·실패 파일을 custom_id별로 모은다.
    for path in sorted((RUN_DIR / "parts").glob("output_*.jsonl")) + sorted((RUN_DIR / "parts").glob("errors_*.jsonl")):
        for line in read_jsonl(path):
            results.setdefault(line["custom_id"], line)
    rows = read_jsonl(DATA_DIR / f"inputs_{SPLIT}.jsonl")
    for condition in CONDITIONS:
        events_path = RUN_DIR / f"{condition}_events.jsonl"
        if events_path.exists():
            continue
        # 문항마다 형식만 확인해 기록한다. 형식 실패는 재시도하지 않는다.
        for position, row in enumerate(rows, start=1):
            line = results.get(f"task3|{condition}|{row['item_id']}", {})
            response = line.get("response") or {}
            body = response.get("body") or {}
            append_jsonl(RUN_DIR / f"{condition}_attempts.jsonl", {"item_id": row["item_id"], "condition": condition,
                                                                   "attempt_index": 0, "batch_line": line,
                                                                   "created_at": utc_now()})
            answer = output_text(body)
            try:
                parse_mentions(answer or "", len(row["input"]["eojeols"]))
                status, error = "parsed", None
            except ValueError as exc:
                status, error = "failed", f"{type(exc).__name__}: {exc}"
            if not line:
                status, error = "failed", "missing from batch output"
            append_jsonl(events_path, {"item_id": row["item_id"], "condition": condition, "status": status,
                                                                              "analysis": answer if status == "parsed" else None, "raw_answer": answer,
                                       "error": error, "http_status": response.get("status_code"),
                                       "usage": body.get("usage", {}), "prompt_sha256": PROMPT_SHA256,
                                       "created_at": utc_now()})
            print(f"[{utc_now()}] task3 frontier {condition} {position}/{len(rows)} {row['item_id']} {status}", flush=True)


def score() -> None:
    """Task metrics on the test split (gold read here only) plus token cost."""
    rows = read_jsonl(DATA_DIR / f"inputs_{SPLIT}.jsonl")
    gold = load_gold(SPLIT)
    out = []
    for condition in CONDITIONS:
        events = {e["item_id"]: e for e in read_jsonl(RUN_DIR / f"{condition}_events.jsonl")}
        agg = evaluation.aggregate([evaluation.score_item(events[r["item_id"]].get("analysis") or "",
                                                          gold[r["item_id"]], r["input"]["eojeols"]) for r in rows])
        usage = [e.get("usage") or {} for e in events.values()]
        tin = sum(u.get("input_tokens", 0) for u in usage)
        cached = sum((u.get("input_tokens_details") or {}).get("cached_tokens", 0) for u in usage)
        tout = sum(u.get("output_tokens", 0) for u in usage)
        line = {"condition": condition, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in agg.items()},
                "input_tokens": tin, "cached_tokens": cached, "output_tokens": tout,
                "cost_usd": round(((tin - cached) * PRICE["input"] + cached * PRICE["cached_input"]
                                   + tout * PRICE["output"]) / 1e6, 2)}
        out.append(line)
        print(line, flush=True)
    (RUN_DIR / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    """Run one stage."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("build", "split", "drive", "collect", "score"), required=True)
    parser.add_argument("--condition", choices=("vanilla", "vanilla_rag"), default="vanilla")  # 모듈 맨 위에서 이미 읽었다
    parser.add_argument("--model", choices=("sol", "astra"), default="sol")  # 모듈 맨 위에서 이미 읽었다
    parser.add_argument("--repeat", default="")  # 모듈 맨 위에서 이미 읽었다
    args = parser.parse_args()
    # 세 값은 모듈 맨 위에서 '--condition=vanilla_rag' 꼴로 이미 읽었다. 띄어 쓴 꼴은 거기서 읽히지 않으므로 막는다.
    if (args.condition, args.model, args.repeat) != (CONDITION, MODEL_KEY, REPEAT):
        raise SystemExit("write --condition=… / --model=astra / --repeat=N with '=' (the space form is not read)")
    stage = args.stage
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    {"build": build, "split": split, "drive": drive, "collect": collect, "score": score}[stage]()


if __name__ == "__main__":
    main()

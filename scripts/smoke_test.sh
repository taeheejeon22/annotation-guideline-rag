#!/usr/bin/env bash
# CPU-only run of the data side of the pipeline on invented sample data (no corpus, no model, no GPU).
#
#   1. write 100 invented sentences in the NIKL JSON layouts (sample_data/make_sample.py)
#   2. split and freeze the data of the three tasks (80 / 10 / 10 sentences instead of 10,000 / 1,250 / 1,250)
#   3. select guideline clauses for Task 2 and freeze the RAG evidence (with an invented guideline file)
#   4. build prompts, score the gold annotation as an answer (100%) and a cut-off answer (format failure)
#
# Everything runs in a temporary copy, so the repository is not touched.
#
#   pip install -e . ijson && bash scripts/smoke_test.sh
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cp -R "$REPO/src" "$REPO/scripts" "$REPO/RAG" "$REPO/sample_data" "$WORK/"
# 저장소에 실제 지침 조항 파일을 만들어 두었어도 복사본에서는 빼고 가상 지침을 쓴다.
rm -f "$WORK"/RAG/*_guideline_chunks*.jsonl "$WORK"/RAG/task_3/*_guideline_chunks*.jsonl "$WORK"/RAG/segmentation/*.jsonl
cd "$WORK"

export PYTHONPATH=src
export ANNOTATION_SPLIT_LIMITS='{"train": 80, "dev": 10, "test": 10}'
PY="${PYTHON:-python3}"

"$PY" sample_data/make_sample.py .
"$PY" scripts/prepare_task1_data_v3.py > /dev/null
"$PY" scripts/prepare_task2_data.py > /dev/null
"$PY" scripts/prepare_task3_data.py > /dev/null
echo "data prepared: $(wc -l < data/task1/morphology-written-v3-json-eojeols/inputs_test.jsonl | tr -d " ") test items per task"
"$PY" scripts/build_evidence_sft_data.py --task 2
"$PY" scripts/smoke_check.py

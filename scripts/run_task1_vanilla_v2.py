#!/usr/bin/env python3
"""Run only Task 1 Vanilla inference for every selected model on one GPU (v2).

실행:
    PYTHONPATH=src nohup python scripts/run_task1_vanilla_v2.py --gpu 1 --models qwen38_27b > run_task1_vanilla_qwen.log 2>&1 &
    인자를 생략하면 GPU_ID와 SELECTED_MODEL_KEYS를 쓴다.
로그 확인:
    tail -f run_task1_vanilla_v2.log

v1과 달리 조건이 끝날 때마다 item CSV, 오류 분석 CSV, 누적 결과표
(results/task1_results.csv / .xlsx)가 함께 갱신된다.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

# 기본값: 비어 있는 물리 GPU와 Vanilla를 실행할 모델. --gpu/--models로 덮어쓸 수 있다.
GPU_ID = "0"
SELECTED_MODEL_KEYS = (
    "gemma4_12b",
    "qwen38_27b",
)



def parse_args() -> argparse.Namespace:
    """Read optional GPU/model overrides; must run before torch is imported."""
    parser = argparse.ArgumentParser(description="Task 1 Vanilla inference")
    parser.add_argument("--gpu", default=GPU_ID, help="physical GPU index")
    parser.add_argument("--models", nargs="+", default=list(SELECTED_MODEL_KEYS),
                        help="model keys to run in order")
    return parser.parse_args()


ARGS = parse_args()
# torch/unsloth import 전에 GPU와 host model cache를 고정한다.
os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.gpu
os.environ.setdefault("HF_HOME", "/llm/huggingface")
os.environ.setdefault("HF_HUB_CACHE", "/llm/huggingface/hub")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment.task1_engine_v2 import (  # noqa: E402
    check_protocol,
    gpu_preflight,
    run_vanilla,
    save_condition_evaluation,
    save_ready_pair_evaluations,
    validate_selection,
)
from annotation_experiment.task1_reporting_v2 import comparison_table  # noqa: E402


def main() -> int:
    """Validate frozen data, then run and export each Vanilla model."""
    model_keys = tuple(ARGS.models)
    validate_selection(model_keys)
    check_protocol()
    gpu_preflight()
    # 한 GPU에서 Vanilla 조건을 모델별로 순차 실행한다.
    for model_key in model_keys:
        print(f"=== Vanilla: {model_key} on physical GPU {ARGS.gpu} ===", flush=True)
        run_vanilla(model_key)
        # 조건이 끝나는 즉시 CSV와 누적 결과표를 갱신해, 다음 모델이 도는 동안에도 확인할 수 있게 한다.
        save_condition_evaluation(model_key, "vanilla")
        # 완료된 조건끼리의 짝 비교를 모두 갱신한다(sft, vanilla_rag, sft_rag 포함).
        save_ready_pair_evaluations(model_key)
    # 마지막에 누적 결과표 전체를 한 번 더 보여 준다.
    print("\n=== 누적 결과표 (results/task1_results.csv) ===", flush=True)
    print(comparison_table().to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

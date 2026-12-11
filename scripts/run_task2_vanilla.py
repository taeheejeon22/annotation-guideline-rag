#!/usr/bin/env python3
"""Run only Task 2 (dependency parsing) Vanilla inference for every selected model.

실행 (모델 둘을 GPU 두 장에 나눠 병렬로 돌리는 것이 기본 운용):
    PYTHONPATH=src nohup python scripts/run_task2_vanilla.py --gpu 0 --models gemma4_12b > run_task2_vanilla_gemma.log 2>&1 &
    PYTHONPATH=src nohup python scripts/run_task2_vanilla.py --gpu 1 --models qwen38_27b > run_task2_vanilla_qwen.log 2>&1 &
인자를 생략하면 아래 GPU_ID와 SELECTED_MODEL_KEYS를 쓴다(한 GPU에서 순차 실행).
로그 확인:
    tail -f run_task2_vanilla_gemma.log

SFT는 실행하지 않는다. 같은 모델의 SFT 로그가 완전하면 대응 CSV도 저장된다.
생성마다 top-k logprob이 runs/.../logprobs/ 에 sidecar로 기록된다.
데이터가 없으면 먼저 `PYTHONPATH=src python scripts/prepare_task2_data.py`를 한 번 실행한다.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

# 기본값: 비어 있는 물리 GPU와 Vanilla를 실행할 모델.
GPU_ID = "0"
SELECTED_MODEL_KEYS = (
    "gemma4_12b",
    "qwen38_27b",
)


def parse_args() -> argparse.Namespace:
    """Read optional GPU/model overrides; must run before torch is imported."""
    parser = argparse.ArgumentParser(description="Task 2 Vanilla inference")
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

from annotation_experiment import task2_engine as engine  # noqa: E402
from annotation_experiment.task2_reporting import comparison_table  # noqa: E402


def main() -> int:
    """Validate frozen data, then run and export each Vanilla model."""
    model_keys = tuple(ARGS.models)
    engine.validate_selection(model_keys)
    engine.check_protocol()
    engine.gpu_preflight()
    # 한 GPU에서 Vanilla 추론을 모델별로 순차 실행한다.
    for model_key in model_keys:
        print(f"=== Task 2 Vanilla: {model_key} on physical GPU {ARGS.gpu} ===", flush=True)
        engine.run_vanilla(model_key)
        # 조건이 끝나는 즉시 CSV와 누적 결과표를 갱신한다.
        engine.save_condition_evaluation(model_key, "vanilla")
        # SFT 로그도 완전하면 대응 비교 CSV를 남긴다(아니면 조용히 건너뛴다).
        engine.save_pair_evaluation_if_ready(model_key)
    # 마지막에 누적 결과표 전체를 한 번 더 보여 준다.
    print("\n=== 누적 결과표 (results/task2_results.csv) ===", flush=True)
    print(comparison_table().to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Task 3 (named entities) runner: row check, smoke, training, inference, scoring/export.

Stages (one model per call; give each GPU its own process):
    check   CPU only: pretokenize train/dev for --adapter and verify every row (mask fix)
    smoke   train --smoke-steps steps on the longest rows, report peak VRAM, keep nothing
    train   train the --adapter (sft | raft) from the base model; skips an existing adapter
    eval    run --conditions on --split (resumable; base / sft / raft each loaded once)
    export  score every logged condition and write CSVs + results/task3_results.csv (no GPU)

    PYTHONPATH=src .venv/bin/python scripts/run_task3.py --stage check --model gemma4_12b --adapter sft
    PYTHONPATH=src .venv/bin/python scripts/run_task3.py --stage train --model gemma4_12b --adapter raft --gpu 0
    PYTHONPATH=src .venv/bin/python scripts/run_task3.py --stage eval  --model gemma4_12b --split test --gpu 0
    PYTHONPATH=src .venv/bin/python scripts/run_task3.py --stage export --model gemma4_12b --split test

Long jobs: launch through scripts/run_task3_queue.sh (setsid nohup, survives closing the editor).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

CONDITION_NAMES = ("vanilla", "vanilla_rag", "sft", "sft_rag", "raft", "raft_rag")


def parse_args() -> argparse.Namespace:
    """Stage, model, GPU and stage options; parsed before torch is imported."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("check", "smoke", "train", "eval", "export"), required=True)
    parser.add_argument("--model", choices=("gemma4_12b", "qwen38_27b"), required=True)
    parser.add_argument("--gpu", default="0", help="physical GPU index")
    parser.add_argument("--adapter", choices=("sft", "raft"), help="check / smoke / train")
    parser.add_argument("--split", choices=("dev", "test"), default="test", help="eval / export")
    parser.add_argument("--conditions", nargs="+", choices=CONDITION_NAMES, default=list(CONDITION_NAMES),
                        help="eval: conditions to run (missing adapters abort before loading)")
    parser.add_argument("--smoke-steps", type=int, default=3)
    args = parser.parse_args()
    if args.stage in ("check", "smoke", "train") and not args.adapter:
        parser.error("--adapter is required for check / smoke / train")
    return args


ARGS = parse_args()
# torch/unsloth import 전에 GPU와 모델 캐시(HF_HOME)를 고정한다.
os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.gpu
os.environ.setdefault("HF_HOME", str(Path.home() / "llm-models" / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
# unsloth는 dataset_num_proc=1도 Pool(1)로 돌려 패치 객체 pickle에 실패한다. 0이 단일 프로세스다.
os.environ.setdefault("UNSLOTH_DATASET_NUM_PROC", "0")
# 단편화로 인한 OOM 방지(이 설정이 없으면 Qwen RAFT가 2,500스텝 근처에서 3.58 GiB 할당에 실패했다).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment import task3_engine as engine  # noqa: E402


def gpu_preflight() -> None:
    """Exactly one visible CUDA GPU, before any model is loaded."""
    import platform
    import torch
    assert torch.cuda.is_available(), "CUDA GPU required"
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected exactly 1 visible GPU, saw {torch.cuda.device_count()}")
    print({"gpu": torch.cuda.get_device_name(0), "physical_index": ARGS.gpu,
           "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
           "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version()}, flush=True)


def main() -> int:
    """Run one stage for one model."""
    engine.validate_selection((ARGS.model,))
    engine.check_protocol()
    if ARGS.stage == "check":
        engine.check_training_rows(ARGS.model, ARGS.adapter)
    elif ARGS.stage == "export":
        # 변형 실행(시드·소규모·증거 변형)은 결과표를 건드리지 않고 채점만 한다.
        (engine.score if engine.IS_VARIANT else engine.export)(ARGS.model, ARGS.split)
    else:
        gpu_preflight()
        if ARGS.stage in ("smoke", "train"):
            engine.train_adapter(ARGS.model, ARGS.adapter, ARGS.smoke_steps if ARGS.stage == "smoke" else 0)
        else:
            engine.run_conditions(ARGS.model, list(ARGS.conditions), ARGS.split)
            # 조건이 끝나면 곧바로 채점·CSV를 갱신한다(GPU 불필요, 언제든 다시 만들 수 있다).
            (engine.score if engine.IS_VARIANT else engine.export)(ARGS.model, ARGS.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

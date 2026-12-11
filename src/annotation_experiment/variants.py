"""Training-size variants shared by Tasks 1-3: nested training subsets.

Used to see how the SFT / guideline-RAG comparison changes with less training data (1,000 and
5,000 sentences). Smaller training sets are drawn from the frozen 10,000-row training file with one fixed
permutation, so the sets are nested (10,000 contains 5,000 contains 1,000) and differences
between sizes are not confounded by which sentences were drawn.
"""

from __future__ import annotations

import random

# 부분집합을 고르는 순열의 시드. 학습 시드와 무관하게 고정한다(규모 간 포함 관계 유지).
SUBSET_SEED = 20261115


def nested_subset(rows: list, n: int) -> list:
    """First n rows of one fixed permutation of rows, returned in the original file order.

    n == 0 (or n >= len(rows)) returns rows unchanged, which keeps every existing run identical.
    """
    if not n or n >= len(rows):
        return rows
    order = list(range(len(rows)))
    random.Random(SUBSET_SEED).shuffle(order)
    keep = set(order[:n])
    # 원래 파일 순서를 유지한다(학습 순서는 트레이너가 학습 시드로 다시 섞는다).
    return [row for index, row in enumerate(rows) if index in keep]


def host_adapter_dir(adapter_dir, mirror_root, host_hf_home):
    """Adapter folder whose base-model path exists on this machine.

    Adapters trained in a Docker container record the base model as
    /llm/huggingface/hub/..., a path that exists only inside the container. Loading them on
    the host then fails. When that is the case, this builds a mirror folder once: every file
    is a symlink to the original (weights stay byte-identical), except adapter_config.json,
    whose base_model_name_or_path is rewritten to the same snapshot in the host cache.
    The original adapter folder is never modified. Returns the folder to load.
    """
    import json
    from pathlib import Path as _Path
    adapter_dir, mirror_root, host_hf_home = _Path(adapter_dir), _Path(mirror_root), _Path(host_hf_home)
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    base = str(config.get("base_model_name_or_path", ""))
    if not base.startswith("/llm/huggingface/") or _Path(base).exists():
        return adapter_dir
    host_base = host_hf_home / base[len("/llm/huggingface/"):]
    assert host_base.is_dir(), f"host snapshot missing: {host_base}"
    mirror = mirror_root / adapter_dir.relative_to(adapter_dir.parents[3])
    if not (mirror / "adapter_config.json").exists():
        mirror.mkdir(parents=True, exist_ok=True)
        # 설정 파일만 고쳐 쓰고, 나머지 파일(가중치·토크나이저)은 원본을 가리키는 링크로 둔다.
        for item in adapter_dir.iterdir():
            if item.name != "adapter_config.json":
                (mirror / item.name).symlink_to(item.resolve())
        config["base_model_name_or_path"] = str(host_base)
        (mirror / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        (mirror / "MIRROR_README.txt").write_text(
            f"mirror of {adapter_dir} with base_model_name_or_path {base} -> {host_base}\n", encoding="utf-8")
    return mirror

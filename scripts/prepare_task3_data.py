#!/usr/bin/env python3
"""Generate the frozen Task 3 named-entity dataset under data/task3/ without running a model."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment.task3_data import prepare_dataset  # noqa: E402


def main() -> int:
    """Prepare or validate the standalone Task 3 dataset."""
    print(json.dumps(prepare_dataset(), ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from .utils import parse_tep_fault_id, read_json, scan_tep_dataset, write_json

def ExistingTEPSplit(dataset_dir: str | Path) -> dict[str, list[str]]:

    splits = scan_tep_dataset(dataset_dir)
    return {
        "train": [str(p) for p in splits["train"]],
        "test": [str(p) for p in splits["test"]],
        "_meta": {
            "strategy": "ExistingTEPSplit",
            "dataset_dir": str(Path(dataset_dir)),
            "n_train": len(splits["train"]),
            "n_test": len(splits["test"]),
        },
    }

def ExistingPreprocessedSplit(dataset_dir: str | Path) -> dict[str, list[str]]:

    dataset_dir = Path(dataset_dir)
    train = sorted((dataset_dir / "train").glob("*.npz"))
    test = sorted((dataset_dir / "test").glob("*.npz"))
    if not train or not test:
        raise FileNotFoundError(f"Missing preprocessed train/test .npz files under {dataset_dir}")
    return {
        "train": [str(p) for p in train],
        "test": [str(p) for p in test],
        "_meta": {
            "strategy": "ExistingPreprocessedSplit",
            "dataset_dir": str(dataset_dir),
            "n_train": len(train),
            "n_test": len(test),
        },
    }

def TrainSubSplit(
    train_files: list[str],
    historical_ratio: float = 0.6,
    *,
    seed: int = 42,
) -> dict:
    if not 0.0 < historical_ratio < 1.0:
        raise ValueError("historical_ratio must be in (0, 1)")

    groups: dict[int, list[str]] = defaultdict(list)
    for file_path in train_files:
        groups[parse_tep_fault_id(file_path)].append(str(file_path))

    rng = np.random.RandomState(seed)
    historical: list[str] = []
    streaming: list[str] = []

    for fault_id, files in sorted(groups.items()):
        files = sorted(files)
        n_files = len(files)
        if n_files == 1:
            historical.extend(files)
            continue

        n_hist = max(1, int(n_files * historical_ratio))
        n_hist = min(n_hist, n_files - 1)
        perm = rng.permutation(n_files)
        historical.extend([files[i] for i in perm[:n_hist]])
        streaming.extend([files[i] for i in perm[n_hist:]])

    return {
        "historical": sorted(historical),
        "streaming": sorted(streaming),
        "n_historical": len(historical),
        "n_streaming": len(streaming),
        "historical_ratio": float(historical_ratio),
        "seed": int(seed),
        "strategy": "TrainSubSplitByFault",
    }

def CachedTrainSubSplit(
    train_files: list[str],
    cache_path: str | Path,
    historical_ratio: float = 0.6,
    *,
    seed: int = 42,
) -> dict:

    cache_path = Path(cache_path)
    if cache_path.exists():
        return read_json(cache_path)
    result = TrainSubSplit(train_files, historical_ratio=historical_ratio, seed=seed)
    write_json(cache_path, result)
    return result

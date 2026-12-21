from __future__ import annotations

from pathlib import Path

import numpy as np

from .LabelConfigs import fault_name
from .RawConfigs import DEFAULT_RAW_CONFIG
from .utils import FEATURE_NAMES, IMAGE_FEATURE_NAMES, SCALAR_FEATURE_NAMES, load_tep_dat, parse_tep_fault_id, scan_tep_dataset

def process_tep_file(
    path: str | Path,
    *,
    split: str,
    output_dir: str | Path,
    window_size: int = 50,
    stride: int = 10,
    include_cwt: bool = True,
    raw_config=None,
) -> Path:
    path = Path(path)
    output_dir = Path(output_dir) / split
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_config = raw_config or DEFAULT_RAW_CONFIG

    fault_id = parse_tep_fault_id(path)
    sequence = load_tep_dat(path)
    data = {
        "sequence": sequence,
        "fault_id": fault_id,
        "fault_name": fault_name(fault_id),
        "source_file": str(path),
        "split": split,
        "window_size": window_size,
        "stride": stride,
        "include_cwt": include_cwt,
    }
    for op in raw_config:
        data = op(data)

    n_windows = int(data["features"].shape[0])
    window_ids = np.array([f"{path.stem}_w{i:04d}" for i in range(n_windows)])
    out_path = output_dir / f"{path.stem}.npz"
    payload = {
        "features": data["features"].astype(np.float32),
        "scalar_feature_tensor": data["scalar_feature_tensor"].astype(np.float32),
        "window_starts": data["window_starts"].astype(np.int32),
        "window_ids": window_ids,
        "timestamps": data["window_starts"].astype(np.int32),
        "sample_ids": window_ids,
        "labels": np.full(n_windows, fault_id, dtype=np.int32),
        "fault_ids": np.full(n_windows, fault_id, dtype=np.int32),
        "fault_names": np.array([fault_name(fault_id)] * n_windows),
        "variable_names": np.array([f"x{i}" for i in range(1, sequence.shape[1] + 1)]),
        "scalar_feature_names": np.array(SCALAR_FEATURE_NAMES),
        "image_feature_names": np.array(IMAGE_FEATURE_NAMES),
        "feature_names": np.array(FEATURE_NAMES),
        "source_file": np.array(str(path)),
        "split": np.array(split),
        "window_size": np.array(window_size, dtype=np.int32),
        "stride": np.array(stride, dtype=np.int32),
    }
    if data["cwt_images"] is not None:
        payload["cwt_images"] = data["cwt_images"].astype(np.float16)
    np.savez_compressed(out_path, **payload)
    return out_path

def preprocess_tep_dataset(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    window_size: int = 50,
    stride: int = 10,
    include_cwt: bool = True,
) -> dict:

    splits = scan_tep_dataset(dataset_dir)
    rows = []
    for split, files in splits.items():
        for path in files:
            out = process_tep_file(
                path,
                split=split,
                output_dir=output_dir,
                window_size=window_size,
                stride=stride,
                include_cwt=include_cwt,
            )
            rows.append({"split": split, "source": str(path), "output": str(out)})
    return {
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "window_size": window_size,
        "stride": stride,
        "include_cwt": include_cwt,
        "n_files": len(rows),
        "files": rows,
    }

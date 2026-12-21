from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as sio

from .LabelConfigs import fault_name
from .MFFConfigs import (
    ALL_FAULT_SETS,
    DEFAULT_N_VARS,
    DEFAULT_SPLIT_SEED,
    DEFAULT_STRIDE,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_WINDOW_SIZE,
    MFF_FAULT_INTERVALS,
    SET_TO_CASE,
    TRAIN_NORMAL_KEYS,
)
from .RawConfigs import DEFAULT_RAW_CONFIG
from .utils import FEATURE_NAMES, IMAGE_FEATURE_NAMES, SCALAR_FEATURE_NAMES

def matlab_intervals_to_mask(n_steps: int, intervals: Sequence[Tuple[int, int]]) -> np.ndarray:

    mask = np.zeros(int(n_steps), dtype=bool)
    for start, end in intervals:
        s = max(0, int(start) - 1)
        e = min(int(n_steps), int(end))
        if s < e:
            mask[s:e] = True
    return mask

def window_labels_from_mask(mask: np.ndarray, starts: np.ndarray, window_size: int, case_id: int) -> np.ndarray:

    labels = np.zeros(len(starts), dtype=np.int32)
    for i, start in enumerate(starts):
        s = int(start)
        e = min(len(mask), s + int(window_size))
        if e <= s:
            continue
        if float(mask[s:e].mean()) >= 0.5:
            labels[i] = int(case_id)
    return labels

def load_mff_sequence(mat_path: Path, key: str, n_vars: int = DEFAULT_N_VARS) -> np.ndarray:
    data = sio.loadmat(str(mat_path))
    if key not in data:
        raise KeyError(f"{key} not in {mat_path}; keys={[k for k in data if not k.startswith('_')]}")
    arr = np.asarray(data[key], dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix for {key}, got {arr.shape}")
    if arr.shape[1] < n_vars:
        raise ValueError(f"{key} has {arr.shape[1]} vars, need >= {n_vars}")
    return arr[:, : int(n_vars)]

def stratified_split_indices(
    labels: np.ndarray,
    *,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    seed: int = DEFAULT_SPLIT_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int32)
    rng = np.random.default_rng(int(seed))
    train_idx: List[int] = []
    test_idx: List[int] = []
    for lab in sorted(int(x) for x in np.unique(labels)):
        idxs = np.flatnonzero(labels == lab)
        rng.shuffle(idxs)
        n = int(len(idxs))
        if n == 0:
            continue
        if n == 1:

            train_idx.append(int(idxs[0]))
            continue
        n_train = int(round(n * float(train_ratio)))
        n_train = max(1, min(n - 1, n_train))
        train_idx.extend(int(i) for i in idxs[:n_train])
        test_idx.extend(int(i) for i in idxs[n_train:])
    return np.asarray(sorted(train_idx), dtype=np.int64), np.asarray(sorted(test_idx), dtype=np.int64)

def enforce_train_test_start_gap(
    starts: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    min_gap: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    starts = np.asarray(starts, dtype=np.int64)
    train_idx = np.asarray(train_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)
    if train_idx.size == 0 or test_idx.size == 0:
        return train_idx, test_idx, 0
    train_starts = np.sort(starts[train_idx])
    keep: List[int] = []
    dropped = 0
    for idx in test_idx.tolist():
        s = int(starts[int(idx)])
        pos = int(np.searchsorted(train_starts, s))
        conflict = False
        if pos < train_starts.size and abs(int(train_starts[pos]) - s) < int(min_gap):
            conflict = True
        if pos > 0 and abs(int(train_starts[pos - 1]) - s) < int(min_gap):
            conflict = True
        if conflict:
            dropped += 1
        else:
            keep.append(int(idx))
    return train_idx, np.asarray(keep, dtype=np.int64), int(dropped)

def min_train_test_start_gap(starts: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> Optional[int]:

    starts = np.asarray(starts, dtype=np.int64)
    train_idx = np.asarray(train_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)
    if train_idx.size == 0 or test_idx.size == 0:
        return None
    tr = np.sort(starts[train_idx])
    te = np.sort(starts[test_idx])

    i = j = 0
    best = int(abs(int(tr[0]) - int(te[0])))
    while i < tr.size and j < te.size:
        a, b = int(tr[i]), int(te[j])
        best = min(best, abs(a - b))
        if a < b:
            i += 1
        else:
            j += 1
    return int(best)

def _subset_payload(payload: dict, indices: np.ndarray, split: str) -> dict:
    indices = np.asarray(indices, dtype=np.int64)
    out = {}
    array_keys = [
        "features",
        "scalar_feature_tensor",
        "window_starts",
        "window_ids",
        "timestamps",
        "sample_ids",
        "labels",
        "fault_ids",
        "fault_names",
    ]
    if "cwt_images" in payload:
        array_keys.append("cwt_images")
    for key in array_keys:
        out[key] = payload[key][indices]
    for key in (
        "variable_names",
        "scalar_feature_names",
        "image_feature_names",
        "feature_names",
        "source_file",
        "window_size",
        "stride",
    ):
        out[key] = payload[key]
    out["split"] = np.array(split)
    return out

def extract_sequence_windows(
    sequence: np.ndarray,
    *,
    stem: str,
    per_step_fault_ids: np.ndarray,
    window_size: int = DEFAULT_WINDOW_SIZE,
    stride: int = DEFAULT_STRIDE,
    include_cwt: bool = True,
    source_file: str = "",
) -> dict:

    print(f"[preprocess] extract {stem} shape={sequence.shape} ...", flush=True)
    data = {
        "sequence": sequence,
        "fault_id": 0,
        "fault_name": fault_name(0),
        "source_file": source_file or stem,
        "split": "all",
        "window_size": window_size,
        "stride": stride,
        "include_cwt": include_cwt,
    }
    for op in DEFAULT_RAW_CONFIG:
        data = op(data)

    starts = data["window_starts"].astype(np.int32)
    n_windows = int(data["features"].shape[0])
    labels = np.zeros(n_windows, dtype=np.int32)
    for i, start in enumerate(starts):
        s = int(start)
        e = min(len(per_step_fault_ids), s + int(window_size))
        chunk = per_step_fault_ids[s:e]
        if len(chunk) == 0:
            continue
        vals, counts = np.unique(chunk, return_counts=True)
        labels[i] = int(vals[int(np.argmax(counts))])

    window_ids = np.array([f"{stem}_w{i:04d}" for i in range(n_windows)])
    names = np.array([fault_name(int(fid)) for fid in labels])
    payload = {
        "features": data["features"].astype(np.float32),
        "scalar_feature_tensor": data["scalar_feature_tensor"].astype(np.float32),
        "window_starts": starts,
        "window_ids": window_ids,
        "timestamps": starts.copy(),
        "sample_ids": window_ids,
        "labels": labels,
        "fault_ids": labels.copy(),
        "fault_names": names,
        "variable_names": np.array([f"x{i}" for i in range(1, sequence.shape[1] + 1)]),
        "scalar_feature_names": np.array(SCALAR_FEATURE_NAMES),
        "image_feature_names": np.array(IMAGE_FEATURE_NAMES),
        "feature_names": np.array(FEATURE_NAMES),
        "source_file": np.array(source_file or stem),
        "split": np.array("all"),
        "window_size": np.array(window_size, dtype=np.int32),
        "stride": np.array(stride, dtype=np.int32),
    }
    if data["cwt_images"] is not None:
        payload["cwt_images"] = data["cwt_images"].astype(np.float16)
    return payload

def write_split_npz(payload: dict, indices: np.ndarray, *, split: str, stem: str, output_dir: Path) -> Optional[Path]:
    if indices is None or len(indices) == 0:
        return None
    split_dir = Path(output_dir) / split
    split_dir.mkdir(parents=True, exist_ok=True)
    out_path = split_dir / f"{stem}.npz"
    subset = _subset_payload(payload, indices, split)
    np.savez_compressed(out_path, **subset)
    print(f"[preprocess] wrote {out_path} n_windows={len(indices)}", flush=True)
    return out_path

def process_sequence_random_split(
    sequence: np.ndarray,
    *,
    stem: str,
    output_dir: Path,
    per_step_fault_ids: np.ndarray,
    window_size: int = DEFAULT_WINDOW_SIZE,
    stride: int = DEFAULT_STRIDE,
    include_cwt: bool = True,
    source_file: str = "",
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    seed: int = DEFAULT_SPLIT_SEED,
) -> List[dict]:

    if int(stride) < int(window_size):
        raise ValueError(
            f"Leakage-free protocol requires stride >= window_size, got "
            f"window_size={window_size}, stride={stride}"
        )
    payload = extract_sequence_windows(
        sequence,
        stem=stem,
        per_step_fault_ids=per_step_fault_ids,
        window_size=window_size,
        stride=stride,
        include_cwt=include_cwt,
        source_file=source_file,
    )

    stem_seed = int(seed) + int(hashlib.md5(stem.encode("utf-8")).hexdigest()[:8], 16) % 10_000_000
    train_idx, test_idx = stratified_split_indices(
        payload["labels"], train_ratio=train_ratio, seed=stem_seed
    )
    train_idx, test_idx, n_dropped = enforce_train_test_start_gap(
        payload["window_starts"],
        train_idx,
        test_idx,
        min_gap=int(window_size),
    )
    gap = min_train_test_start_gap(payload["window_starts"], train_idx, test_idx)
    if gap is not None and gap < int(window_size):
        raise RuntimeError(
            f"{stem}: train/test start gap {gap} < window_size {window_size} after enforcement"
        )
    rows: List[dict] = []
    for split, idxs in (("train", train_idx), ("test", test_idx)):
        path = write_split_npz(payload, idxs, split=split, stem=stem, output_dir=output_dir)
        if path is not None:
            labs = payload["labels"][idxs]
            rows.append(
                {
                    "split": split,
                    "source": source_file or stem,
                    "stem": stem,
                    "output": str(path),
                    "n_windows": int(len(idxs)),
                    "label_counts": {int(k): int(v) for k, v in zip(*np.unique(labs, return_counts=True))},
                    "n_dropped_test_for_gap": int(n_dropped) if split == "test" else 0,
                    "min_train_test_start_gap": gap,
                }
            )
    return rows

def process_sequence_to_npz(
    sequence: np.ndarray,
    *,
    split: str,
    stem: str,
    output_dir: Path,
    per_step_fault_ids: np.ndarray,
    window_size: int = DEFAULT_WINDOW_SIZE,
    stride: int = DEFAULT_STRIDE,
    include_cwt: bool = True,
    source_file: str = "",
) -> Path:
    payload = extract_sequence_windows(
        sequence,
        stem=stem,
        per_step_fault_ids=per_step_fault_ids,
        window_size=window_size,
        stride=stride,
        include_cwt=include_cwt,
        source_file=source_file,
    )
    indices = np.arange(len(payload["labels"]), dtype=np.int64)
    path = write_split_npz(payload, indices, split=split, stem=stem, output_dir=output_dir)
    assert path is not None
    return path

def preprocess_mff_dataset(
    dataset_dir: Path,
    output_dir: Path,
    *,
    window_size: int = DEFAULT_WINDOW_SIZE,
    stride: int = DEFAULT_STRIDE,
    include_cwt: bool = True,
    n_vars: int = DEFAULT_N_VARS,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    seed: int = DEFAULT_SPLIT_SEED,
    overwrite: bool = True,
) -> dict:
    if int(stride) < int(window_size):
        raise ValueError(
            f"Leakage-free protocol requires stride >= window_size, got "
            f"window_size={window_size}, stride={stride}"
        )
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    if overwrite and output_dir.exists():
        for split in ("train", "test"):
            split_dir = output_dir / split
            if split_dir.exists():
                shutil.rmtree(split_dir)
        for name in ("preprocess_summary.json", "manifest.json"):
            p = output_dir / name
            if p.exists():
                p.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "test").mkdir(parents=True, exist_ok=True)

    train_mat = dataset_dir / "train" / "Training.mat"
    test_dir = dataset_dir / "test"
    rows: List[dict] = []

    for key in TRAIN_NORMAL_KEYS:
        seq = load_mff_sequence(train_mat, key, n_vars=n_vars)
        point_labels = np.zeros(seq.shape[0], dtype=np.int32)
        rows.extend(
            process_sequence_random_split(
                seq,
                stem=f"normal_{key}",
                output_dir=output_dir,
                per_step_fault_ids=point_labels,
                window_size=window_size,
                stride=stride,
                include_cwt=include_cwt,
                source_file=str(train_mat),
                train_ratio=train_ratio,
                seed=seed,
            )
        )

    case_to_sets: Dict[int, List[str]] = {}
    for set_name, case_id in SET_TO_CASE.items():
        case_to_sets.setdefault(case_id, []).append(set_name)

    for case_id, set_names in sorted(case_to_sets.items()):
        mat_path = test_dir / f"FaultyCase{case_id}.mat"
        for set_name in sorted(set_names):
            seq = load_mff_sequence(mat_path, set_name, n_vars=n_vars)
            mask = matlab_intervals_to_mask(seq.shape[0], MFF_FAULT_INTERVALS[set_name])
            point_labels = np.where(mask, int(case_id), 0).astype(np.int32)
            seq_rows = process_sequence_random_split(
                seq,
                stem=set_name,
                output_dir=output_dir,
                per_step_fault_ids=point_labels,
                window_size=window_size,
                stride=stride,
                include_cwt=include_cwt,
                source_file=str(mat_path),
                train_ratio=train_ratio,
                seed=seed,
            )
            for r in seq_rows:
                r["case"] = int(case_id)
            rows.extend(seq_rows)

    gaps = [r.get("min_train_test_start_gap") for r in rows if r.get("min_train_test_start_gap") is not None]
    return {
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "window_size": window_size,
        "stride": stride,
        "include_cwt": include_cwt,
        "n_vars": int(n_vars),
        "split_protocol": "per_sequence_stratified_random_no_temporal_leakage",
        "min_train_test_start_gap_required": int(window_size),
        "min_train_test_start_gap_observed": int(min(gaps)) if gaps else None,
        "train_ratio": float(train_ratio),
        "test_ratio": float(1.0 - train_ratio),
        "seed": int(seed),
        "all_fault_sets": list(ALL_FAULT_SETS),
        "normal_keys": list(TRAIN_NORMAL_KEYS),
        "n_files": len(rows),
        "files": rows,
    }

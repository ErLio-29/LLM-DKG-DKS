from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

SCALAR_FEATURE_NAMES = [
    "mean",
    "variance",
    "kurtosis",
    "wavelet_packet_energy_entropy",
]
IMAGE_FEATURE_NAMES = ["cwt_image"]
FEATURE_NAMES = SCALAR_FEATURE_NAMES + IMAGE_FEATURE_NAMES

DEFAULT_SAMPLING_RATE = 1.0
DEFAULT_CWT_SCALES = np.arange(1, 129)
DEFAULT_CWT_TARGET = 128
DEFAULT_CWT_WAVELET = "morl"

def read_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)

def write_json(path: str | Path, data: dict, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)

def parse_tep_fault_id(path: str | Path) -> int:

    name = Path(path).name
    match = re.match(r"d(\d{2})(?:_te)?\.dat$", name)
    if not match:
        raise ValueError(f"Unexpected TEP file name: {name}")
    return int(match.group(1))

def scan_tep_dataset(dataset_dir: str | Path) -> dict[str, list[Path]]:

    dataset_dir = Path(dataset_dir)
    splits = {
        "train": sorted((dataset_dir / "train").glob("d*.dat")),
        "test": sorted((dataset_dir / "test").glob("d*_te.dat")),
    }
    if not splits["train"] or not splits["test"]:
        raise FileNotFoundError(f"Missing TEP train/test .dat files under {dataset_dir}")
    return splits

def load_tep_dat(path: str | Path, expected_variables: int = 52) -> np.ndarray:
    arr = np.loadtxt(path, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D TEP matrix, got {arr.shape}: {path}")
    if arr.shape[0] == expected_variables:
        arr = arr.T
    elif arr.shape[1] != expected_variables:
        raise ValueError(f"Expected one dimension to be {expected_variables}, got {arr.shape}: {path}")
    return arr

def sliding_windows(sequence: np.ndarray, window_size: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    if sequence.ndim != 2:
        raise ValueError(f"Expected sequence shape (T, V), got {sequence.shape}")
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive")
    total = sequence.shape[0]
    if total < window_size:
        return sequence[None, :, :], np.array([0], dtype=np.int32)

    starts = np.arange(0, total - window_size + 1, stride, dtype=np.int32)
    windows = np.stack([sequence[s : s + window_size] for s in starts], axis=0)
    return windows, starts

def zscore_per_variable(sequence: np.ndarray) -> np.ndarray:
    mean = sequence.mean(axis=0, keepdims=True)
    std = sequence.std(axis=0, keepdims=True)
    return (sequence - mean) / (std + 1e-12)

def compute_mean(signal: np.ndarray) -> float:
    return float(np.mean(signal))

def compute_variance(signal: np.ndarray, ddof: int = 0) -> float:
    return float(np.var(signal, ddof=ddof))

def compute_kurtosis(signal: np.ndarray) -> float:
    x = np.asarray(signal, dtype=np.float64)
    var = np.var(x)
    if var < 1e-12:
        return 0.0
    return float(np.mean((x - np.mean(x)) ** 4) / (var**2))

def compute_wavelet_packet_entropy(signal: np.ndarray, wavelet: str = "db4", max_level: int = 3) -> float:

    try:
        import pywt
    except ImportError:
        return 0.0

    wp = pywt.WaveletPacket(data=np.asarray(signal, dtype=np.float64), wavelet=wavelet, maxlevel=max_level)
    nodes = wp.get_level(max_level, order="freq")
    energies = np.array([np.sum(node.data**2) for node in nodes], dtype=np.float64)
    total = np.sum(energies) + 1e-12
    prob = energies / total
    return float(-np.sum(prob * np.log(prob + 1e-12)))

def compute_cwt_image(
    signal: np.ndarray,
    fs: float = DEFAULT_SAMPLING_RATE,
    scales: np.ndarray | None = None,
    wavelet: str = DEFAULT_CWT_WAVELET,
    target_size: int = DEFAULT_CWT_TARGET,
) -> np.ndarray:
    try:
        import pywt
        from scipy.ndimage import zoom
    except ImportError:
        return np.zeros((target_size, target_size), dtype=np.float16)

    if scales is None:
        scales = DEFAULT_CWT_SCALES
    coeffs, _ = pywt.cwt(np.asarray(signal, dtype=np.float64), scales, wavelet, sampling_period=1 / fs)
    image = np.abs(coeffs) ** 2
    if image.shape != (target_size, target_size):
        z0 = target_size / image.shape[0]
        z1 = target_size / image.shape[1]
        image = zoom(image, (z0, z1), order=1)
    return image.astype(np.float16)

def compute_variable_scalar_features(signal: np.ndarray) -> np.ndarray:

    x = np.asarray(signal, dtype=np.float64)
    return np.array(
        [
            compute_mean(x),
            compute_variance(x),
            compute_kurtosis(x),
            compute_wavelet_packet_entropy(x),
        ],
        dtype=np.float32,
    )

def extract_window_scalar_feature_tensor(windows: np.ndarray) -> np.ndarray:

    n_windows, _, n_variables = windows.shape
    out = np.zeros((n_windows, n_variables, len(SCALAR_FEATURE_NAMES)), dtype=np.float32)
    for wi in range(n_windows):
        for vi in range(n_variables):
            out[wi, vi] = compute_variable_scalar_features(windows[wi, :, vi])
    return out

def extract_window_cwt_images(
    windows: np.ndarray,
    fs: float = DEFAULT_SAMPLING_RATE,
    scales: np.ndarray | None = None,
    target_size: int = DEFAULT_CWT_TARGET,
) -> np.ndarray:

    n_windows, _, n_variables = windows.shape
    out = np.zeros((n_windows, n_variables, target_size, target_size), dtype=np.float16)
    for wi in range(n_windows):
        for vi in range(n_variables):
            out[wi, vi] = compute_cwt_image(
                windows[wi, :, vi],
                fs=fs,
                scales=scales,
                target_size=target_size,
            )
    return out

def flatten_variable_features(feature_tensor: np.ndarray) -> np.ndarray:

    return feature_tensor.reshape(feature_tensor.shape[0], -1)

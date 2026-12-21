from __future__ import annotations

from .utils import (
    extract_window_cwt_images,
    extract_window_scalar_feature_tensor,
    flatten_variable_features,
    sliding_windows,
    zscore_per_variable,
)

def zscore_normalize(data: dict) -> dict:
    data["sequence"] = zscore_per_variable(data["sequence"])
    return data

def make_sliding_windows(data: dict) -> dict:
    windows, starts = sliding_windows(
        data["sequence"],
        window_size=int(data.get("window_size", 50)),
        stride=int(data.get("stride", 10)),
    )
    data["windows"] = windows
    data["window_starts"] = starts
    return data

def extract_multivariable_features(data: dict) -> dict:
    scalar_feature_tensor = extract_window_scalar_feature_tensor(data["windows"])
    data["scalar_feature_tensor"] = scalar_feature_tensor
    data["features"] = flatten_variable_features(scalar_feature_tensor)
    if bool(data.get("include_cwt", True)):
        data["cwt_images"] = extract_window_cwt_images(data["windows"])
    else:
        data["cwt_images"] = None
    return data

DEFAULT_RAW_CONFIG = [
    zscore_normalize,
    make_sliding_windows,
    extract_multivariable_features,
]

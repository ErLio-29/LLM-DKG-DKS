from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .label_set import FAULT_IDS
from .prompt_raw_ts_pikg import (
    all_pikg_sentences,
    anonymized_prompt_sample_id,
    format_num,
)
from .tep_raw import N_VARS

try:
    from FeatureKG.Data.utils import (
        compute_variable_scalar_features,
    )
except Exception:
    compute_variable_scalar_features = None

SCALAR_NAMES = ("mean", "variance", "kurtosis", "wavelet_packet_energy_entropy")
SCALAR_PROMPT_ENTROPY = "wavelet packet energy entropy"

def _wavelet_packet_energy_entropy(signal: np.ndarray, wavelet: str = "db4", max_level: int = 3) -> float:

    try:
        import pywt
    except ImportError:
        spec = np.abs(np.fft.rfft(signal - np.mean(signal)))
        p = spec / (spec.sum() + 1e-12)
        return float(-(p * np.log(p + 1e-12)).sum())
    wp = pywt.WaveletPacket(data=np.asarray(signal, dtype=np.float64), wavelet=wavelet, maxlevel=max_level)
    nodes = wp.get_level(max_level, order="freq")
    energies = np.array([np.sum(node.data**2) for node in nodes], dtype=np.float64)
    total = np.sum(energies) + 1e-12
    prob = energies / total
    return float(-np.sum(prob * np.log(prob + 1e-12)))

def _fallback_scalars(signal: np.ndarray) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float64)
    mean = float(np.mean(x))
    var = float(np.var(x))
    if var < 1e-12:
        kurt = 0.0
    else:
        kurt = float(np.mean((x - mean) ** 4) / (var**2))
    ent = _wavelet_packet_energy_entropy(x)
    return np.array([mean, var, kurt, ent], dtype=np.float32)

def window_scalars(window: np.ndarray) -> np.ndarray:

    w = np.asarray(window, dtype=np.float64)
    out = np.zeros((N_VARS, 4), dtype=np.float32)
    fn = compute_variable_scalar_features or _fallback_scalars
    for j in range(N_VARS):
        out[j] = fn(w[:, j])
    return out

def baseline_scalar_stats(series: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:

    x = np.asarray(series, dtype=np.float64)
    t = x.shape[0]
    wsize = 50
    feats = []
    for s in range(0, max(t - wsize + 1, 1), wsize):
        feats.append(window_scalars(x[s : s + wsize]))
        if s + wsize >= t:
            break
    if not feats:
        feats.append(window_scalars(x[: min(wsize, t)]))
    arr = np.stack(feats, axis=0)
    mu = arr.mean(axis=0)
    sd = np.maximum(arr.std(axis=0), 1e-6)
    return mu.astype(np.float64), sd.astype(np.float64)

def _band_from_z(z: float) -> str:
    if abs(z) < 0.5:
        return "near"
    return "high" if z >= 0.5 else "low"

def describe_mean(z: float) -> str:
    b = _band_from_z(z)
    if b == "near":
        return "the mean sits close to typical normal operation"
    if b == "high":
        return "the mean is higher than typical normal operation"
    return "the mean is lower than typical normal operation"

def describe_variance(z: float) -> str:
    b = _band_from_z(z)
    if b == "near":
        return "fluctuations are close to typical normal strength"
    if b == "high":
        return "fluctuations are stronger than typical normal operation"
    return "fluctuations are weaker than typical normal operation"

def describe_kurtosis(k: float) -> str:
    if k > 3.5:
        return "the kurtosis is sharper than a near-Gaussian level around 3"
    if k < 2.5:
        return "the kurtosis is flatter than a near-Gaussian level around 3"
    return "the kurtosis stays close to a near-Gaussian level around 3"

def describe_entropy(z: float) -> str:
    b = _band_from_z(z)
    if b == "near":
        return "the wavelet packet energy entropy is close to typical normal operation"
    if b == "high":
        return "the wavelet-packet subband energy is more dispersed than typical normal operation"
    return "the wavelet-packet subband energy is more concentrated than typical normal operation"

def process_affiliation(var_name: str, unit_links: Dict[str, List[str]]) -> str:
    for raw in unit_links.get(var_name, []):
        if "\t" in raw:
            h, rel, t = raw.split("\t", 2)
        else:
            parts = raw.split()
            if len(parts) < 3:
                continue
            h, t = parts[0], parts[-1]
        for ent in (h, t):
            if not ent.startswith("x") and ent.lower() not in {"state", "output", "input"}:
                return f"This variable is affiliated with the process entity {ent}."
    return "This variable is a TEP process measurement or manipulated variable."

def load_official_fault_catalog(intro_csv: Path) -> Dict[int, Dict[str, str]]:

    out: Dict[int, Dict[str, str]] = {}
    with Path(intro_csv).open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            idx = str(r.get("Index") or "").strip().lower()
            num = str(r.get("Variable Number") or "").strip().upper()
            fid: Optional[int] = None
            if idx.startswith("i") and idx[1:].isdigit():
                fid = int(idx[1:])
            elif num.startswith("IDV(") and num.endswith(")"):
                try:
                    fid = int(num[4:-1])
                except ValueError:
                    fid = None
            if fid is None:
                continue
            desc = str(r.get("Variable Description") or r.get("变量描述") or f"IDV({fid})").strip()
            typ = str(r.get("Variable Type2") or r.get("变量类型") or "Unknown").strip()
            out[fid] = {"description": desc, "type": typ}
    out.setdefault(0, {"description": "normal operation (no programmed disturbance)", "type": "Normal"})

    out.setdefault(
        21,
        {
            "description": (
                "dataset IDV(21) disturbance class used in this TEP release "
                "(not always listed in the classic Downs–Vogel 1–20 table)"
            ),
            "type": "Dataset-specific",
        },
    )
    return out

def format_closed_set_fault_defs(catalog: Dict[int, Dict[str, str]]) -> str:

    excluded = set(range(0, 22)) - set(FAULT_IDS)
    lines = []
    for fid in FAULT_IDS:
        meta = catalog.get(int(fid), {"description": f"IDV({fid})", "type": "Unknown"})
        lines.append(
            f"IDV({fid}) is officially defined as: {meta['description']}; "
            f"its disturbance type is {meta['type']}."
        )
    text = (
        "The closed-set official TEP disturbance definitions and types for the "
        f"{len(FAULT_IDS)} allowed fault labels are as follows. "
        "These definitions are fixed background knowledge and do not indicate which "
        "label is true for the current window. "
        + " ".join(lines)
    )

    for e in excluded:
        if f"IDV({e})" in text:
            raise RuntimeError(f"excluded fault IDV({e}) leaked into prompt")
    return text

def narrate_var_scalars(
    *,
    name: str,
    description: str,
    unit: str,
    scalars: np.ndarray,
    base_mu: np.ndarray,
    base_sd: np.ndarray,
    unit_links: Dict[str, List[str]],
) -> str:
    mean, var, kurt, ent = [float(x) for x in scalars]
    z_mean = (mean - float(base_mu[0])) / float(base_sd[0])
    z_var = (var - float(base_mu[1])) / float(base_sd[1])
    z_ent = (ent - float(base_mu[3])) / float(base_sd[3])
    unit_bit = f", measured in {unit}," if unit else ","
    desc = description.strip() or name
    return (
        f"For variable {name} ({desc}){unit_bit} the four scalar feature values in this "
        f"window are mean {format_num(mean)}, variance {format_num(var)}, "
        f"kurtosis {format_num(kurt)}, and {SCALAR_PROMPT_ENTROPY} {format_num(ent)}. "
        f"Relative to the normal-operation baseline, {describe_mean(z_mean)}; "
        f"{describe_variance(z_var)}; {describe_kurtosis(kurt)}; "
        f"{describe_entropy(z_ent)}. {process_affiliation(name, unit_links)}"
    )

@dataclass
class PromptScalarPikgFaultResult:
    prompt: str
    sample_id: str
    window_id: int
    window_size: int
    window_start: int
    n_chars: int
    n_pikg: int
    n_fault_defs: int
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def prompt_a(self) -> str:
        return self.prompt

    @property
    def prompt_r(self) -> str:
        return self.prompt

PROMPT_SCHEMES = (
    "prompt_disturbance_table",
    "prompt_feature_pikg",
    "prompt_only_feature",
)

def build_prompt_variant(
    *,
    scheme: str,
    sample_id: str,
    window_id: int,
    window_size: int,
    window_start: int,
    window: np.ndarray,
    var_meta: Sequence[Dict[str, str]],
    triples: Sequence[Tuple[str, str, str]],
    fault_catalog: Optional[Dict[int, Dict[str, str]]] = None,
    base_mu: np.ndarray,
    base_sd: np.ndarray,
    unit_links: Optional[Dict[str, List[str]]] = None,
    early_w: int = 10,
) -> PromptScalarPikgFaultResult:

    if scheme not in PROMPT_SCHEMES:
        raise ValueError(f"unknown scheme={scheme}; expected one of {PROMPT_SCHEMES}")

    include_fault_defs = scheme == "prompt_disturbance_table"
    include_pikg = scheme in ("prompt_disturbance_table", "prompt_feature_pikg")

    w = np.asarray(window, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != N_VARS:
        raise ValueError(f"expected (T,{N_VARS}), got {w.shape}")
    early = int(window_start) < int(early_w)
    unit_links = unit_links or {}

    early_bit = (
        "This is an early window, so fault signatures may still be forming. "
        if early
        else "This window sits deeper in the run, so deviations may already be mature. "
    )
    head = (
        f"This is TEP sample {anonymized_prompt_sample_id(sample_id)}: a sliding window of length {window_size} "
        f"starting at absolute time index {window_start} (window id {window_id}). "
        + early_bit
    )
    if scheme == "prompt_only_feature":
        intro = (
            head
            + "The evidence below includes only all fifty-two variables' scalar feature "
            "names, numeric values, and short natural-language readings. "
            "Do not invent measurements or which fault is true."
        )
        closing = (
            "Encode these scalar feature readings for cross-modal fusion with the frozen "
            "knowledge-graph diagnosis scores."
        )
    elif scheme == "prompt_feature_pikg":
        intro = (
            head
            + "The evidence below includes the complete process knowledge graph in "
            "natural language, and all fifty-two variables' scalar feature values with "
            "short natural-language readings. "
            "Do not invent measurements, relations, or which fault is true."
        )
        closing = (
            "Encode the complete PSKG facts and these scalar feature readings for "
            "cross-modal fusion with the frozen knowledge-graph diagnosis scores."
        )
    else:
        intro = (
            head
            + "The evidence below includes official closed-set disturbance definitions, "
            "the complete process knowledge graph in natural language, and all fifty-two "
            "variables' scalar feature values with short natural-language readings. "
            "Do not invent measurements, relations, or which fault is true."
        )
        closing = (
            "Encode the official disturbance definitions, the complete PSKG facts, and "
            "these scalar feature readings for cross-modal fusion with the frozen "
            "knowledge-graph diagnosis scores. Keep every closed-set fault label in mind; "
            "do not drop any allowed class."
        )

    blocks: List[str] = [intro]
    pikg_sents: List[str] = []
    n_fault_defs = 0

    if include_fault_defs:
        if fault_catalog is None:
            raise ValueError("fault_catalog required for prompt_disturbance_table")
        fault_block = format_closed_set_fault_defs(fault_catalog)
        blocks.append(fault_block)
        n_fault_defs = len(FAULT_IDS)

    if include_pikg:
        pikg_sents = all_pikg_sentences(triples)
        pikg_block = (
            "The process knowledge graph provides the following complete set of "
            "natural-language facts, covering all recorded PSKG relations. "
            + " ".join(pikg_sents)
        )
        blocks.append(pikg_block)

    scalars = window_scalars(w)
    scalar_header = (
        "The four scalar feature names used for every process variable are mean, "
        f"variance, kurtosis, and {SCALAR_PROMPT_ENTROPY}. Their values for all 52 variables "
        "in this window follow, each with a short natural-language reading relative "
        "to normal operation."
    )
    paras = []
    for j in range(N_VARS):
        meta = var_meta[j] if j < len(var_meta) else {
            "name": f"x{j+1}",
            "description": f"x{j+1}",
            "unit": "",
        }
        paras.append(
            narrate_var_scalars(
                name=str(meta.get("name") or f"x{j+1}"),
                description=str(meta.get("description") or f"x{j+1}"),
                unit=str(meta.get("unit") or "").strip(),
                scalars=scalars[j],
                base_mu=base_mu[j],
                base_sd=base_sd[j],
                unit_links=unit_links,
            )
        )
    blocks.extend([scalar_header, *paras, closing])

    text = "\n".join(blocks)
    return PromptScalarPikgFaultResult(
        prompt=text,
        sample_id=sample_id,
        window_id=int(window_id),
        window_size=int(window_size),
        window_start=int(window_start),
        n_chars=len(text),
        n_pikg=len(pikg_sents),
        n_fault_defs=n_fault_defs,
        meta={
            "scheme": scheme,
            "include_pikg": include_pikg,
            "include_fault_defs": include_fault_defs,
            "early": early,
            "n_vars": N_VARS,
            "scalar_names": list(SCALAR_NAMES),
        },
    )

def build_prompt_scalar_pikg_faults(
    *,
    sample_id: str,
    window_id: int,
    window_size: int,
    window_start: int,
    window: np.ndarray,
    var_meta: Sequence[Dict[str, str]],
    triples: Sequence[Tuple[str, str, str]],
    fault_catalog: Dict[int, Dict[str, str]],
    base_mu: np.ndarray,
    base_sd: np.ndarray,
    unit_links: Optional[Dict[str, List[str]]] = None,
    early_w: int = 10,
) -> PromptScalarPikgFaultResult:

    return build_prompt_variant(
        scheme="prompt_disturbance_table",
        sample_id=sample_id,
        window_id=window_id,
        window_size=window_size,
        window_start=window_start,
        window=window,
        var_meta=var_meta,
        triples=triples,
        fault_catalog=fault_catalog,
        base_mu=base_mu,
        base_sd=base_sd,
        unit_links=unit_links,
        early_w=early_w,
    )

def build_prompt_only_feature(**kwargs) -> PromptScalarPikgFaultResult:

    kwargs = dict(kwargs)
    kwargs.pop("fault_catalog", None)
    return build_prompt_variant(scheme="prompt_only_feature", fault_catalog=None, **kwargs)

def build_prompt_feature_pikg(**kwargs) -> PromptScalarPikgFaultResult:

    kwargs = dict(kwargs)
    kwargs.pop("fault_catalog", None)
    return build_prompt_variant(scheme="prompt_feature_pikg", fault_catalog=None, **kwargs)
